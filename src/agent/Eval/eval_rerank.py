"""
eval_rerank.py
---------------
Đo bước RERANK + XẾP HẠNG ĐA YẾU TỐ của Agent CV -> Job (đề bài: "Improve job matching accuracy through reranking
and multi-factor ranking"; baseline "Cross Encoder Reranker") bằng NHÃN FIT THẬT (labeling_cv2job, 20 CV).

Ứng viên: top-10 job của cấu hình Agent hiện tại (query text CV thô, hybrid 0,9/0,1) lấy từ cache
labeling_cv2job/weights/runs.jsonl (không cần Postgres). Mỗi cách chọn ra top-5:
  R0_hybrid     : giữ thứ tự hybrid (mốc)
  R1_crossenc   : BAAI/bge-reranker-v2-m3 (CV 2000 ký tự vs job title + mô tả), max_length 512
  R2_multifactor: hybrid + độ phủ kỹ năng (agent/explain.py: --skill-model trích kỹ năng job, so khớp bge-m3)
                  + độ khớp cấp độ (số năm KN của CV vs Internship/Entry/Associate/Mid-Senior/Director/Executive)
  R3_ce_factors : cross-encoder + các yếu tố trên
Trọng số R2/R3 chọn bằng LEAVE-ONE-CV-OUT (chọn trên 19 CV, áp lên CV còn lại) -> số báo cáo không lạc quan.
Mỗi yếu tố được chuẩn hoá z-score trong từng CV trước khi cộng.

STAGE (chạy riêng từng process để không tranh RAM/VRAM trên máy 7,4 GB / 4 GB):
  python -m agent.Eval.eval_rerank --stage ce          # cross-encoder (GPU)
  python -m agent.Eval.eval_rerank --stage skills      # LLM (--skill-model, mặc định như agent) + bge-m3 (cache kỹ năng job theo job_id)
  python -m agent.Eval.eval_rerank --stage eval        # chấm; xuất rerank_supplement.html nếu top-5 còn cặp chưa nhãn
  python -m agent.Eval.eval_rerank --stage eval --labels a.csv b.csv c.csv
ĐẦU RA: labeling_cv2job/rerank/{features.jsonl, rerank.md, rerank.json, rerank_supplement.html}
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import agent.nodes  # noqa: F401  (sys.path cho embeddings/, parsers/, Eval/)
from agent.rerank import WEIGHTS, exp_fit  # cùng công thức / trọng số với Agent

_HERE = Path(__file__).resolve().parent
LAB = _HERE / "results" / "labeling_cv2job"
OUT = LAB / "rerank"
FEATURES = OUT / "features.jsonl"
TOP_N, K = 10, 5



def load_candidates(pool: str = "rawtext") -> Dict[str, Dict]:
    """pool "rawtext" = top-10 cấu hình gốc (weights/runs.jsonl); tên khác = cấu hình trong search_speed/runs.jsonl
    (vd "p10-idf-semantic", xem eval_search_speed.py)."""
    cvs = {c["cv_id"]: c for c in map(json.loads, (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8"))}
    src = LAB / ("weights" if pool == "rawtext" else "search_speed") / "runs.jsonl"
    out = {}
    for r in map(json.loads, src.open(encoding="utf-8")):
        if r["query"] == pool and r.get("sw", 0.9) == 0.9:
            out[r["cv_id"]] = {"cv": cvs[r["cv_id"]], "jobs": r["jobs"][:TOP_N]}
    return out


def read_labels(paths: List[str]) -> Dict[tuple, int]:
    lab = {}
    for p in paths:
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            if (r.get("label") or "").strip() in ("0", "1", "2"):
                lab[(str(r["jd_id"]), str(r["cv_id"]))] = int(r["label"])
    return lab


FEATURES_SKILL_MODEL = "qwen3:4b"  # model đã tính đặc trưng kỹ năng trong features.jsonl (trước khi agent đổi model)
SKILL_MODEL = FEATURES_SKILL_MODEL  # model trích kỹ năng job (--skill-model); model khác -> features_<model>.jsonl
_SKILL_KEYS = ("skill_cov", "n_job_skills", "exp_fit")


def skill_features_path() -> Path:
    from agent.explain import skills_label

    tag = skills_label(SKILL_MODEL).replace(":", "_").replace("@", "_")
    return FEATURES if SKILL_MODEL == FEATURES_SKILL_MODEL else OUT / f"features_{tag}.jsonl"


def load_features() -> Dict[tuple, Dict]:
    """ce luôn từ features.jsonl; đặc trưng kỹ năng từ file của SKILL_MODEL."""
    feats = {}
    sk_path = skill_features_path()
    if FEATURES.exists():
        for r in map(json.loads, FEATURES.open(encoding="utf-8")):
            if sk_path != FEATURES:
                r = {k: v for k, v in r.items() if k not in _SKILL_KEYS}
            feats.setdefault((r["cv_id"], r["job_id"]), {}).update(r)
    if sk_path != FEATURES and sk_path.exists():
        for r in map(json.loads, sk_path.open(encoding="utf-8")):
            feats.setdefault((r["cv_id"], r["job_id"]), {}).update(r)
    return feats


def save_features(rows: List[Dict], path: Path = FEATURES) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def job_text(j: Dict) -> str:
    return f"{j['title']}. {(j.get('description') or '')[:2000]}"


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def stage_ce(cands: Dict[str, Dict]) -> None:
    import torch
    from sentence_transformers import CrossEncoder

    have = {k for k, v in load_features().items() if "ce" in v}
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512, device="cuda" if torch.cuda.is_available() else "cpu",
                      model_kwargs={"torch_dtype": torch.float16} if torch.cuda.is_available() else None)
    for i, (cid, c) in enumerate(cands.items(), 1):
        jobs = [j for j in c["jobs"] if (cid, j["job_id"]) not in have]
        if not jobs:
            continue
        scores = ce.predict([(c["cv"]["text"][:2000], job_text(j)) for j in jobs], batch_size=4, show_progress_bar=False)
        save_features([{"cv_id": cid, "job_id": j["job_id"], "ce": float(s)} for j, s in zip(jobs, scores)])
        print(f"  ce {i}/{len(cands)}", flush=True)


def _skills_no_persist(jobs: List[Dict], cv: Dict, cv_text: str, model: str) -> List[Dict]:
    """Như explain_jobs nhưng KHÔNG ghi DB (cột job_skills chỉ giữ một model -> sẽ đè kết quả của model mặc định).
    Kỹ năng cache ở rerank/skills_<model>.jsonl."""
    from agent.explain import SkillMatcher, cv_phrases, explain_job, extract_job_skills, normalize_skills, skills_label

    path = OUT / f"skills_{skills_label(model).replace(':', '_').replace('@', '_')}.jsonl"
    cache = {d["job_id"]: d["skills"] for d in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}
    pre = []
    for j in jobs:
        jid = str(j["job_id"])
        if jid not in cache:
            try:
                cache[jid] = extract_job_skills(j, model)[0]
            except Exception as e:
                print(f"  lỗi job {jid}: {type(e).__name__}: {e}")
                pre.append(None)
                continue
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"job_id": jid, "skills": cache[jid]}, ensure_ascii=False) + "\n")
        pre.append(cache[jid])
    matcher = SkillMatcher()
    phrases = list(dict.fromkeys(cv_phrases(cv) + [s for sk in pre if sk for s in normalize_skills(sk)]))
    emb = dict(zip(phrases, matcher.encode(phrases)))
    return [{"method": "fallback"} if sk is None else explain_job(j, cv, cv_text, matcher, model, job_skills=sk, emb=emb)
            for j, sk in zip(jobs, pre)]


def stage_skills(cands: Dict[str, Dict]) -> None:
    from agent.explain import DEFAULT_MODEL, explain_jobs

    # n_job_skills == 0 = lần trước LLM lỗi (vd Ollama 500 khi thiếu RAM) -> tính lại
    have = {k for k, v in load_features().items() if v.get("n_job_skills", 0) > 0}
    for i, (cid, c) in enumerate(cands.items(), 1):
        jobs = [j for j in c["jobs"] if (cid, j["job_id"]) not in have]
        if not jobs:
            continue
        if SKILL_MODEL == DEFAULT_MODEL:
            res = explain_jobs(jobs, c["cv"]["parsed"], c["cv"]["text"], verbalize=False)
        else:
            res = _skills_no_persist(jobs, c["cv"]["parsed"], c["cv"]["text"], SKILL_MODEL)
        rows = []
        for j, r in zip(jobs, res):
            if r["method"] != "llm":
                continue  # không lưu: để lần chạy sau tính lại
            n = len(r["matched_skills"]) + len(r.get("missing_all", r["missing_skills"]))
            rows.append({"cv_id": cid, "job_id": j["job_id"], "skill_cov": r.get("skill_cov", len(r["matched_skills"]) / n if n else 0.5),
                         "n_job_skills": n,
                         "exp_fit": exp_fit(c["cv"]["parsed"].get("years_experience"), j.get("experience"))})
        save_features(rows, skill_features_path())
        print(f"  skills {i}/{len(cands)}", flush=True)


# --------------------------------------------------------------------------
# Chấm
# --------------------------------------------------------------------------
def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


YEARS_MODE = "rule"  # "rule": parsers/experience.py (như cv_parser hiện tại) | "llm": số năm LLM trả lúc tạo fixture


def cv_years(c: Dict):
    """Số năm KN dùng cho yếu tố cấp độ. CV Resume.csv viết ~2018-2019 nên "Current" tính tới năm muộn nhất
    ghi trong CV (không phải hôm nay, sẽ cộng dư ~7 năm)."""
    import re
    from datetime import date

    from parsers.experience import years_of_experience

    llm = c["cv"]["parsed"].get("years_experience")
    if YEARS_MODE == "llm":
        return llm
    yrs = [int(y) for y in re.findall(r"(?<!\d)(19[5-9]\d|20[0-2]\d)(?!\d)", c["cv"]["text"])]
    as_of = date(max(yrs), 12, 1) if yrs else None
    return years_of_experience(c["cv"]["text"], llm, as_of=as_of)[0]


def cv_matrix(cid: str, c: Dict, feats: Dict[tuple, Dict]) -> Dict[str, np.ndarray]:
    n = len(c["jobs"])
    get = lambda key, d: np.array([feats.get((cid, j["job_id"]), {}).get(key, d) for j in c["jobs"]], dtype=float)
    years = cv_years(c)
    return {"hybrid": _z(np.arange(n, 0, -1, dtype=float)), "ce": _z(get("ce", 0.0)),
            "skill": _z(get("skill_cov", 0.5)),
            "exp": _z(np.array([exp_fit(years, j.get("experience")) for j in c["jobs"]], dtype=float))}


def rank_ids(c: Dict, m: Dict[str, np.ndarray], w: Dict[str, float]) -> List[str]:
    score = sum(w.get(k, 0.0) * v for k, v in m.items())
    order = np.argsort(-score, kind="stable")  # hoà điểm -> giữ thứ tự hybrid
    return [c["jobs"][i]["job_id"] for i in order[:K]]


def metrics(ranked: List[str], cid: str, labels: Dict[tuple, int], thr: int) -> Dict[str, float]:
    gains = [labels.get((cid, j), 0) for j in ranked]
    rel = [g >= thr for g in gains]
    ideal = sorted([g for (c, _), g in labels.items() if c == cid], reverse=True)[:K]
    dcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(ideal))
    return {"p@5": sum(rel) / K, "mrr": next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0),
            "ndcg@5": dcg / idcg if idcg else 0.0, "hit@5": float(any(rel)),
            "judged@5": sum((cid, j) in labels for j in ranked) / K}


GRIDS = {
    "R0_hybrid": [{"hybrid": 1.0}],
    "R1_crossenc": [{"ce": 1.0}],
    "R2_multifactor": [{"hybrid": 1.0, "skill": s, "exp": e} for s, e in itertools.product([0, .25, .5, 1, 2], [0, .25, .5, 1])],
    "R3_agent": [WEIGHTS],  # trọng số cố định đang dùng trong agent/rerank.py
    "R3_ce_factors": [{"hybrid": h, "ce": c, "skill": s, "exp": e}
                      for h, c, s, e in itertools.product([0, 1], [.5, 1, 2], [0, .5, 1], [0, .5, 1])],
}


def stage_eval(cands: Dict[str, Dict], labels: Dict[tuple, int], n_boot: int, seed: int) -> None:
    feats = load_features()
    mats = {cid: cv_matrix(cid, c, feats) for cid, c in cands.items()}
    cids = sorted(cands)
    picked: Dict[str, Dict[str, List[str]]] = {}  # method -> cv -> top5
    chosen: Dict[str, List[Dict]] = {}
    for name, grid in GRIDS.items():
        picked[name], chosen[name] = {}, []
        for held in cids:  # leave-one-CV-out
            train = [c for c in cids if c != held]
            best = max(grid, key=lambda w: np.mean([metrics(rank_ids(cands[c], mats[c], w), c, labels, 1)["ndcg@5"]
                                                    for c in train]))
            picked[name][held] = rank_ids(cands[held], mats[held], best)
            chosen[name].append(best)

    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(cids), size=(n_boot, len(cids)))
    rows = []
    for thr in (1, 2):
        base = {c: metrics(picked["R0_hybrid"][c], c, labels, thr) for c in cids}
        for name in GRIDS:
            per = {c: metrics(picked[name][c], c, labels, thr) for c in cids}
            row = {"method": name, "thr": thr}
            for m in ("p@5", "mrr", "ndcg@5", "hit@5", "judged@5"):
                row[m] = np.mean([per[c][m] for c in cids])
            for m in ("p@5", "mrr", "ndcg@5"):
                d = np.array([per[c][m] - base[c][m] for c in cids])
                lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
                row[f"Δ{m}"] = d.mean()
                row[f"Δ{m}_ci"] = f"[{lo:+.3f}, {hi:+.3f}]"
            rows.append(row)
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "" if skill_features_path() == FEATURES else skill_features_path().stem.replace("features", "", 1)
    table.to_json(OUT / f"rerank{sfx}.json", orient="records", force_ascii=False, indent=1)
    wsum = {n: pd.DataFrame(ws).mode().iloc[0].to_dict() for n, ws in chosen.items()}
    md = [f"# Rerank / xếp hạng đa yếu tố CV -> Job ({len(cids)} CV, {len(labels)} nhãn, top-{TOP_N} -> top-{K})\n",
          "Trọng số R2/R3 chọn leave-one-CV-out theo nDCG@5 (ngưỡng >= 1). Job chưa nhãn tính là không phù hợp.\n"]
    for thr, g in table.groupby("thr"):
        md.append(f"\n## Ngưỡng phù hợp: nhãn >= {thr}\n\n" + g.drop(columns="thr").round(3).to_markdown(index=False))
    md.append("\n\n## Trọng số được chọn nhiều nhất (LOO)\n\n" + "\n".join(f"- {n}: {w}" for n, w in wsum.items()))
    (OUT / f"rerank{sfx}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    print("\nTrọng số LOO hay chọn:", json.dumps(wsum, ensure_ascii=False))

    # Cặp chưa nhãn trong top-5 của bất kỳ cách nào (kể cả mọi trọng số trong lưới) -> gán bổ sung
    need: Dict[str, set] = {}
    for name, grid in GRIDS.items():
        for w in grid:
            for c in cids:
                for j in rank_ids(cands[c], mats[c], w):
                    if (c, j) not in labels:
                        need.setdefault(c, set()).add(j)
    n = sum(len(v) for v in need.values())
    if n:
        write_supplement(cands, need, seed)
    print(f"\nCặp chưa nhãn trong top-5 (mọi cách, mọi trọng số): {n}")


def write_supplement(cands: Dict[str, Dict], need: Dict[str, set], seed: int) -> None:
    from agent.Eval.make_cv2job_label_sheet import html_template
    from agent.Eval.make_cv2job_label_sheet import job_text as show_job

    rng = random.Random(seed)
    items = []
    for cid, ids in need.items():
        ids = sorted(ids)
        rng.shuffle(ids)
        jobs = {j["job_id"]: j for j in cands[cid]["jobs"]}
        cv = cands[cid]["cv"]
        items.append({"jd_id": cid, "title": cv["parsed"].get("title") or "CV", "text": cv["text"][:6000],
                      "items": [{"cv_id": jid, "text": show_job(jobs[jid], 6000)} for jid in ids]})
    rng.shuffle(items)
    n = sum(len(v) for v in need.values())
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    html = (html_template().replace("__DATA__", data).replace("__RUNID__", f"cv2job-rerank-{seed}-{n}")
            .replace("__TITLE__", "Gán nhãn bổ sung CV -> Job (rerank)"))
    (OUT / "rerank_supplement.html").write_text(html, encoding="utf-8")
    print(f"-> {OUT / 'rerank_supplement.html'}")


def main():
    ap = argparse.ArgumentParser(description="Đo rerank / xếp hạng đa yếu tố CV -> Job bằng nhãn fit thật")
    ap.add_argument("--stage", choices=["ce", "skills", "eval"], required=True)
    ap.add_argument("--labels", nargs="+", default=[str(LAB / "fit_labels.csv"),
                                                    str(LAB / "weights" / "fit_labels_supplement.csv")])
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--years", choices=["rule", "llm"], default="rule", help="Nguồn số năm KN cho yếu tố cấp độ")
    ap.add_argument("--skill-model", default=None, help="model trích kỹ năng job (mặc định agent.explain.DEFAULT_MODEL)")
    ap.add_argument("--pool", default="rawtext", help='tập top-10 đưa vào rerank: "rawtext" hoặc cấu hình search_speed')
    a = ap.parse_args()
    global YEARS_MODE, SKILL_MODEL
    from agent.explain import DEFAULT_MODEL

    YEARS_MODE = a.years
    SKILL_MODEL = a.skill_model or DEFAULT_MODEL
    cands = load_candidates(a.pool)
    if a.stage == "ce":
        stage_ce(cands)
    elif a.stage == "skills":
        stage_skills(cands)
    else:
        stage_eval(cands, read_labels(a.labels), a.bootstrap, a.seed)


if __name__ == "__main__":
    main()
