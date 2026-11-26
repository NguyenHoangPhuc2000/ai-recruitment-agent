"""
eval_session_ranking.py
------------------------
Đo xếp hạng CV theo JD của PHIÊN tuyển dụng (web/sessions.py: trích kỹ năng JD -> so với hồ sơ đã đọc + toàn văn CV ->
điểm = (đã có + 0,5 x gần giống) / số kỹ năng JD), trên JD thật và CV thật có nhãn ngành.

Dữ liệu: 6 ngành x 2 JD (tin tuyển dụng thật trong Postgres, lưu lại ở session_ranking_jds.json) và 6 ngành x 10 CV
(Resume.csv, cột Category do người lập bộ dữ liệu gán). Mỗi JD xếp hạng cả 60 CV; CV "đúng" = cùng ngành với JD (10/60).
Nhãn ngành là nhãn THAY THẾ cho độ phù hợp: CV cùng ngành chưa chắc hợp JD, CV khác ngành hiếm khi hợp. Ngẫu nhiên: P@k = 0,167.

Cấu hình so sánh:
  session        đúng như phiên: toàn văn CV, ba mức (gần giống tính nửa điểm)
  no_half        mục gần giống tính đủ điểm (cách tính trước 2026-11-10)
  parsed_only    chỉ so hồ sơ đã đọc, không có toàn văn (lượt chạy trước khi phiên có JD, server đã khởi động lại)
  text_only      bỏ hẳn bước so nghĩa bge-m3 (chỉ nguyên văn + text_evidence)
  tiebreak       như phiên + cosine bge-m3(toàn văn CV, JD) CHỈ để phá hoà điểm kỹ năng (cách phiên xếp hạng hiện dùng)
  blend_0.1/0.25 điểm kỹ năng + lambda x cosine (cosine có thể đảo thứ hạng giữa các điểm gần nhau)
  sim_only       chỉ cosine toàn văn CV-JD (đường cơ sở không dùng kỹ năng)

CHẠY (từ src/, cần Ollama cv2job-core + bge-m3 qua RETRIEVAL_URL; lần đầu cần Postgres để lấy JD):
  python -m agent.Eval.eval_session_ranking
ĐẦU RA: results/session_ranking/{cvs.jsonl (hồ sơ đã đọc, chạy lại không gọi LLM), session_ranking.json, session_ranking.md}
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.explain import SkillMatcher, cv_phrases, extract_job_skills, filter_requirements, normalize_skills, text_evidence
from embedding import encode_documents  # noqa: E402  (src/embeddings, sys.path do agent.nodes)
from web.sessions import sim_text  # noqa: E402  (cùng đoạn văn với xếp hạng của phiên)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "session_ranking"
JDS = HERE / "session_ranking_jds.json"
# ngành của Resume.csv -> mẫu chức danh tin tuyển dụng (lower(title) LIKE)
TITLES = {"ACCOUNTANT": "staff accountant", "HR": "human resources generalist", "CHEF": "sous chef", "TEACHER": "%teacher",
          "INFORMATION-TECHNOLOGY": "it support specialist", "SALES": "sales representative"}
N_CV, N_JD = 10, 2


def load_jds() -> list:
    if not JDS.exists():
        from db import get_db_connection

        cur, out = get_db_connection().cursor(), []
        for cat, title in TITLES.items():
            cur.execute("select job_id, title, description from job_postings where lower(title) like %s and "
                        "length(description) between 800 and 4000 order by job_id limit %s", (title, N_JD))
            out += [{"category": cat, "job_id": str(i), "title": t, "description": d} for i, t, d in cur.fetchall()]
        JDS.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return json.loads(JDS.read_text(encoding="utf-8"))


def load_cvs() -> list:
    """60 CV đã đọc bằng bước đọc CV thật của agent (LLM), lưu lại để chạy lại không gọi LLM."""
    path = OUT / "cvs.jsonl"
    done = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    if len(done) < N_CV * len(TITLES):
        import pandas as pd

        from parsers.cv_parser import parse_cv
        from parsers.cv_schema import validate_cv_fields

        df = pd.read_csv(HERE.parents[1] / "db" / "Resume" / "Resume.csv").dropna(subset=["Resume_str"])
        have = {r["id"] for r in done}
        with path.open("a", encoding="utf-8") as f:  # ghi từng dòng: chạy dở vẫn giữ
            for cat in TITLES:
                for r in df[df.Category == cat].sample(N_CV, random_state=7).itertuples():
                    if int(r.ID) in have:
                        continue
                    res = parse_cv(str(r.Resume_str), is_text=True)
                    row = {"id": int(r.ID), "category": cat, "cv": validate_cv_fields(res["fields"])[0], "text": res["text"]}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done.append(row)
                    print(f"đọc CV {r.ID} ({cat}): {len(row['cv'].get('skills') or [])} kỹ năng", flush=True)
    return done


def jd_skills(jd: dict) -> list:
    """Như sessions._jd_skills."""
    from parsers.jd_schema import validate_jd_fields

    skills = filter_requirements(normalize_skills(extract_job_skills({"title": jd["title"], "description": jd["description"]})[0]))
    return validate_jd_fields({"required_skills": skills})[0]["required_skills"]


def score(matcher, skills: list, cv: dict, text: str, embed: bool = True) -> dict:
    """Số mục đã có / gần giống như sessions._match + rank()."""
    ph = cv_phrases(cv)
    emb = None if embed else {s: np.zeros(1, dtype=np.float32) for s in skills + ph}
    m = matcher.match(skills, ph, text, emb)
    near = sum(str(ev).startswith("≈") and not text_evidence(s, text) for s, ev in m["matched"])
    return {"met": len(m["matched"]) - near, "near": near}


def metrics(scores: list, rel: list, seeds: int = 20) -> dict:
    """P@5, P@10, nDCG@10, MRR trung bình trên `seeds` lần xáo để phá hoà điểm; AUC tính hoà = 0,5."""
    out = {"p5": 0.0, "p10": 0.0, "ndcg10": 0.0, "mrr": 0.0}
    ideal = sum(1 / np.log2(i + 2) for i in range(min(10, sum(rel))))
    for seed in range(seeds):
        order = list(range(len(scores)))
        random.Random(seed).shuffle(order)
        order.sort(key=lambda i: -scores[i])
        r = [rel[i] for i in order]
        out["p5"] += sum(r[:5]) / 5
        out["p10"] += sum(r[:10]) / 10
        out["ndcg10"] += sum(x / np.log2(i + 2) for i, x in enumerate(r[:10])) / ideal
        out["mrr"] += 1 / (r.index(1) + 1)
    pos, neg = [s for s, x in zip(scores, rel) if x], [s for s, x in zip(scores, rel) if not x]
    auc = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
    return {**{k: round(v / seeds, 3) for k, v in out.items()}, "auc": round(auc, 3)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jds, cvs, matcher = load_jds(), load_cvs(), SkillMatcher()
    cv_vecs = np.asarray(encode_documents([sim_text("", c["text"]) for c in cvs]), dtype=np.float32)  # 60 CV, một lần
    assert metrics([3, 2, 1, 0], [1, 1, 0, 0])["auc"] == 1.0 and metrics([0, 0, 1, 1], [1, 1, 0, 0])["auc"] == 0.0  # tự kiểm
    rows = []
    for jd in jds:
        skills = jd_skills(jd)
        if not skills:
            print(f"JD {jd['job_id']} không trích được kỹ năng, bỏ qua")
            continue
        n, rel = len(skills), [int(c["category"] == jd["category"]) for c in cvs]
        full = [score(matcher, skills, c["cv"], c["text"]) for c in cvs]
        parsed = [score(matcher, skills, c["cv"], "\n".join(cv_phrases(c["cv"]))) for c in cvs]
        text = [score(matcher, skills, c["cv"], c["text"], embed=False) for c in cvs]
        cfg = {"session": [(x["met"] + 0.5 * x["near"]) / n for x in full], "no_half": [(x["met"] + x["near"]) / n for x in full],
               "parsed_only": [(x["met"] + 0.5 * x["near"]) / n for x in parsed], "text_only": [x["met"] / n for x in text]}
        sims = cv_vecs @ np.asarray(encode_documents([sim_text(jd["title"], jd["description"])])[0], dtype=np.float32)
        base = cfg["session"]
        cfg["tiebreak"] = [b + 1e-3 * float(x) for b, x in zip(base, sims)]  # 1e-3 x cosine < một bước điểm (0,5/số kỹ năng)
        cfg["blend_0.1"] = [b + 0.1 * float(x) for b, x in zip(base, sims)]
        cfg["blend_0.25"] = [b + 0.25 * float(x) for b, x in zip(base, sims)]
        cfg["sim_only"] = [float(x) for x in sims]
        rows.append({"category": jd["category"], "job_id": jd["job_id"], "title": jd["title"], "skills": skills,
                     "zero_score_cvs": sum(s == 0 for s in cfg["session"]),
                     "mean_score_rel": round(float(np.mean([s for s, x in zip(cfg["session"], rel) if x])), 3),
                     "mean_score_other": round(float(np.mean([s for s, x in zip(cfg["session"], rel) if not x])), 3),
                     **{k: metrics(v, rel) for k, v in cfg.items()}})
        print(f"{jd['category']:<24} {jd['title'][:30]:<30} n={n:<2} session {rows[-1]['session']}", flush=True)
    names = ["session", "no_half", "parsed_only", "text_only", "tiebreak", "blend_0.1", "blend_0.25", "sim_only"]
    mean = {k: {m: round(float(np.mean([r[k][m] for r in rows])), 3) for m in ("p5", "p10", "ndcg10", "mrr", "auc")} for k in names}
    d = {"n_jd": len(rows), "n_cv": len(cvs), "random_p": round(N_CV / len(cvs), 3), "mean": mean, "rows": rows}
    (OUT / "session_ranking.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["# Xếp hạng CV theo JD của phiên", "",
         f"{len(rows)} JD thật ({N_JD} mỗi ngành) x {len(cvs)} CV thật Resume.csv ({N_CV} mỗi ngành, đọc bằng LLM lõi). CV đúng = cùng ngành với JD "
         f"({N_CV}/{len(cvs)}): nhãn thay thế cho độ phù hợp, không phải nhãn người chấm từng cặp. Xếp ngẫu nhiên: P@k = {d['random_p']}, AUC = 0,5.", "",
         "| Cấu hình | P@5 | P@10 | nDCG@10 | MRR | AUC |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['p5']} | {v['p10']} | {v['ndcg10']} | {v['mrr']} | {v['auc']} |" for k, v in mean.items()]
    L += ["", "session = như phiên (toàn văn CV, gần giống nửa điểm); no_half = gần giống tính đủ điểm; parsed_only = chỉ hồ sơ đã đọc; "
          "text_only = bỏ bước so nghĩa; tiebreak = session + cosine CV-JD chỉ phá hoà; blend_x = điểm + x * cosine; sim_only = chỉ cosine.", "", "## Từng JD (cấu hình session)", "",
          "| Ngành | JD | Số kỹ năng JD | P@5 | P@10 | nDCG@10 | AUC | Điểm TB CV cùng ngành | Điểm TB CV khác ngành | CV 0 điểm |", "|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['category']} | {r['title']} ({r['job_id']}) | {len(r['skills'])} | {r['session']['p5']} | {r['session']['p10']} | "
          f"{r['session']['ndcg10']} | {r['session']['auc']} | {r['mean_score_rel']} | {r['mean_score_other']} | {r['zero_score_cvs']}/{len(cvs)} |" for r in rows]
    (OUT / "session_ranking.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
