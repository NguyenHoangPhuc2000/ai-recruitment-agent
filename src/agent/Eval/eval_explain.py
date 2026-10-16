"""
eval_explain.py
----------------
So sánh các cách giải thích gợi ý việc làm (bước explain_jobs của Agent CV -> Job) trên CÙNG bộ cặp (CV, job):
24 CV (1/ngành, Resume.csv) x top-5 job từ lần eval CV -> Job gần nhất (logs/eval_cv2job_latest.json).
Mô tả job lấy từ fixture cv2job_jobs.jsonl (export 1 lần từ Postgres) -> chạy offline, không cần Docker.

Cách so:
  E0_current        : (commit 85e0d38) khớp = kỹ năng CV có nguyên văn trong JD; qwen2.5:3b liệt kê kỹ năng thiếu,
                      chỉ giữ cái có nguyên văn trong JD và không có trong CV; lý do = câu mẫu
  E1_extract_q25_3b : explain.py — qwen2.5:3b trích kỹ năng job -> so khớp nguyên văn/bge-m3 -> qwen2.5:3b diễn đạt
  E2_extract_q3_4b  : như E1 với qwen3:4b
Chỉ số tự động (không cần nhãn):
  grounding   : tỉ lệ kỹ năng job do LLM trích có ít nhất một từ nội dung xuất hiện trong JD (đo bịa)
  contradict  : tỉ lệ kỹ năng "thiếu" thật ra có trong CV (nguyên văn trong text CV, hoặc cosine >= 0.80 với kỹ năng CV)
  n_matched / n_missing / pct_jobs_with_missing : mức thông tin
  latency_s / job, fallback_rate
Kèm explain_samples.md: 20 cặp ngẫu nhiên, mỗi cách một dòng, để người đọc kiểm tay.

CHẠY (từ src/)
  python -m agent.Eval.eval_explain                 # cả 3 cách
  python -m agent.Eval.eval_explain --only E2_extract_q3_4b --limit 5
ĐẦU RA: src/agent/Eval/results/explain_eval.{json,md}, explain_samples.md
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import agent.nodes  # noqa: F401  (thiết lập sys.path cho embeddings/, parsers/)
from agent.explain import SkillMatcher, _has, cv_phrases, explain_job

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
JOBS_FIXTURE = _HERE / "cv2job_jobs.jsonl"
BACKFILL = _HERE / "cv2job_backfill.jsonl"
CVS_FIXTURE = _HERE / "cv2job_cvs.jsonl"
EVAL_LOG = _SRC.parent / "logs" / "eval_cv2job_latest.json"
OUT_DIR = _HERE / "results"
_STOP = {"and", "or", "of", "the", "a", "an", "in", "with", "for", "to", "skills", "skill", "experience",
         "knowledge", "ability", "strong", "proficiency", "years", "year", "degree"}


def _content_words(s: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9+#]+", s.lower()) if w not in _STOP and len(w) > 1]


def grounded(skill: str, job_text: str) -> bool:
    words = _content_words(skill)
    return bool(words) and any(_has(w, job_text) for w in words)


# --------------------------------------------------------------------------
# Fixture
# --------------------------------------------------------------------------
def load_pairs() -> List[Dict]:
    """[(cv, jobs)] — parse CV bằng cv_parser (qwen2.5:3b) một lần, cache vào cv2job_cvs.jsonl."""
    jobs = {j["job_id"]: j for j in map(json.loads, JOBS_FIXTURE.open(encoding="utf-8"))}
    log = json.loads(EVAL_LOG.read_text(encoding="utf-8"))
    cached = {c["cv_id"]: c for c in map(json.loads, CVS_FIXTURE.open(encoding="utf-8"))} if CVS_FIXTURE.exists() else {}
    if len(cached) < len(log["per_query"]):
        from parsers.cv_parser import parse_cv

        resumes = pd.read_csv(_SRC / "db" / "Resume" / "Resume.csv")
        resumes["ID"] = resumes["ID"].astype(str)
        text_by_id = dict(zip(resumes["ID"], resumes["Resume_str"]))
        with CVS_FIXTURE.open("a", encoding="utf-8") as f:
            for q in log["per_query"]:
                cid = str(q["cv_id"])
                if cid in cached:
                    continue
                res = parse_cv(text_by_id[cid], is_text=True)
                cached[cid] = {"cv_id": cid, "category": q["category"], "text": res["text"], "parsed": res["fields"]}
                f.write(json.dumps(cached[cid], ensure_ascii=False) + "\n")
                print(f"  parsed CV {cid} ({q['category']})", flush=True)
    # fixture parse trước khi cv_parser tính số năm bằng code (parsers/experience.py) -> áp lại như agent chạy thật,
    # "Current" = năm cuối ghi trong CV (CV Resume.csv viết ~2015-2021; tính tới hôm nay thì 8 năm thành 19)
    from parsers.experience import latest_year_as_of, years_of_experience

    for c in cached.values():
        c["parsed"]["years_experience"] = years_of_experience(c["text"], c["parsed"].get("years_experience"),
                                                              as_of=latest_year_as_of(c["text"]))[0]
    top = {str(q["cv_id"]): [jobs[j["job_id"]] for j in q["retrieved"] if j["job_id"] in jobs] for q in log["per_query"]}
    return [{"cv": cached[cid], "jobs": _dedupe_top(cached[cid], top[cid])} for cid in top]


def _dedupe_top(cv: Dict, jobs: List[Dict], k: int = 5) -> List[Dict]:
    """Top-k của log eval sinh trước khi gộp tin trùng (4/24 CV có 2-4 bản sao một tin). Gộp như agent
    (agent/dedupe.py, retrieve_jobs); thiếu thì bù job kế tiếp từ search hiện tại (hybrid 0,9, text CV 2000 ký tự),
    cache ở cv2job_backfill.jsonl để chạy lại không cần Postgres."""
    from agent.dedupe import dedupe_jobs

    out = dedupe_jobs(jobs)
    if len(out) >= k:
        return out[:k]
    from agent.Eval.tune_cv2job_weights import run_searches

    runs = run_searches([cv], [0.9], 10, BACKFILL)
    extra = next(r["jobs"] for r in runs if r["cv_id"] == cv["cv_id"] and r["query"] == "rawtext" and r["sw"] == 0.9)
    return dedupe_jobs(out + extra)[:k]


# --------------------------------------------------------------------------
# Các cách giải thích -> {job_skills, matched_skills, missing_skills, reason, latency_s, method}
# --------------------------------------------------------------------------
def e0_current(job: Dict, cv: Dict, cv_text: str) -> Dict:
    from agent.job_nodes import _llm_explain_one, _matched_skills, _reason
    from security.cv_guard import wrap_untrusted

    t0 = time.perf_counter()
    skills = cv.get("skills") or []
    matched = _matched_skills(job, skills)
    text = f"{job.get('title', '')} {job.get('description', '')}"
    cv_block = wrap_untrusted(f"Title: {cv.get('title', '')}\nYears of experience: {cv.get('years_experience')}\n"
                              f"Education: {cv.get('education', '')}\nSkills: {', '.join(skills)}")
    method, raw = "llm", []
    try:
        out, _ = _llm_explain_one(cv_block, job, matched)
        raw = [str(s) for s in out.get("missing_skills") or []]
    except Exception:
        method = "fallback"
    missing = [s for s in raw if _has(s, text) and not _has(s, cv_text) and s not in matched][:5]
    return {"job_skills": raw, "matched_skills": matched, "missing_skills": missing,
            "reason": _reason(job, cv, matched, missing, len(skills)),
            "latency_s": time.perf_counter() - t0, "method": method}


def make_extract(model: str):
    matcher = SkillMatcher()

    def run(job: Dict, cv: Dict, cv_text: str) -> Dict:
        return explain_job(job, cv, cv_text, matcher, model=model, verbalize=True, use_cache=False)  # đo đủ chi phí
    return run


METHODS = {"E0_current": lambda: e0_current,
           "E1_extract_q25_3b": lambda: make_extract("qwen2.5:3b"),
           "E2_extract_q3_4b": lambda: make_extract("qwen3:4b")}


# --------------------------------------------------------------------------
def score(res: Dict, job: Dict, cv: Dict, cv_text: str, judge: SkillMatcher) -> Dict:
    text = f"{job.get('title', '')} {job.get('description', '')}"
    js, miss = res["job_skills"], res["missing_skills"]
    cv_sk = cv_phrases(cv)
    contra = 0
    if miss:
        sims = judge.encode(miss) @ judge.encode(cv_sk).T if cv_sk else np.zeros((len(miss), 0))
        contra = sum(1 for i, s in enumerate(miss) if _has(s, cv_text) or (sims.shape[1] and sims[i].max() >= 0.80))
    return {"n_job_skills": len(js), "grounded": sum(grounded(s, text) for s in js),
            "n_matched": len(res["matched_skills"]), "n_missing": len(miss), "contradict": contra,
            "latency_s": res["latency_s"], "fallback": float(res["method"] != "llm")}


def main():
    ap = argparse.ArgumentParser(description="So sánh cách giải thích CV -> Job")
    ap.add_argument("--only", choices=list(METHODS), default=None)
    ap.add_argument("--limit", type=int, default=None, help="Số CV (mỗi CV 5 job)")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pairs = load_pairs()[: args.limit]
    judge = SkillMatcher()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = OUT_DIR / "explain_predictions.jsonl"
    prev = [r for r in map(json.loads, pred_path.open(encoding="utf-8"))] if pred_path.exists() else []
    rows = []
    for name in ([args.only] if args.only else list(METHODS)):
        print(f"\n>>> {name}", flush=True)
        fn = METHODS[name]()
        for i, p in enumerate(pairs):
            cv, cv_text = p["cv"]["parsed"], p["cv"]["text"]
            for job in p["jobs"]:
                res = fn(job, cv, cv_text)
                rows.append({"method": name, "cv_id": p["cv"]["cv_id"], "job_id": job["job_id"],
                             "job_title": job["title"], **{k: res[k] for k in ("job_skills", "matched_skills",
                                                                                "missing_skills", "reason")},
                             **score(res, job, cv, cv_text, judge)})
            print(f"  [{name}] {i + 1}/{len(pairs)} CV {p['cv']['category']}", flush=True)
    done = {r["method"] for r in rows}
    rows += [r for r in prev if r["method"] not in done]
    with pred_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df = pd.DataFrame(rows)
    g = df.groupby("method")
    summary = pd.DataFrame({
        "n_pairs": g.size(),
        "job_skills/job": g["n_job_skills"].mean(),
        "grounding": g["grounded"].sum() / g["n_job_skills"].sum().replace(0, np.nan),
        "matched/job": g["n_matched"].mean(),
        "missing/job": g["n_missing"].mean(),
        "pct_jobs_with_missing": g["n_missing"].apply(lambda s: (s > 0).mean()),
        "contradict_rate": g["contradict"].sum() / g["n_missing"].sum().replace(0, np.nan),
        "latency_s/job": g["latency_s"].mean(),
        "fallback_rate": g["fallback"].mean(),
    }).round(3)
    (OUT_DIR / "explain_eval.json").write_text(summary.to_json(orient="index", force_ascii=False, indent=2), encoding="utf-8")

    rng = random.Random(args.seed)
    keys = sorted({(r["cv_id"], r["job_id"]) for r in rows})
    sample = rng.sample(keys, min(args.samples, len(keys)))
    md = [f"# Mẫu giải thích CV -> Job ({len(sample)} cặp ngẫu nhiên, seed {args.seed})\n"]
    cvs = {p["cv"]["cv_id"]: p["cv"] for p in pairs}
    for cid, jid in sample:
        same = [r for r in rows if r["cv_id"] == cid and r["job_id"] == jid]
        cv = cvs.get(cid, {}).get("parsed", {})
        md.append(f"\n## CV {cid} ({cv.get('title', '')}; kỹ năng: {', '.join(cv.get('skills') or [])}) -> {same[0]['job_title']}\n")
        for r in sorted(same, key=lambda r: r["method"]):
            md.append(f"- **{r['method']}** — khớp: {r['matched_skills']} | thiếu: {r['missing_skills']}\n  - {r['reason']}")
    (OUT_DIR / "explain_samples.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT_DIR / "explain_eval.md").write_text("# So sánh cách giải thích CV -> Job\n\n" + summary.to_markdown() + "\n",
                                             encoding="utf-8")
    pd.set_option("display.width", 200)
    print("\n" + summary.to_string())
    print(f"\nĐã lưu: {OUT_DIR}")


if __name__ == "__main__":
    main()
