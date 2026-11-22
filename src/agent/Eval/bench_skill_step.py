"""
bench_skill_step.py
--------------------
A/B bước kỹ năng của rank_jobs / career_advice (agent/explain.explain_jobs) trên CÙNG các nhóm job, không đụng cache thật:
  old  : gọi LLM tuần tự, encode mọi cụm (CV + job) một lô sau cùng            (trước 2026-10-14)
  new  : LLM_PARALLEL luồng, mỗi luồng encode luôn cụm kỹ năng job vừa trích (chồng lên lúc chờ LLM)
Hai trạng thái cache:
  cold : job chưa có kỹ năng, cụm chưa có vector (cache bộ nhớ + DB bị tắt, không ghi gì)
  warm : kỹ năng job đã có (cả hai); new còn có sẵn vector cụm job (bảng skill_phrase_emb)
Nhóm job = 10 job top hybrid của mỗi CV (như rank_jobs). Thứ tự old/new đảo xen kẽ giữa các nhóm.

CHẠY (từ src/, cần Postgres + Ollama):  python -m agent.Eval.bench_skill_step --n 8
ĐẦU RA: agent/Eval/results/latency_v2/bench_skill_step.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import agent.nodes  # noqa: F401  (sys.path cho embeddings/: db, search)
import agent.explain as ex
from agent.Eval.eval_latency import CV_DIR, _HERE


def pools(n: int):
    from agent.job_nodes import build_job_query
    from parsers.cv_parser import parse_cv
    from search import weighted_hybrid_search_top_k

    out = []
    for cv_file in sorted((CV_DIR / "pdf").glob("cv_*.pdf"))[-n:]:  # CV cuối bộ (cv_05x), chưa dùng ở lượt đo nào
        res = parse_cv(str(cv_file))
        cvd, text = res["fields"], res["text"]
        jobs = weighted_hybrid_search_top_k(build_job_query(cvd, text), k=10)
        out.append((cv_file.name, cvd, text, jobs))
    return out


def run(variant: str, cache: str, cv, text, jobs, skills_mem):
    """Một lần explain_jobs; trả số giây. skills_mem: kỹ năng đã trích ở lần cold (dùng cho warm)."""
    ex._cache = dict(skills_mem) if cache == "warm" else {}
    ex._vec_cache.clear()
    if variant == "old":
        ex.LLM_PARALLEL = 1
        ex.SkillMatcher.warm = lambda self, phrases: None
    else:
        ex.LLM_PARALLEL = PAR
        ex.SkillMatcher.warm = _WARM
        if cache == "warm":  # vector cụm job đã có từ lần trước (bảng skill_phrase_emb)
            m = ex.SkillMatcher()
            phr = list(dict.fromkeys(p for sk in skills_mem.values() for p in ex.normalize_skills(sk)))
            ex._vec_cache.update(zip(phr, m._encode_raw(phr)))
    t = time.perf_counter()
    res = ex.explain_jobs(jobs, cv, text, verbalize=False)
    return time.perf_counter() - t, res


def main():
    global PAR, _WARM
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    PAR, _WARM = ex.LLM_PARALLEL, ex.SkillMatcher.warm
    # không đọc / ghi cache thật
    ex.prefetch_job_skills = lambda jobs, model=ex.DEFAULT_MODEL: 0
    ex._persist = lambda *a, **k: None
    import db

    db.fetch_phrase_vectors = lambda phrases, model: {}
    db.store_phrase_vectors = lambda rows, model: 0
    ex._load_cache = lambda: ex._cache

    rows = []
    for i, (name, cv, text, jobs) in enumerate(pools(args.n)):
        rec = {"cv": name, "n_jobs": len(jobs)}
        order = ("old", "new") if i % 2 == 0 else ("new", "old")
        skills_mem, results = {}, {}
        for v in order:
            sec, res = run(v, "cold", cv, text, jobs, {})
            rec[f"{v}_cold"] = round(sec, 2)
            results[v] = res
            skills_mem = skills_mem or dict(ex._cache)  # kỹ năng thô vừa trích (cached_job_skills ghi vào _cache)
        for v in order:
            sec, res = run(v, "warm", cv, text, jobs, skills_mem)
            rec[f"{v}_warm"] = round(sec, 2)
            results[f"{v}_warm"] = res
        # cùng kỹ năng job (warm) -> khớp / thiếu phải trùng nhau giữa old và new
        rec["same_match_warm"] = all(a["matched_skills"] == b["matched_skills"] and a["missing_skills"] == b["missing_skills"]
                                     for a, b in zip(results["old_warm"], results["new_warm"]))
        rows.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    summ = {k: round(statistics.median(r[k] for r in rows), 2) for k in ("old_cold", "new_cold", "old_warm", "new_warm")}
    summ.update(n=len(rows), llm_parallel=PAR, same_match_warm=all(r["same_match_warm"] for r in rows),
                speedup_cold=round(summ["old_cold"] / summ["new_cold"], 2),
                speedup_warm=round(summ["old_warm"] / summ["new_warm"], 2))
    out = _HERE / "results" / "latency_v2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench_skill_step.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print("median (s):", json.dumps(summ, ensure_ascii=False))
    from eval_tracking import log_eval

    log_eval("bench_skill_step", summ, vars(args), [out / "bench_skill_step.json"])


if __name__ == "__main__":
    main()
