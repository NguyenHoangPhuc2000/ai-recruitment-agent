"""
demo_timed.py — chạy trọn Agent CV -> Job cho 1 hay nhiều CV, đo thời gian từng node (LangGraph stream),
in hồ sơ parse, top-k job (rerank, kỹ năng khớp/thiếu, lý do), token và log; ghi agent_runs (persist=True).
Cần Postgres cv_matching + Ollama (qwen2.5:3b, qwen3:4b). Chạy từ src/:
  python -m agent.Eval.demo_timed parsers/Eval/cv_synth/pdf/cv_007.pdf parsers/Eval/cv_synth/images/cv_003.png
"""
import json
import sys
import time

from agent.workflow import build_job_recommendation_agent

app = build_job_recommendation_agent()
for cv_file in sys.argv[1:]:
    print(f"\n==================== {cv_file} ====================", flush=True)
    state = {"mode": "cv_to_job", "cv_file": cv_file, "top_k": 5, "persist": True}
    final, t_all = dict(state), time.perf_counter()
    t = time.perf_counter()
    for upd in app.stream(state, stream_mode="updates"):
        for node, out in upd.items():
            print(f"  [{node:<14}] {time.perf_counter() - t:6.1f}s", flush=True)
            final.update(out or {})
        t = time.perf_counter()
    print(f"  TỔNG {time.perf_counter() - t_all:.1f}s")
    cv = final.get("parsed_cv", {})
    print("parsed_cv:", json.dumps({k: cv.get(k) for k in ("name", "title", "years_experience", "education")}, ensure_ascii=False),
          "| skills:", (cv.get("skills") or [])[:8])
    for i, r in enumerate(final.get("final_ranking_report", []), 1):
        print(f"{i}. {r['name'][:60]} [{r.get('company')}] {r.get('experience_level')} | rerank={r.get('rerank_score')}")
        print(f"   khớp: {r['matched_skills'][:6]} | thiếu: {r['missing_skills'][:6]}")
        print(f"   {r['reason'][:300]}")
    print("token_usage:", final.get("token_usage"))
    for line in final.get("execution_logs", []):
        print("  -", line)
