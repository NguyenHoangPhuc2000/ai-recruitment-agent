import json
import sys
import time

from agent.graph.workflow import build_job_recommendation_agent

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
