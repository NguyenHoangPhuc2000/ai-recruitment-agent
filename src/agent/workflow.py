"""
workflow.py
------------
LangGraph Agent JD -> CV:  parse_jd -> retrieve_candidates -> check_cv_integrity -> rank_candidates
                           -> generate_explanation -> log_to_db

CHẠY (từ src/)
  python -m agent.workflow --demo                                   # 1 JD mẫu, in báo cáo
  python -m agent.workflow --demo --jd-file jd.txt --k 10           # JD của bạn
  python -m agent.workflow                                          # eval end-to-end, JD từ Postgres
  python -m agent.workflow --jd-source csv --jd-csv jds.csv         # eval với JD từ CSV (job_id,title,description)

EVAL: chạy app.invoke() thật cho N JD (persist=False), chấm top-K CV trả về bằng WEAK LABEL theo ngành
(CV relevant nếu Category thuộc ngành suy từ title JD — cùng quy ước với Eval/embedding_benchmark.py).
Khác benchmark ở chỗ đi qua toàn bộ graph (JD parser, cv_guard, xếp hạng), nên đo đúng thứ người dùng nhận.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.nodes import (
    jd_parsing_node,
    candidate_retrieval_node,
    cv_integrity_node,
    reranking_node,
    explainable_reasoning_node,
    db_logging_node,
)

_SRC_DIR = Path(os.path.abspath(__file__)).parent.parent
_REPO_ROOT = _SRC_DIR.parent
_LOG_DIR = _REPO_ROOT / "logs"

DEFAULT_EVAL_K = 5
DEFAULT_EVAL_N_SAMPLES = 30
DEMO_JD = ("Registered Nurse for ICU. BSN required, 2+ years of acute care experience, "
           "patient assessment, medication administration, BLS/ACLS certification.")


def build_recruitment_agent():
    workflow = StateGraph(AgentState)

    workflow.add_node("parse_jd", jd_parsing_node)
    workflow.add_node("retrieve_candidates", candidate_retrieval_node)
    workflow.add_node("check_cv_integrity", cv_integrity_node)
    workflow.add_node("rank_candidates", reranking_node)
    workflow.add_node("generate_explanation", explainable_reasoning_node)
    workflow.add_node("log_to_db", db_logging_node)

    workflow.set_entry_point("parse_jd")
    workflow.add_edge("parse_jd", "retrieve_candidates")
    workflow.add_edge("retrieve_candidates", "check_cv_integrity")
    workflow.add_edge("check_cv_integrity", "rank_candidates")
    workflow.add_edge("rank_candidates", "generate_explanation")
    workflow.add_edge("generate_explanation", "log_to_db")
    workflow.add_edge("log_to_db", END)

    return workflow.compile()


# ---------------------------------------------------------------------------
# EVAL end-to-end
# ---------------------------------------------------------------------------
def run_evaluation(k: int = DEFAULT_EVAL_K, n_samples: int = DEFAULT_EVAL_N_SAMPLES, seed: int = 42,
                   jd_source: str = "pg", jd_csv: str = None) -> dict:
    sys.path.insert(0, str(_SRC_DIR / "embeddings" / "Eval"))
    import embedding_benchmark as eb  # noqa: E402
    from category_labels import CATEGORY_KEYWORDS  # noqa: E402
    from cv_search import get_index  # noqa: E402  (nodes.py đã thêm src/embeddings vào sys.path)
    from metrics import average_metrics, evaluate_single_query  # noqa: E402

    # Cân bằng ngành giống benchmark: lấy dư (~2 x n/24 JD mỗi ngành, thứ tự đã xáo) rồi giữ n_samples JD đầu.
    per_cat = 2 * -(-n_samples // len(CATEGORY_KEYWORDS))
    jd = eb.load_jds(jd_source, Path(jd_csv) if jd_csv else None, per_category=per_cat, seed=seed)
    rel = eb.relevant_sets(jd, get_index().cv)
    keep = [i for i, r in enumerate(rel) if r][:n_samples]
    if not keep:
        raise RuntimeError("Không có JD nào gán được ngành — kiểm tra nguồn JD (Postgres/CSV).")

    app = build_recruitment_agent()
    per_query_log = []
    start = time.perf_counter()
    for i in keep:
        row = jd.iloc[i]
        try:
            st = app.invoke({"raw_jd_text": row["text"], "top_k": k, "persist": False})
            ranked = [c["id"] for c in st.get("final_ranking_report", [])]
            logs = st.get("execution_logs", [])
        except Exception as e:
            ranked, logs = [], [f"app.invoke() lỗi: {type(e).__name__}: {e}"]
            print(f"[eval] Lỗi với job_id={row['job_id']}: {e}")
        per_query_log.append({"job_id": row["job_id"], "title": row["title"], "categories": sorted(row["cats"]),
                              "n_relevant": len(rel[i]), "retrieved_top_k": ranked, "execution_logs": logs,
                              **evaluate_single_query(ranked, rel[i], k)})

    metric_keys = ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "hit_rate_at_k")
    return {
        "pipeline": "build_recruitment_agent().invoke() — JD -> CV (cv_search + cv_guard)",
        "method_note": ("Weak label theo ngành: CV relevant nếu Category thuộc ngành suy từ title JD. "
                        "Mỗi JD có ~100 CV relevant nên recall@K thô thấp; đọc MRR / Hit@K / P@K."),
        "k": k,
        "n_samples": len(per_query_log),
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "averaged_metrics": average_metrics([{m: r[m] for m in metric_keys} for r in per_query_log]),
        "per_query": per_query_log,
    }


def _format_eval_report(result: dict) -> str:
    m, k = result["averaged_metrics"], result["k"]
    lines = [
        "=" * 72,
        "EVAL — python -m agent.workflow (JD -> CV, end-to-end)",
        "=" * 72,
        f"Timestamp (UTC): {result['timestamp_utc']}",
        f"K = {k} | N JD = {result['n_samples']} | Thời gian chạy = {result['elapsed_seconds']}s",
        f"Method note: {result['method_note']}",
        "-" * 72,
        f"Precision@{k} : {m['precision_at_k']:.4f}",
        f"Recall@{k}    : {m['recall_at_k']:.4f}",
        f"MRR          : {m['mrr']:.4f}",
        f"nDCG@{k}      : {m['ndcg_at_k']:.4f}",
        f"Hit Rate@{k}  : {m['hit_rate_at_k']:.4f}",
        "-" * 72,
        "Ví dụ 3 JD đầu tiên:",
    ]
    for row in result["per_query"][:3]:
        lines.append(f"  - job_id={row['job_id']} | title={row['title']!r} | ngành={row['categories']}")
        lines.append(f"      top-{k} CV -> {row['retrieved_top_k']}")
    lines.append("=" * 72)
    return "\n".join(lines)


def _write_eval_logs(result: dict):
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = _LOG_DIR / f"eval_workflow_{ts_tag}.json"
    log_path = _LOG_DIR / f"eval_workflow_{ts_tag}.log"
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    json_path.write_text(payload, encoding="utf-8")
    (_LOG_DIR / "eval_workflow_latest.json").write_text(payload, encoding="utf-8")
    log_path.write_text(_format_eval_report(result) + "\n", encoding="utf-8")
    return log_path, json_path


def _print_report(result: dict) -> None:
    print("\n--- KẾT QUẢ AGENT ---")
    print("parsed_jd:", result.get("parsed_jd"))
    for i, c in enumerate(result.get("final_ranking_report", []), 1):
        print(f"{i}. {c['name']} [{c['category']}] score={c['score']}  cv_guard={c['integrity_level']}")
        print(f"   {c['reason']}")
    print("\nexecution_logs:")
    for line in result.get("execution_logs", []):
        print("  -", line)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="AI Recruitment Agent (JD -> CV) — mặc định chạy eval end-to-end")
    cli.add_argument("--demo", action="store_true", help="Chạy 1 JD và in báo cáo thay vì eval")
    cli.add_argument("--jd-file", help="(demo) file .txt chứa JD; bỏ trống = JD mẫu")
    cli.add_argument("--k", type=int, default=DEFAULT_EVAL_K, help="Số CV trả về / K của metric")
    cli.add_argument("--no-persist", action="store_true", help="(demo) không ghi agent_runs")
    cli.add_argument("--n-samples", type=int, default=DEFAULT_EVAL_N_SAMPLES)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--jd-source", choices=["pg", "csv"], default="pg")
    cli.add_argument("--jd-csv", default=None, help="CSV job_id,title,description (khi --jd-source csv)")
    a = cli.parse_args()

    if a.demo:
        jd_text = Path(a.jd_file).read_text(encoding="utf-8") if a.jd_file else DEMO_JD
        _print_report(build_recruitment_agent().invoke(
            {"raw_jd_text": jd_text, "top_k": a.k, "persist": not a.no_persist}))
    else:
        if a.jd_source == "csv" and not a.jd_csv:
            cli.error("--jd-source csv cần --jd-csv")
        res = run_evaluation(a.k, a.n_samples, a.seed, a.jd_source, a.jd_csv)
        print(_format_eval_report(res))
        log_path, json_path = _write_eval_logs(res)
        print(f"\nĐã ghi log:\n  {log_path}\n  {json_path}")
