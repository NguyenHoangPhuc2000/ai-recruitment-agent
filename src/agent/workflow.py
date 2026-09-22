import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.nodes import (
    jd_parsing_node,
    candidate_retrieval_node,
    reranking_node,
    explainable_reasoning_node,
    db_logging_node
)

# ---------------------------------------------------------------------------
# sys.path cho phần EVAL bên dưới: metrics.py va get_db_connection() nam o
# src/embeddings/ (nodes.py da tu them thu muc nay khi import search.py/
# jd_parser.py, nhung eval can them de import truc tiep metrics/db o day).
# ---------------------------------------------------------------------------
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))  # src/agent/ -> can len 1 cap
_SRC_DIR = os.path.dirname(_SRC_DIR)  # src/
_EMBEDDINGS_DIR = os.path.join(_SRC_DIR, "embeddings")
if _EMBEDDINGS_DIR not in sys.path:
    sys.path.insert(0, _EMBEDDINGS_DIR)

_REPO_ROOT = Path(_SRC_DIR).parent
_LOG_DIR = _REPO_ROOT / "logs"

DEFAULT_EVAL_K = 5
DEFAULT_EVAL_N_SAMPLES = 30


def build_recruitment_agent():
    # Khởi tạo Graph với State
    workflow = StateGraph(AgentState)
    
    # Thêm các Node vào Đồ thị
    workflow.add_node("parse_jd", jd_parsing_node)
    workflow.add_node("retrieve_candidates", candidate_retrieval_node)
    workflow.add_node("rerank_candidates", reranking_node)
    workflow.add_node("generate_explanation", explainable_reasoning_node)
    workflow.add_node("log_to_db", db_logging_node)
    
    # Thiết lập Luồng thực thi (Edges)
    workflow.set_entry_point("parse_jd")
    workflow.add_edge("parse_jd", "retrieve_candidates")
    workflow.add_edge("retrieve_candidates", "rerank_candidates")
    workflow.add_edge("rerank_candidates", "generate_explanation")
    workflow.add_edge("generate_explanation", "log_to_db")
    workflow.add_edge("log_to_db", END)
    
    # Compile graph
    app = workflow.compile()
    return app


# ---------------------------------------------------------------------------
# EVAL — do Precision@K/Recall@K/MRR/nDCG@K/Hit Rate@K (dung theo slide 9
# cua deck Capstone Review 1) cho 2 baseline that (JD Parser + Candidate
# Retrieval) BANG CACH GOI DUNG app.invoke() nhu tren, khong tu ghep lai
# node/glue code o cho khac. Day la hanh vi MAC DINH khi chay
# `python -m agent.workflow` — dung entry point production de eval, thay
# vi viet script rieng goi vong qua workflow nay.
#
# VE GOLD LABELS: chua co CV that ket noi (candidate_retrieval_node tra ve
# JOB POSTING, khong phai CV — xem canh bao dau file nodes.py) nen chua co
# tap nhan CV-JD that. Proxy dung o day: lay ngau nhien N job posting that
# tu job_postings, dung chinh description cua no lam "raw_jd_text" dau vao,
# roi hoi he thong co tim lai duoc chinh job_id do khong (self-retrieval
# qua DUNG graph production, ke ca nhieu do JD Parser trich sai/thieu
# field). Day la chan duoi end-to-end, KHONG thay eval CV-JD that o Phase 2.
# ---------------------------------------------------------------------------


def _sample_jobs(n_samples: int) -> list[dict]:
    """Lay ngau nhien n_samples job posting that (job_id, title,
    description) tu job_postings — description dong vai tro 'raw JD
    text' dau vao cho app.invoke()."""
    from db import get_db_connection  # sys.path da co embeddings/ o tren

    conn = get_db_connection()
    if not conn:
        return []
    cur = conn.cursor()
    try:
        cur.execute(
            """
            SELECT job_id, title, description
            FROM job_postings
            WHERE description IS NOT NULL AND description <> ''
            ORDER BY random()
            LIMIT %s;
            """,
            (n_samples,),
        )
        rows = cur.fetchall()
        return [{"job_id": r[0], "title": r[1], "description": r[2]} for r in rows]
    finally:
        cur.close()
        conn.close()


def run_evaluation(k: int = DEFAULT_EVAL_K, n_samples: int = DEFAULT_EVAL_N_SAMPLES, seed: int | None = 42) -> dict:
    """Chay eval end-to-end bang cach goi build_recruitment_agent().invoke()
    nhieu lan — CHINH LA nhung gi `python -m agent.workflow` thuc thi that,
    khong phai mot pipeline duoc ghep lai rieng."""
    from metrics import average_metrics, evaluate_single_query  # sys.path da co embeddings/

    if seed is not None:
        random.seed(seed)

    sampled_jobs = _sample_jobs(n_samples)
    if not sampled_jobs:
        raise RuntimeError(
            "Khong lay duoc job posting nao tu job_postings — kiem tra "
            "ket noi DB va da chay `python main.py ingest` chua."
        )

    app = build_recruitment_agent()  # build 1 lan, invoke nhieu lan

    if k > 5:
        print(
            f"[eval] CANH BAO: candidate_retrieval_node dang hardcode k=5 "
            f"khi goi search (xem nodes.py), nen voi --k={k} cac rank 6..{k} "
            f"se luon thieu du lieu. Sua candidate_retrieval_node de nhan k "
            f"tu ben ngoai neu can eval @{k} chinh xac."
        )

    per_query_log = []
    start = time.perf_counter()

    for job in sampled_jobs:
        gold_job_id = job["job_id"]
        raw_jd_text = job["description"]

        try:
            result_state = app.invoke({"raw_jd_text": raw_jd_text})
            parsed_jd = result_state.get("parsed_jd", {})
            retrieved_candidates = result_state.get("retrieved_candidates", [])
            execution_logs = result_state.get("execution_logs", [])
            ranked_job_ids = [c.get("id") for c in retrieved_candidates]
        except Exception as e:
            parsed_jd, ranked_job_ids, execution_logs = {}, [], []
            print(f"[eval] Loi khi chay app.invoke() cho job_id={gold_job_id}: {e}")

        metrics_for_query = evaluate_single_query(ranked_job_ids, {gold_job_id}, k)
        per_query_log.append(
            {
                "source_job_id": gold_job_id,
                "source_title": job["title"],
                "parsed_jd": parsed_jd,
                "retrieved_top_k": ranked_job_ids,
                "found_self": gold_job_id in ranked_job_ids,
                "execution_logs": execution_logs,
                **metrics_for_query,
            }
        )

    elapsed = time.perf_counter() - start
    averaged = average_metrics(
        [
            {kk: vv for kk, vv in row.items() if kk in (
                "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "hit_rate_at_k"
            )}
            for row in per_query_log
        ]
    )

    return {
        "pipeline": "python -m agent.workflow (build_recruitment_agent().invoke(), entry point production)",
        "method_note": (
            "Self-retrieval qua DUNG graph production: input = description that cua "
            "chinh job posting, chay qua app.invoke({'raw_jd_text': ...}). Chi lay "
            "state['parsed_jd'] va state['retrieved_candidates'] (2 baseline that: "
            "JD Parser + Candidate Retrieval) de tinh metric, bo qua output 3 node "
            "MOCK phia sau (rerank/explain/log). Relevant = chinh job_id do. CHUA "
            "phai eval CV-JD that (CV-side pipeline chua noi, xem agent/nodes.py)."
        ),
        "k": k,
        "n_samples": len(sampled_jobs),
        "elapsed_seconds": round(elapsed, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "averaged_metrics": averaged,
        "per_query": per_query_log,
    }


def _format_eval_report(result: dict) -> str:
    m = result["averaged_metrics"]
    lines = [
        "=" * 72,
        "EVAL — python -m agent.workflow (JD Parser -> Candidate Retrieval)",
        "=" * 72,
        f"Timestamp (UTC): {result['timestamp_utc']}",
        f"K = {result['k']} | N queries = {result['n_samples']} | "
        f"Thoi gian chay = {result['elapsed_seconds']}s",
        f"Method note: {result['method_note']}",
        "-" * 72,
        f"Precision@{result['k']} : {m['precision_at_k']:.4f}",
        f"Recall@{result['k']}    : {m['recall_at_k']:.4f}",
        f"MRR              : {m['mrr']:.4f}",
        f"nDCG@{result['k']}      : {m['ndcg_at_k']:.4f}",
        f"Hit Rate@{result['k']}  : {m['hit_rate_at_k']:.4f}",
        "-" * 72,
        "Vi du 3 query dau tien:",
    ]
    for row in result["per_query"][:3]:
        lines.append(f"  - source_job_id={row['source_job_id']} | title={row['source_title']!r}")
        lines.append(f"      parsed_jd -> {row['parsed_jd']}")
        lines.append(f"      top-{result['k']} retrieved -> {row['retrieved_top_k']}")
        lines.append(f"      found_self={row['found_self']}")
        lines.append(f"      execution_logs (that) -> {row['execution_logs']}")
    lines.append("=" * 72)
    return "\n".join(lines)


def _write_eval_logs(result: dict) -> tuple[Path, Path]:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    json_path = _LOG_DIR / f"eval_workflow_{ts_tag}.json"
    log_path = _LOG_DIR / f"eval_workflow_{ts_tag}.log"
    latest_json_path = _LOG_DIR / "eval_workflow_latest.json"

    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path.write_text(_format_eval_report(result) + "\n", encoding="utf-8")

    return log_path, json_path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="AI Recruitment Agent — mac dinh chay EVAL 2 baseline that")
    cli.add_argument("--k", type=int, default=DEFAULT_EVAL_K, help="Top-K de tinh metric (mac dinh 5, khop k hardcode trong nodes.py)")
    cli.add_argument("--n-samples", type=int, default=DEFAULT_EVAL_N_SAMPLES, help="So job posting lay mau de eval (mac dinh 30)")
    cli.add_argument("--seed", type=int, default=42, help="Seed random sampling (tai lap ket qua)")
    cli.add_argument("--demo", action="store_true", help="Bo qua eval, chay 1 lan demo don gian nhu truoc (1 JD hardcode, in final_ranking_report)")
    cli_args = cli.parse_args()

    if cli_args.demo:
        agent = build_recruitment_agent()
        initial_state = {"raw_jd_text": "Tuyển lập trình viên Python kinh nghiệm 2 năm, biết Docker."}
        result = agent.invoke(initial_state)
        print("\n--- KẾT QUẢ AGENT THỰC THI (demo) ---")
        print(result["final_ranking_report"])
    else:
        eval_result = run_evaluation(k=cli_args.k, n_samples=cli_args.n_samples, seed=cli_args.seed)
        print(_format_eval_report(eval_result))
        log_path, json_path = _write_eval_logs(eval_result)
        print(f"\nDa ghi log:\n  {log_path}\n  {json_path}")
