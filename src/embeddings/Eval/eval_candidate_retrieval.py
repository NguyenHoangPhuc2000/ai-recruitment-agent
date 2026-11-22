"""
eval_candidate_retrieval.py
-----------------------------
>>> SCRIPT NÀY CHỈ DÙNG ĐỂ DEBUG RIÊNG BASELINE #2 <<<
Số liệu đưa vào slide 6 của deck PHẢI lấy từ
agent/Eval/eval_pipeline.py (eval end-to-end cả 2 baseline nối tiếp
nhau đúng như pipeline thật) — script ở đây bỏ qua hoàn toàn baseline
#1 (JD Parser), dùng thẳng title sạch làm query nên KHÔNG phản ánh
nhiễu do JD Parser trích sai/thiếu skill gây ra ở bước sau. Chỉ chạy
file này khi cần cô lập lỗi (vd. nghi ngờ bug nằm ở riêng Hybrid
Search, không phải do JD Parser).

Đo Precision@K, Recall@K, MRR, nDCG@K, Hit Rate@K cho baseline
"Candidate Retrieval (Hybrid Search)" — slide 6 của deck Capstone
Review 1 — dùng weighted_hybrid_search_top_k() thật (không mock),
đúng công thức đã cài trong search.py.

VỀ GOLD LABELS (đọc trước khi diễn giải số liệu):
    Baseline hiện tại CHƯA có CV thật kết nối (xem "Limitation" ở
    slide 6: "Retrieves job postings, not real CVs yet"), nên KHÔNG
    tồn tại tập nhãn CV-JD thật để tính Precision/Recall/MRR/nDCG kiểu
    chuẩn (query = CV, relevant = các JD phù hợp do người gán nhãn).

    Script này dùng một proxy tạm thời, tự-giám-sát (self-retrieval
    sanity check), CHỈ để baseline có con số thật thay vì bỏ trống:
        - Lấy ngẫu nhiên N job posting đã có trong DB.
        - Query = title của chính job đó.
        - "Relevant" = duy nhất job_id của chính nó.
        - Hỏi: hybrid search có tìm lại được chính job posting đó,
          giữa hàng ngàn job khác, chỉ từ title hay không?
    Đây là chặn dưới rất dễ (easy upper-bound sanity test), KHÔNG thay
    thế cho eval CV-JD thật ở Phase 2 khi CV-side Qdrant pipeline được
    nối — phải nêu rõ điều này khi đưa số liệu vào slide/báo cáo.

Cách chạy (cần Postgres/pgvector đã có dữ liệu — `python main.py ingest`
đã chạy trước đó):
    cd src/embeddings
    python Eval/eval_candidate_retrieval.py
    python Eval/eval_candidate_retrieval.py --k 5 --n-samples 50

Output:
    - In bảng kết quả trung bình ra console.
    - Ghi log chi tiết (per-query + trung bình) vào:
        <repo_root>/logs/eval_candidate_retrieval_<timestamp>.log   (đọc bằng mắt)
        <repo_root>/logs/eval_candidate_retrieval_<timestamp>.json  (đọc bằng máy)
        <repo_root>/logs/eval_candidate_retrieval_latest.json       (luôn trỏ tới lần chạy gần nhất)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# eval_candidate_retrieval.py nằm ở src/embeddings/Eval/, còn
# search.py/db.py/metrics.py nằm ở src/embeddings/ (thư mục cha) —
# thêm thư mục cha vào sys.path để import phẳng, giống search_test.py.
_EMBEDDINGS_DIR = Path(__file__).resolve().parent.parent
if str(_EMBEDDINGS_DIR) not in sys.path:
    sys.path.insert(0, str(_EMBEDDINGS_DIR))

from db import get_db_connection  # noqa: E402
from metrics import average_metrics, evaluate_single_query  # noqa: E402
from search import weighted_hybrid_search_top_k  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_LOG_DIR = _REPO_ROOT / "logs"

DEFAULT_K = 5
DEFAULT_N_SAMPLES = 30


def _sample_jobs(n_samples: int) -> list[dict]:
    """Lấy ngẫu nhiên n_samples job posting thật từ DB (job_id + title)
    làm nguồn sinh query cho eval. Trả về [] nếu bảng rỗng/không kết
    nối được (caller sẽ báo lỗi rõ ràng thay vì crash im lặng)."""
    conn = get_db_connection()
    if not conn:
        return []
    cur = conn.cursor()
    try:
        cur.execute(
            """
            SELECT job_id, title
            FROM job_postings
            WHERE title IS NOT NULL AND title <> ''
            ORDER BY random()
            LIMIT %s;
            """,
            (n_samples,),
        )
        rows = cur.fetchall()
        return [{"job_id": r[0], "title": r[1]} for r in rows]
    finally:
        cur.close()
        conn.close()


def run_eval(k: int = DEFAULT_K, n_samples: int = DEFAULT_N_SAMPLES, seed: int | None = 42) -> dict:
    if seed is not None:
        random.seed(seed)

    sampled_jobs = _sample_jobs(n_samples)
    if not sampled_jobs:
        raise RuntimeError(
            "Không lấy được job posting nào từ job_postings — kiểm tra "
            "kết nối DB và đã chạy `python main.py ingest` chưa."
        )

    per_query_log = []
    start = time.perf_counter()

    for job in sampled_jobs:
        query = job["title"]
        gold_job_id = job["job_id"]

        results = weighted_hybrid_search_top_k(query, k=k, candidate_pool_size=max(100, k * 10))
        ranked_ids = [r["job_id"] for r in results]

        metrics_for_query = evaluate_single_query(ranked_ids, {gold_job_id}, k)
        per_query_log.append(
            {
                "query_job_id": gold_job_id,
                "query_title": query,
                "retrieved_top_k": ranked_ids,
                "found_self": gold_job_id in ranked_ids,
                **metrics_for_query,
            }
        )

    elapsed = time.perf_counter() - start
    averaged = average_metrics([{k2: v for k2, v in row.items() if k2 in (
        "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "hit_rate_at_k"
    )} for row in per_query_log])

    return {
        "baseline": "Candidate Retrieval (Hybrid Search) — weighted_hybrid_search_top_k",
        "method_note": (
            "Self-retrieval sanity proxy: query = job title, relevant = chinh job_id do. "
            "CHUA phai eval CV-JD that (CV-side pipeline chua noi)."
        ),
        "k": k,
        "n_samples": len(sampled_jobs),
        "elapsed_seconds": round(elapsed, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "averaged_metrics": averaged,
        "per_query": per_query_log,
    }


def _format_report(result: dict) -> str:
    m = result["averaged_metrics"]
    lines = [
        "=" * 64,
        "EVAL — Candidate Retrieval (Hybrid Search) baseline",
        "=" * 64,
        f"Timestamp (UTC): {result['timestamp_utc']}",
        f"K = {result['k']} | N queries = {result['n_samples']} | "
        f"Thoi gian chay = {result['elapsed_seconds']}s",
        f"Method note: {result['method_note']}",
        "-" * 64,
        f"Precision@{result['k']} : {m['precision_at_k']:.4f}",
        f"Recall@{result['k']}    : {m['recall_at_k']:.4f}",
        f"MRR              : {m['mrr']:.4f}",
        f"nDCG@{result['k']}      : {m['ndcg_at_k']:.4f}",
        f"Hit Rate@{result['k']}  : {m['hit_rate_at_k']:.4f}",
        "=" * 64,
    ]
    return "\n".join(lines)


def _write_logs(result: dict) -> tuple[Path, Path]:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    json_path = _LOG_DIR / f"eval_candidate_retrieval_{ts_tag}.json"
    log_path = _LOG_DIR / f"eval_candidate_retrieval_{ts_tag}.log"
    latest_json_path = _LOG_DIR / "eval_candidate_retrieval_latest.json"

    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path.write_text(_format_report(result) + "\n", encoding="utf-8")

    return log_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Eval baseline Candidate Retrieval (Hybrid Search)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Top-K dung de tinh metric (mac dinh 5)")
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES, help="So job posting lay mau (mac dinh 30)")
    parser.add_argument("--seed", type=int, default=42, help="Seed cho random sampling (tai lap ket qua)")
    args = parser.parse_args()

    result = run_eval(k=args.k, n_samples=args.n_samples, seed=args.seed)
    print(_format_report(result))

    log_path, json_path = _write_logs(result)
    print(f"\nDa ghi log:\n  {log_path}\n  {json_path}")


if __name__ == "__main__":
    main()
