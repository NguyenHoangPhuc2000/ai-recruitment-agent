"""
metrics.py
-----------
Cài đặt 5 metric dùng nhất quán cho cả baseline lẫn proposed method,
đúng theo danh sách đã chốt ở slide 9 (Evaluation Strategy) của deck
Capstone Review 1: Precision@K, Recall@K, MRR, nDCG, Hit Rate.

Toàn bộ hàm ở đây là pure function (list/set in -> float out), không
đụng tới DB/LLM, để có thể unit-test độc lập và tái sử dụng ở cả
Eval/eval_candidate_retrieval.py (retrieval) lẫn
src/parsers/Eval/eval_jd_parser.py (extraction, coi list skill trích
xuất được như một "ranking" nhị phân đúng/sai so với gold set).

Quy ước chung:
    ranked_ids: list các id đã được HỆ THỐNG SẮP XẾP theo độ liên quan
                giảm dần (kết quả trả về từ search/parse).
    relevant_ids: set/collection các id ĐƯỢC COI LÀ ĐÚNG (ground truth),
                  không quan tâm thứ tự.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def precision_at_k(ranked_ids: Sequence, relevant_ids: Iterable, k: int) -> float:
    """Tỉ lệ item đúng trong top-K kết quả trả về.

    precision@K = |top-K ∩ relevant| / K

    Dùng K làm mẫu số cố định (không phải len(top-K) thực tế) theo
    đúng định nghĩa chuẩn của Precision@K trong IR — nếu hệ thống trả
    về ít hơn K kết quả, phần thiếu bị tính là "sai", phản ánh đúng
    baseline hiện còn yếu (VD: candidate pool nhỏ).
    """
    if k <= 0:
        return 0.0
    relevant_set = set(relevant_ids)
    top_k = list(ranked_ids)[:k]
    hits = sum(1 for item in top_k if item in relevant_set)
    return hits / k


def recall_at_k(ranked_ids: Sequence, relevant_ids: Iterable, k: int) -> float:
    """Tỉ lệ item đúng (trong toàn bộ gold set) được tìm thấy ở top-K.

    recall@K = |top-K ∩ relevant| / |relevant|

    Trả về 0.0 nếu gold set rỗng (tránh chia cho 0) — quy ước: không
    có gì để "recall" thì không tính là đúng cũng không tính là sai,
    caller nên loại các query có relevant_ids rỗng trước khi average.
    """
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return 0.0
    top_k = list(ranked_ids)[:k]
    hits = sum(1 for item in top_k if item in relevant_set)
    return hits / len(relevant_set)


def hit_rate_at_k(ranked_ids: Sequence, relevant_ids: Iterable, k: int) -> float:
    """Nhị phân: có ÍT NHẤT 1 item đúng trong top-K hay không (1.0/0.0).

    Khác Recall@K ở chỗ không quan tâm tìm được BAO NHIÊU item đúng,
    chỉ quan tâm CÓ hay KHÔNG — phù hợp để báo cáo tỉ lệ query "không
    trả về kết quả liên quan nào" (sản phẩm coi là fail hoàn toàn).
    """
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return 0.0
    top_k = list(ranked_ids)[:k]
    return 1.0 if any(item in relevant_set for item in top_k) else 0.0


def reciprocal_rank(ranked_ids: Sequence, relevant_ids: Iterable) -> float:
    """1 / rank của item đúng ĐẦU TIÊN xuất hiện trong ranked_ids (rank
    tính từ 1). Trả về 0.0 nếu không có item đúng nào — dùng để average
    thành MRR (Mean Reciprocal Rank) trên nhiều query."""
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return 0.0
    for rank, item in enumerate(ranked_ids, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence, relevant_ids: Iterable, k: int) -> float:
    """Normalized Discounted Cumulative Gain @K, relevance nhị phân
    (1 nếu đúng, 0 nếu sai — đủ dùng cho baseline hiện tại vì chưa có
    graded relevance labels).

        DCG@K  = sum_{i=1..K} rel_i / log2(i + 1)
        IDCG@K = DCG@K của thứ hạng LÝ TƯỞNG (toàn bộ item đúng đứng
                 đầu, tối đa min(K, |relevant|) item)
        nDCG@K = DCG@K / IDCG@K   (0.0 nếu IDCG@K = 0)
    """
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return 0.0

    top_k = list(ranked_ids)[:k]
    dcg = sum(
        (1.0 if item in relevant_set else 0.0) / math.log2(i + 1)
        for i, item in enumerate(top_k, start=1)
    )

    ideal_hits = min(k, len(relevant_set))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def evaluate_single_query(ranked_ids: Sequence, relevant_ids: Iterable, k: int) -> dict:
    """Tính đủ 5 metric cho MỘT query, trả về dict — tiện để log chi
    tiết per-query trước khi average thành kết quả tổng."""
    return {
        "precision_at_k": precision_at_k(ranked_ids, relevant_ids, k),
        "recall_at_k": recall_at_k(ranked_ids, relevant_ids, k),
        "mrr": reciprocal_rank(ranked_ids, relevant_ids),
        "ndcg_at_k": ndcg_at_k(ranked_ids, relevant_ids, k),
        "hit_rate_at_k": hit_rate_at_k(ranked_ids, relevant_ids, k),
    }


def average_metrics(per_query_results: Sequence[dict]) -> dict:
    """Trung bình cộng các dict trả về từ evaluate_single_query() trên
    toàn bộ tập query — chính là con số "Quantitative result" đưa vào
    slide 6."""
    if not per_query_results:
        return {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
            "hit_rate_at_k": 0.0,
            "n_queries": 0,
        }
    keys = per_query_results[0].keys()
    n = len(per_query_results)
    averaged = {key: sum(r[key] for r in per_query_results) / n for key in keys}
    averaged["n_queries"] = n
    return averaged
