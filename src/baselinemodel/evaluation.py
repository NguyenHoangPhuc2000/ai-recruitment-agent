"""
evaluation.py
---------------
Tính các metric Retrieval & Ranking chuẩn (Slide 9 - Tier 1):
  Precision@K, Recall@K, Hit Rate@K, nDCG@K

Input của evaluate_single_query(): 1 list `ranked_relevance` - relevance đã
được baseline sắp xếp theo điểm số giảm dần (xem
baseline1_lexical.LexicalBaseline.rank_group / baseline2_semantic.SemanticBaseline.rank_group).
"""

from __future__ import annotations

import math
from typing import Dict, List

import config


def _is_relevant(rel: int) -> bool:
    return rel >= config.RELEVANCE_THRESHOLD


def _dcg_at_k(ranked_relevance: List[int], k: int) -> float:
    dcg = 0.0
    for i, rel in enumerate(ranked_relevance[:k]):
        gain = (2 ** rel) - 1
        dcg += gain / math.log2(i + 2)  # i bắt đầu từ 0 -> vị trí thực tế = i + 1
    return dcg


def _ndcg_at_k(ranked_relevance: List[int], k: int) -> float:
    dcg = _dcg_at_k(ranked_relevance, k)
    ideal = sorted(ranked_relevance, reverse=True)
    idcg = _dcg_at_k(ideal, k)
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_single_query(ranked_relevance: List[int]) -> Dict[str, float]:
    """Tính Precision@K, Recall@K, HitRate@K, nDCG@K cho 1 query duy nhất."""
    total_relevant = sum(1 for r in ranked_relevance if _is_relevant(r))
    metrics: Dict[str, float] = {}

    for k in config.K_VALUES:
        top_k = ranked_relevance[:k]
        relevant_in_k = sum(1 for r in top_k if _is_relevant(r))

        metrics[f"Precision@{k}"] = relevant_in_k / k if k > 0 else 0.0
        metrics[f"Recall@{k}"] = (relevant_in_k / total_relevant) if total_relevant > 0 else 0.0
        metrics[f"HitRate@{k}"] = 1.0 if relevant_in_k > 0 else 0.0
        metrics[f"nDCG@{k}"] = _ndcg_at_k(ranked_relevance, k)

    return metrics


def aggregate_metrics(per_query_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    """Trung bình cộng các metric qua toàn bộ query trong tập đánh giá."""
    if not per_query_metrics:
        return {}
    keys = per_query_metrics[0].keys()
    n = len(per_query_metrics)
    return {key: sum(m[key] for m in per_query_metrics) / n for key in keys}
