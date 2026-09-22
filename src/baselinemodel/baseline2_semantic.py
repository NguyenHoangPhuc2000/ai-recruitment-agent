"""
baseline2_semantic.py
-----------------------
Baseline 2 (Slide 6): Dense Semantic Retrieval - Sentence-BERT bi-encoder / BGE-M3.

Đây là baseline cùng "trường phái kiến trúc" với conSultantBERT (Lavi et al. 2021):
encode CV và JD vào cùng không gian vector rồi so khớp bằng cosine similarity -
KHÔNG fine-tune, dùng thẳng pretrained checkpoint để làm baseline (chưa qua QLoRA).

LƯU Ý QUAN TRỌNG:
- Cần `pip install sentence-transformers` và có kết nối internet tới huggingface.co
  để tải model lần đầu (môi trường sinh code này không có quyền truy cập
  huggingface.co nên KHÔNG thể tự tải/test model thật ở đây - hãy chạy và
  kiểm thử lại trên máy/Colab của bạn).
- BGE-M3 khá nặng (~2.2GB, cần GPU để encode nhanh). Nếu máy yếu, đổi
  SEMANTIC_MODEL_NAME trong config.py sang bản MiniLM đa ngôn ngữ nhẹ hơn.

Cách dùng:
    from baseline2_semantic import SemanticBaseline
    from data_loader import make_synthetic_dataset, build_retrieval_groups

    df = make_synthetic_dataset(200)
    groups = build_retrieval_groups(df)

    baseline = SemanticBaseline()          # tải model 1 lần
    ranked_relevance = baseline.rank_group(groups[0])
"""

from __future__ import annotations

from typing import List

import numpy as np

import config
from data_loader import RetrievalGroup


class SemanticBaseline:
    def __init__(
        self,
        model_name: str = config.SEMANTIC_MODEL_NAME,
        device: str = config.SEMANTIC_DEVICE,
        batch_size: int = config.SEMANTIC_BATCH_SIZE,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "Cần cài `pip install sentence-transformers` để dùng SemanticBaseline."
            ) from e

        self.model = SentenceTransformer(model_name, device=device)
        if config.SEMANTIC_MAX_SEQ_LENGTH:
            self.model.max_seq_length = config.SEMANTIC_MAX_SEQ_LENGTH
        self.batch_size = batch_size

    @staticmethod
    def _cosine_similarity_matrix(query_vec: np.ndarray, candidate_matrix: np.ndarray) -> np.ndarray:
        # Chuẩn hoá L2 rồi dùng dot product = cosine similarity
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-12)
        cand_norms = candidate_matrix / (
            np.linalg.norm(candidate_matrix, axis=1, keepdims=True) + 1e-12
        )
        return cand_norms @ query_norm

    def rank_group(self, group: RetrievalGroup) -> List[int]:
        """Encode query + tất cả candidate của 1 group, xếp hạng theo cosine similarity."""
        query_emb = self.model.encode(
            [group.query_text], batch_size=self.batch_size, convert_to_numpy=True
        )[0]
        candidate_embs = self.model.encode(
            group.candidate_texts, batch_size=self.batch_size, convert_to_numpy=True
        )
        scores = self._cosine_similarity_matrix(query_emb, candidate_embs)
        order = np.argsort(-scores)
        return [group.relevance[i] for i in order]

    def rank_all(self, groups: List[RetrievalGroup]) -> List[List[int]]:
        return [self.rank_group(g) for g in groups]


if __name__ == "__main__":
    # Chạy thử trên máy có internet + GPU (không chạy được trong sandbox sinh code này)
    from data_loader import make_synthetic_dataset, build_retrieval_groups
    from evaluation import evaluate_single_query, aggregate_metrics

    df = make_synthetic_dataset(50)
    groups = build_retrieval_groups(df, num_negatives=9)

    baseline = SemanticBaseline()
    per_query_metrics = [evaluate_single_query(baseline.rank_group(g)) for g in groups]
    print("Baseline 2 (BGE-M3) - Aggregate metrics trên dữ liệu giả lập:")
    for name, value in aggregate_metrics(per_query_metrics).items():
        print(f"  {name}: {value:.4f}")
