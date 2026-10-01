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
        # Cache embedding candidate theo id(list) của candidate_texts — khi
        # nhiều query dùng CHUNG 1 pool JD (như real_data_loader.py: mọi CV
        # dùng chung candidate_texts), ta chỉ cần encode pool đó MỘT LẦN thay
        # vì encode lại cho từng CV (trước đây: N CV x pool size lượt encode
        # JD, rất chậm trên CPU — ví dụ 10 CV x 50 JD = 500 lượt thay vì 50).
        self._candidate_emb_cache: dict = {}

    def _encode_candidates_cached(self, candidate_texts: list) -> np.ndarray:
        """Encode candidate_texts, dùng cache nếu đã encode chính list này
        (so sánh theo id() — an toàn với cách dùng hiện tại vì
        real_data_loader.py truyền CÙNG 1 object candidate_texts cho mọi
        group/CV, không tạo list mới mỗi lần).
        """
        cache_key = id(candidate_texts)
        cached = self._candidate_emb_cache.get(cache_key)
        if cached is not None:
            return cached
        embs = self.model.encode(
            candidate_texts, batch_size=self.batch_size, convert_to_numpy=True,
            show_progress_bar=False,
        )
        # Chỉ giữ 1 entry cache gần nhất để tránh lạm dụng RAM nếu có nhiều
        # pool khác nhau được dùng tuần tự trong cùng 1 tiến trình.
        self._candidate_emb_cache = {cache_key: embs}
        return embs

    @staticmethod
    def _cosine_similarity_matrix(query_vec: np.ndarray, candidate_matrix: np.ndarray) -> np.ndarray:
        # Chuẩn hoá L2 rồi dùng dot product = cosine similarity
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-12)
        cand_norms = candidate_matrix / (
            np.linalg.norm(candidate_matrix, axis=1, keepdims=True) + 1e-12
        )
        return cand_norms @ query_norm

    def rank_group(self, group: RetrievalGroup) -> List[int]:
        """Encode query (và candidate nếu chưa có trong cache), xếp hạng theo cosine similarity."""
        query_emb = self.model.encode(
            [group.query_text], batch_size=self.batch_size, convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        candidate_embs = self._encode_candidates_cached(group.candidate_texts)
        scores = self._cosine_similarity_matrix(query_emb, candidate_embs)
        order = np.argsort(-scores)
        return [group.relevance[i] for i in order]

    def rank_all(self, groups: List[RetrievalGroup]) -> List[List[int]]:
        return [self.rank_group(g) for g in groups]

    def rank_group_with_scores(self, query_text: str, jds: list):
        """Debug helper: xếp hạng list RealJD (từ real_data_loader.py) trực tiếp
        theo query_text, trả về [(RealJD, cosine_score), ...] đã sắp giảm dần
        — dùng để in ra job_id/title cụ thể. Chỉ phục vụ debug_real_groups.py.
        Dùng chung cache với rank_group() — cache theo id(jds) (KHÔNG phải
        id(candidate_texts), vì candidate_texts được tạo mới mỗi lần gọi
        nên id() luôn khác nhau — sẽ làm cache không bao giờ hit). Truyền
        đúng 1 object `jds` cho mọi CV để tận dụng cache.
        """
        cache_key = id(jds)
        candidate_embs = self._candidate_emb_cache.get(cache_key)
        if candidate_embs is None:
            candidate_texts = [jd.text for jd in jds]
            candidate_embs = self.model.encode(
                candidate_texts, batch_size=self.batch_size, convert_to_numpy=True,
                show_progress_bar=False,
            )
            self._candidate_emb_cache = {cache_key: candidate_embs}
        query_emb = self.model.encode(
            [query_text], batch_size=self.batch_size, convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        scores = self._cosine_similarity_matrix(query_emb, candidate_embs)
        order = np.argsort(-scores)
        return [(jds[i], float(scores[i])) for i in order]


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
