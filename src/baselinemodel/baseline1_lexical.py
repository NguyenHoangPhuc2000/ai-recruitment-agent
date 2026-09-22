"""
baseline1_lexical.py
---------------------
Baseline 1 (Slide 6): Lexical Retrieval - BM25 / TF-IDF.

So khớp CV và JD dựa trên tần suất từ khóa, KHÔNG dùng bất kỳ mô hình ngữ nghĩa nào.
Đây là baseline "truyền thống ATS" dùng để chứng minh vocabulary gap trong đề tài.

Cách dùng:
    from baseline1_lexical import LexicalBaseline
    from data_loader import make_synthetic_dataset, build_retrieval_groups

    df = make_synthetic_dataset(200)
    groups = build_retrieval_groups(df)

    baseline = LexicalBaseline(method="bm25")
    ranked_relevance_per_query = baseline.rank_all(groups)
"""

from __future__ import annotations

import re
from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from data_loader import RetrievalGroup

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None  # báo lỗi rõ ràng ở __init__ nếu người dùng chọn method="bm25"


def _simple_tokenize(text: str) -> List[str]:
    """Tokenizer đơn giản: lowercase + tách theo từ (đủ dùng cho baseline)."""
    return re.findall(r"[a-zA-Z0-9À-ỹ]+", text.lower())


class LexicalBaseline:
    """
    Baseline lexical dùng BM25 (mặc định) hoặc TF-IDF cosine similarity.
    Mỗi query (CV) được so khớp RIÊNG với pool candidate JD của chính nó
    (vì mỗi RetrievalGroup có pool JD khác nhau, không dùng chung 1 index toàn cục).
    """

    def __init__(self, method: str = config.LEXICAL_METHOD):
        method = method.lower()
        if method not in {"bm25", "tfidf"}:
            raise ValueError("method phải là 'bm25' hoặc 'tfidf'")
        if method == "bm25" and BM25Okapi is None:
            raise ImportError("Cần cài `pip install rank_bm25` để dùng method='bm25'")
        self.method = method

    def _rank_group_bm25(self, group: RetrievalGroup) -> List[int]:
        tokenized_corpus = [_simple_tokenize(t) for t in group.candidate_texts]
        bm25 = BM25Okapi(tokenized_corpus, k1=config.BM25_K1, b=config.BM25_B)
        query_tokens = _simple_tokenize(group.query_text)
        scores = bm25.get_scores(query_tokens)
        order = np.argsort(-scores)  # giảm dần
        return [group.relevance[i] for i in order]

    def _rank_group_tfidf(self, group: RetrievalGroup) -> List[int]:
        corpus = group.candidate_texts + [group.query_text]
        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform(corpus)
        query_vec = matrix[-1]
        candidate_matrix = matrix[:-1]
        # cosine similarity (TF-IDF vectors đã chuẩn hoá L2 mặc định trong sklearn)
        scores = (candidate_matrix @ query_vec.T).toarray().ravel()
        order = np.argsort(-scores)
        return [group.relevance[i] for i in order]

    def rank_group(self, group: RetrievalGroup) -> List[int]:
        """Trả về danh sách relevance đã sắp xếp theo điểm số giảm dần cho 1 query."""
        if self.method == "bm25":
            return self._rank_group_bm25(group)
        return self._rank_group_tfidf(group)

    def rank_all(self, groups: List[RetrievalGroup]) -> List[List[int]]:
        return [self.rank_group(g) for g in groups]


if __name__ == "__main__":
    from data_loader import make_synthetic_dataset, build_retrieval_groups
    from evaluation import evaluate_single_query, aggregate_metrics

    df = make_synthetic_dataset(100)
    groups = build_retrieval_groups(df, num_negatives=9)

    baseline = LexicalBaseline(method="bm25")
    per_query_metrics = [
        evaluate_single_query(baseline.rank_group(g)) for g in groups
    ]
    print("Baseline 1 (BM25) - Aggregate metrics trên dữ liệu giả lập:")
    for name, value in aggregate_metrics(per_query_metrics).items():
        print(f"  {name}: {value:.4f}")
