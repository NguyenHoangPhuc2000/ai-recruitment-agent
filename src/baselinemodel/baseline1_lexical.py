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
import sys
from pathlib import Path
from typing import List, Optional, Set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from data_loader import RetrievalGroup

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None  # báo lỗi rõ ràng ở __init__ nếu người dùng chọn method="bm25"


def _load_production_stop_words() -> Set[str]:
    """Tái dùng ĐÚNG bộ stop word (NLTK 'stopwords', ~179 từ tiếng Anh,
    có fallback nếu không tải được) mà hệ thống production đang dùng ở
    src/embeddings/search.py::_load_stop_words() cho weighted_hybrid_search.
    Dùng chung bộ stop word giúp baseline lexical ở đây so sánh đúng
    tinh thần với cách hệ thống thật đang lọc từ khóa (không bị lệch
    tiêu chuẩn giữa baseline và production).

    Nạp qua importlib theo đường dẫn file (KHÔNG dùng `import search`
    trực tiếp) vì search.py có side-effect nặng (import db.py → kết nối
    Postgres khi gọi hàm search, import config.py cùng tên module "config"
    với baselinemodel/config.py → xung đột sys.modules giống bug đã gặp
    ở real_data_loader.py). Nếu import lỗi vì bất kỳ lý do gì (không có
    nltk, không tìm thấy file...), trả về set rỗng để baseline vẫn chạy
    được (chỉ là không lọc stop word) thay vì crash.
    """
    try:
        import importlib.util

        embeddings_dir = Path(__file__).resolve().parent.parent / "embeddings"
        search_path = embeddings_dir / "search.py"
        if not search_path.exists():
            return set()

        if str(embeddings_dir) not in sys.path:
            sys.path.insert(0, str(embeddings_dir))

        # QUAN TRONG: search.py chay `from config import settings` va `from db
        # import get_db_connection` ở TOP-LEVEL. Nếu run_compare.py đã
        # `import config` (bản baselinemodel/config.py) TRƯỚC đó, Python đã
        # cache sys.modules['config'] = baselinemodel/config.py — và khi
        # search.py chay `from config import settings`, Python ƯU TIÊN
        # sys.modules['config'] đã cache thay vì tìm lại theo sys.path, nên
        # vẫn lấy nhầm baselinemodel/config.py (không có `settings`) — dù
        # đã insert embeddings_dir vào đầu sys.path. Để tránh hẳn việc này,
        # TẠM THAY sys.modules['config']/['db'] bằng bản đúng từ embeddings/
        # ngay trước khi exec_module(search.py), rồi khôi phục lại sau —
        # đảm bảo không làm ảnh hưởng tới `import config` (baselinemodel) mà
        # phần còn lại của run_compare.py/baseline1_lexical.py đang dùng.
        _saved_config_module = sys.modules.pop("config", None)
        _saved_db_module = sys.modules.pop("db", None)
        try:
            spec = importlib.util.spec_from_file_location("baseline1_prod_search", str(search_path))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return set(module.STOP_WORDS)
        finally:
            # Khôi phục đúng trạng thái sys.modules['config']/['db'] như trước
            # khi hàm này được gọi, tránh làm hỏng import 'config' (baselinemodel)
            # ở phần code gọi sau đó.
            if _saved_config_module is not None:
                sys.modules["config"] = _saved_config_module
            else:
                sys.modules.pop("config", None)
            if _saved_db_module is not None:
                sys.modules["db"] = _saved_db_module
            else:
                sys.modules.pop("db", None)
    except Exception as e:
        print(
            f"[baseline1_lexical] Không tải được STOP_WORDS từ production search.py "
            f"({type(e).__name__}: {e}). Chạy không lọc stop word."
        )
        return set()


def _simple_tokenize(text: str, stop_words: Optional[Set[str]] = None) -> List[str]:
    """Tokenizer đơn giản: lowercase + tách theo từ, loại stop word nếu được
    truyền vào. Việc lọc stop word áp dụng ĐỐI XỨNG cho cả query (CV) lẫn
    candidate (JD) — không chỉ một phía — để không làm lệch điểm BM25/TF-IDF.
    """
    tokens = re.findall(r"[a-zA-Z0-9À-ỹ]+", text.lower())
    if stop_words:
        tokens = [t for t in tokens if t not in stop_words]
    return tokens


class LexicalBaseline:
    """
    Baseline lexical dùng BM25 (mặc định) hoặc TF-IDF cosine similarity.
    Mỗi query (CV) được so khớp RIÊNG với pool candidate JD của chính nó
    (vì mỗi RetrievalGroup có pool JD khác nhau, không dùng chung 1 index toàn cục).

    Args:
        method: "bm25" hoặc "tfidf".
        use_stop_words: Nếu True, lọc stop word tiếng Anh (lấy đúng từ
            src/embeddings/search.py::STOP_WORDS — NLTK 'stopwords', ~179 từ)
            trước khi tính BM25/TF-IDF, áp dụng đối xứng cho cả CV (query) và
            JD (candidate). Mặc định False để KHÔNG làm thay đổi hành vi của
            chế độ synthetic/HF dataset hiện có (dữ liệu synthetic có cả
            tiếng Việt, mà bộ stop word này chỉ có tiếng Anh nên không phù
            hợp bật mặc định cho chế độ đó). run_compare.py --real-data
            bật True cho tham số này vì CV/JD thật đều tiếng Anh.
    """

    def __init__(self, method: str = config.LEXICAL_METHOD, use_stop_words: bool = False):
        method = method.lower()
        if method not in {"bm25", "tfidf"}:
            raise ValueError("method phải là 'bm25' hoặc 'tfidf'")
        if method == "bm25" and BM25Okapi is None:
            raise ImportError("Cần cài `pip install rank_bm25` để dùng method='bm25'")
        self.method = method
        self.stop_words: Set[str] = _load_production_stop_words() if use_stop_words else set()
        if use_stop_words and not self.stop_words:
            print(
                "[baseline1_lexical] Khởi cảnh báo: use_stop_words=True nhưng không "
                "lấy được stop word nào — baseline sẽ chạy như không lọc stop word."
            )

    def _rank_group_bm25(self, group: RetrievalGroup) -> List[int]:
        tokenized_corpus = [_simple_tokenize(t, self.stop_words) for t in group.candidate_texts]
        bm25 = BM25Okapi(tokenized_corpus, k1=config.BM25_K1, b=config.BM25_B)
        query_tokens = _simple_tokenize(group.query_text, self.stop_words)
        scores = bm25.get_scores(query_tokens)
        order = np.argsort(-scores)  # giảm dần
        return [group.relevance[i] for i in order]

    def _rank_group_tfidf(self, group: RetrievalGroup) -> List[int]:
        corpus = group.candidate_texts + [group.query_text]
        vectorizer = TfidfVectorizer(
            stop_words=list(self.stop_words) if self.stop_words else None
        )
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

    def rank_group_with_scores(self, query_text: str, jds: list):
        """Debug helper: xếp hạng list RealJD (từ real_data_loader.py) trực tiếp
        theo query_text, trả về [(RealJD, score), ...] đã sắp giảm dần theo
        score — dùng để in ra job_id/title cụ thể thay vì chỉ relevance 0/1
        như rank_group(). Không dùng trong pipeline evaluation chính, chỉ
        phục vụ debug_real_groups.py.
        """
        candidate_texts = [jd.text for jd in jds]
        tokenized_query = _simple_tokenize(query_text, self.stop_words)
        if self.method == "bm25":
            tokenized_corpus = [_simple_tokenize(t, self.stop_words) for t in candidate_texts]
            bm25 = BM25Okapi(tokenized_corpus, k1=config.BM25_K1, b=config.BM25_B)
            scores = bm25.get_scores(tokenized_query)
        else:
            corpus = candidate_texts + [query_text]
            vectorizer = TfidfVectorizer(
                stop_words=list(self.stop_words) if self.stop_words else None
            )
            matrix = vectorizer.fit_transform(corpus)
            query_vec = matrix[-1]
            candidate_matrix = matrix[:-1]
            scores = (candidate_matrix @ query_vec.T).toarray().ravel()
        order = np.argsort(-scores)
        return [(jds[i], float(scores[i])) for i in order]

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
