"""
cv_search.py
-------------
Tìm CV ứng viên cho một JD — chiều JD -> CV mà Agent cần (search.py tìm job posting, chiều ngược lại).

Dùng ĐÚNG cấu hình đã chốt trong Eval/results/vector_db_best_config.json và cùng code đã được
đánh giá (Eval/embedding_benchmark.py + Eval/vector_db_tuning.py), để số liệu báo cáo áp dụng
trực tiếp cho app:
    bge-m3 · CV nguyên (không chunk) · hybrid min-max trong pool: semantic 0.9 / BM25 0.1, pool 100
    · không rerank.

Lưu trữ: ma trận embedding CV (2.484 x 1024, ~10 MB) đọc từ cache Eval/.emb_cache, chấm brute-force
trong RAM. Ở quy mô này tìm chính xác chỉ mất vài ms, nên chưa cần Qdrant/HNSW; khi corpus lớn hơn
nhiều thì chuyển sang Qdrant với m=16, ef_construct=128, hnsw_ef=100 (đã tune).
Lần đầu chạy mà chưa có cache sẽ phải encode toàn bộ CV (CPU: vài giờ).

Cách dùng:
    from retrieval.cv_search import search_cvs
    hits = search_cvs("Senior Python developer, 3+ years ...", k=5)
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

_EVAL_DIR = Path(__file__).resolve().parents[1] / "Eval"
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

import embedding_benchmark as eb  # noqa: E402
import vector_db_tuning as vt  # noqa: E402

MODEL = "bge-m3"
SEMANTIC_WEIGHT = 0.9
KEYWORD_WEIGHT = 0.1
CANDIDATE_POOL = 100
# Phải trùng tham số mặc định của Eval để trúng khóa cache embedding (doc_mode "full" vẫn đưa chunk vào khóa).
_CHUNK_WORDS, _CHUNK_STRIDE = 200, 150


class CVSearchIndex:
    def __init__(self, cv_csv: Path = eb.DEFAULT_CV_CSV, device: str = "cpu", batch_size: int = 8,
                 cache_dir: Path = eb.DEFAULT_CACHE_DIR):
        self.cv = eb.load_cvs(Path(cv_csv), None, 42)
        self.ids: List[str] = self.cv["ID"].tolist()
        self.texts: List[str] = self.cv["Resume_str"].tolist()
        self.categories: List[str] = self.cv["Category"].tolist()
        self.encoder = eb.build_encoder(MODEL, device, batch_size)
        self.P, _ = eb.embed_corpus(self.encoder, MODEL, self.cv, "full", _CHUNK_WORDS, _CHUNK_STRIDE,
                                    Path(cache_dir), use_cache=True)
        self.bm25 = vt.BM25Index(self.texts)

    def search(self, jd_text: str, k: int = 5) -> List[Dict]:
        """Top-k CV theo điểm hybrid. Mỗi kết quả: cv_id, category, score, dense_score, text."""
        q = self.encoder.encode_queries([jd_text])
        S_dense = q @ self.P.T
        S = vt.app_weighted_scores(S_dense, self.bm25.score([jd_text]), SEMANTIC_WEIGHT, KEYWORD_WEIGHT,
                                   CANDIDATE_POOL, "minmax")[0]
        return [{"cv_id": self.ids[j], "category": self.categories[j], "score": float(S[j]),
                 "dense_score": float(S_dense[0, j]), "text": self.texts[j]}
                for j in eb.top_k(S, k)]


@lru_cache(maxsize=1)
def get_index(device: Optional[str] = None) -> CVSearchIndex:
    """Index dùng chung cho cả tiến trình (nạp model + embedding một lần)."""
    import os

    return CVSearchIndex(device=device or os.getenv("EMBEDDING_DEVICE", "cpu"))


def search_cvs(jd_text: str, k: int = 5) -> List[Dict]:
    return get_index().search(jd_text, k)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Tìm CV cho 1 JD")
    ap.add_argument("jd", help="Nội dung JD hoặc đường dẫn file .txt")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    jd = Path(a.jd).read_text(encoding="utf-8") if Path(a.jd).is_file() else a.jd
    for i, h in enumerate(search_cvs(jd, a.k), 1):
        print(f"{i}. CV {h['cv_id']:<10} {h['category']:<24} score={h['score']:.4f} cos={h['dense_score']:.4f}")
