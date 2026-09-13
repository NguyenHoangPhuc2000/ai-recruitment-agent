"""
search_test.py
----------------
Test SEARCH THẬT (không mock): gọi thẳng model embedding thật
(BAAI/bge-m3 qua embedding.py) và query thật vào PostgreSQL/pgvector
qua search.py + sparse_search.py. Không patch/giả lập bất kỳ hàm nào.

Yêu cầu trước khi chạy:
    - connect_test.py đã pass (DB kết nối được, bảng/cột/trigger đủ).
    - Bảng job_postings ĐÃ CÓ DỮ LIỆU thật (đã chạy `python main.py
      ingest` trước đó) -- một số test bên dưới assert số lượng kết
      quả trả về > 0, nếu bảng rỗng các test này sẽ FAIL (đúng như kỳ
      vọng, không phải lỗi).
    - Model BAAI/bge-m3 tải được (lần đầu chạy sẽ tự động tải về từ
      HuggingFace, cần mạng + có thể mất vài phút).

Cách chạy:
    python search_test.py
    python search_test.py --query "python developer 3 years experience"

Exit code: 0 nếu tất cả test pass, 1 nếu có ít nhất 1 test fail.
Không dùng pytest/unittest -- script thuần Python, chạy tuần tự, in
kết quả trực tiếp ra console.
"""

import argparse
import sys
import time
from pathlib import Path

# search_test.py nằm ở src/embeddings/Test/search_test.py, còn
# search.py/embedding.py/db.py nằm ở src/embeddings/ (thư mục cha).
# Thêm thư mục cha vào sys.path để import phẳng chạy được dù bạn chạy
# file trực tiếp bằng đường dẫn (không qua -m / không cần __init__.py).
_EMBEDDINGS_DIR = Path(__file__).resolve().parent.parent
if str(_EMBEDDINGS_DIR) not in sys.path:
    sys.path.insert(0, str(_EMBEDDINGS_DIR))

from db import count_job_postings
from embedding import encode_query, get_model
from search import (
    hybrid_search_top_k,
    semantic_search_top_k,
    weighted_hybrid_search_top_k,
)
from sparse_search import sparse_search_top_k

DEFAULT_QUERY = "python developer with 3 years of experience"
REQUIRED_KEYS_DENSE = {"job_id", "title", "company", "experience", "description", "distance"}
REQUIRED_KEYS_SPARSE = {"job_id", "title", "company", "experience", "description", "score"}
REQUIRED_KEYS_WEIGHTED = {
    "job_id", "title", "company", "experience", "description",
    "hybrid_score", "in_semantic", "in_keyword",
}
REQUIRED_KEYS_RRF = {
    "job_id", "title", "company", "experience", "description", "rrf_score",
}

PASSED = []
FAILED = []


def _check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    line = f"[{status}] {name}"
    if detail:
        line += f" -- {detail}"
    print(line)
    (PASSED if condition else FAILED).append(name)


def _shape_ok(results, required_keys: set) -> bool:
    if not isinstance(results, list):
        return False
    for row in results:
        if not isinstance(row, dict):
            return False
        if not required_keys.issubset(row.keys()):
            return False
    return True


def test_00_data_precondition():
    """Kiểm tra bảng job_postings có dữ liệu thật -- các test search
    phía sau cần điều kiện này để có ít nhất 1 kết quả trả về."""
    print("\n--- Test 0: Điều kiện tiên quyết -- DB có dữ liệu ---")
    try:
        count = count_job_postings()
        ok = isinstance(count, int) and count > 0
        _check("job_postings có ít nhất 1 bản ghi", ok, f"count={count}")
        return count or 0
    except Exception as e:
        _check("job_postings có ít nhất 1 bản ghi", False, f"Exception: {e}")
        return 0


def test_01_model_loads_real():
    """Tải model embedding THẬT (không mock) lần đầu, đo thời gian."""
    print("\n--- Test 1: Model embedding tải thật (BAAI/bge-m3) ---")
    try:
        start = time.perf_counter()
        model = get_model()
        elapsed = time.perf_counter() - start
        ok = model is not None
        _check("Model load thành công", ok, f"{elapsed:.2f}s")
    except Exception as e:
        _check("Model load thành công", False, f"Exception: {e}")


def test_02_encode_query_real(query: str):
    """Encode một câu query thật, kiểm tra vector trả về đúng chiều
    (khớp settings.embedding_dimension) và đã normalize (norm ~ 1.0)."""
    print("\n--- Test 2: encode_query() thật ---")
    try:
        from config import settings

        vec = encode_query(query)
        ok_type = isinstance(vec, list) and len(vec) > 0
        ok_dim = len(vec) == settings.embedding_dimension
        norm = sum(x * x for x in vec) ** 0.5
        ok_norm = abs(norm - 1.0) < 0.01  # normalize_embeddings=True => norm ~ 1
        _check("Vector trả về là list không rỗng", ok_type)
        _check("Chiều vector khớp config", ok_dim, f"len={len(vec)} vs {settings.embedding_dimension}")
        _check("Vector đã được normalize (||v|| ~ 1.0)", ok_norm, f"norm={norm:.4f}")
    except Exception as e:
        _check("encode_query() chạy không lỗi", False, f"Exception: {e}")


def test_03_semantic_search_real(query: str, has_data: bool):
    """Gọi semantic_search_top_k() thật -- dense search qua pgvector
    cosine distance. Kiểm tra shape, thứ tự distance tăng dần, và (nếu
    DB có data) có ít nhất 1 kết quả."""
    print("\n--- Test 3: semantic_search_top_k() (dense) ---")
    try:
        start = time.perf_counter()
        results = semantic_search_top_k(query, k=5)
        elapsed = time.perf_counter() - start

        ok_shape = _shape_ok(results, REQUIRED_KEYS_DENSE)
        _check("Shape kết quả đúng (dense)", ok_shape, f"{len(results)} kết quả, {elapsed:.2f}s")

        if has_data:
            _check("Có ít nhất 1 kết quả (dense)", len(results) > 0)

        if len(results) > 1:
            distances = [r["distance"] for r in results]
            ok_sorted = distances == sorted(distances)
            _check("Kết quả sắp xếp distance tăng dần", ok_sorted, str(distances))

        if results:
            d = results[0]["distance"]
            ok_range = 0.0 <= d <= 2.0  # cosine distance trong pgvector: [0, 2]
            _check("Distance nằm trong khoảng hợp lệ [0, 2] (cosine)", ok_range, f"distance={d:.4f}")
    except Exception as e:
        _check("semantic_search_top_k() chạy không lỗi", False, f"Exception: {e}")


def test_04_sparse_search_real(query: str, has_data: bool):
    """Gọi sparse_search_top_k() thật -- full-text search qua
    ts_rank/tsvector. Kiểm tra shape và thứ tự score giảm dần."""
    print("\n--- Test 4: sparse_search_top_k() (keyword/BM25-like) ---")
    try:
        start = time.perf_counter()
        results = sparse_search_top_k(query, k=5)
        elapsed = time.perf_counter() - start

        ok_shape = _shape_ok(results, REQUIRED_KEYS_SPARSE)
        _check("Shape kết quả đúng (sparse)", ok_shape, f"{len(results)} kết quả, {elapsed:.2f}s")

        if len(results) > 1:
            scores = [r["score"] for r in results]
            ok_sorted = scores == sorted(scores, reverse=True)
            _check("Kết quả sắp xếp score giảm dần", ok_sorted, str(scores))
        else:
            print("  (Không đủ >=2 kết quả để kiểm tra thứ tự -- có thể do query không khớp từ khóa nào)")
    except Exception as e:
        _check("sparse_search_top_k() chạy không lỗi", False, f"Exception: {e}")


def test_05_weighted_hybrid_search_real(query: str, has_data: bool):
    """Gọi weighted_hybrid_search_top_k() thật -- hybrid weighted score
    (CTE trong 1 câu SQL). Kiểm tra shape, thứ tự hybrid_score giảm
    dần, và cờ in_semantic/in_keyword hợp lệ."""
    print("\n--- Test 5: weighted_hybrid_search_top_k() ---")
    try:
        start = time.perf_counter()
        results = weighted_hybrid_search_top_k(query, k=5)
        elapsed = time.perf_counter() - start

        ok_shape = _shape_ok(results, REQUIRED_KEYS_WEIGHTED)
        _check("Shape kết quả đúng (weighted hybrid)", ok_shape, f"{len(results)} kết quả, {elapsed:.2f}s")

        if has_data:
            _check("Có ít nhất 1 kết quả (weighted hybrid)", len(results) > 0)

        if len(results) > 1:
            scores = [r["hybrid_score"] for r in results]
            ok_sorted = scores == sorted(scores, reverse=True)
            _check("Kết quả sắp xếp hybrid_score giảm dần", ok_sorted, str(scores))

        if results:
            ok_flags = all(
                isinstance(r["in_semantic"], bool) and isinstance(r["in_keyword"], bool)
                and (r["in_semantic"] or r["in_keyword"])
                for r in results
            )
            _check("Mỗi kết quả có ít nhất 1 cờ in_semantic/in_keyword = True", ok_flags)
    except Exception as e:
        _check("weighted_hybrid_search_top_k() chạy không lỗi", False, f"Exception: {e}")


def test_06_rrf_hybrid_search_real(query: str, has_data: bool):
    """Gọi hybrid_search_top_k() thật -- RRF fusion giữa dense và
    sparse. Kiểm tra shape và thứ tự rrf_score giảm dần."""
    print("\n--- Test 6: hybrid_search_top_k() (RRF) ---")
    try:
        start = time.perf_counter()
        results = hybrid_search_top_k(query, k=5)
        elapsed = time.perf_counter() - start

        ok_shape = _shape_ok(results, REQUIRED_KEYS_RRF)
        _check("Shape kết quả đúng (RRF hybrid)", ok_shape, f"{len(results)} kết quả, {elapsed:.2f}s")

        if has_data:
            _check("Có ít nhất 1 kết quả (RRF hybrid)", len(results) > 0)

        if len(results) > 1:
            scores = [r["rrf_score"] for r in results]
            ok_sorted = scores == sorted(scores, reverse=True)
            _check("Kết quả sắp xếp rrf_score giảm dần", ok_sorted, str(scores))
    except Exception as e:
        _check("hybrid_search_top_k() chạy không lỗi", False, f"Exception: {e}")


def test_07_top_k_respected(query: str):
    """Kiểm tra tham số k thật sự giới hạn đúng số lượng kết quả trả
    về cho cả 4 hàm search (nếu DB có đủ dữ liệu)."""
    print("\n--- Test 7: Tham số k được tôn trọng ---")
    k = 2
    try:
        dense = semantic_search_top_k(query, k=k)
        _check("dense: len(results) <= k", len(dense) <= k, f"len={len(dense)}, k={k}")
    except Exception as e:
        _check("dense: len(results) <= k", False, f"Exception: {e}")

    try:
        sparse = sparse_search_top_k(query, k=k)
        _check("sparse: len(results) <= k", len(sparse) <= k, f"len={len(sparse)}, k={k}")
    except Exception as e:
        _check("sparse: len(results) <= k", False, f"Exception: {e}")

    try:
        weighted = weighted_hybrid_search_top_k(query, k=k)
        _check("weighted: len(results) <= k", len(weighted) <= k, f"len={len(weighted)}, k={k}")
    except Exception as e:
        _check("weighted: len(results) <= k", False, f"Exception: {e}")

    try:
        rrf = hybrid_search_top_k(query, k=k)
        _check("rrf: len(results) <= k", len(rrf) <= k, f"len={len(rrf)}, k={k}")
    except Exception as e:
        _check("rrf: len(results) <= k", False, f"Exception: {e}")


def test_08_empty_query_does_not_crash():
    """Query rỗng/lạ không được làm crash pipeline (nên trả về list
    rỗng hoặc list hợp lệ, không raise exception ra ngoài)."""
    print("\n--- Test 8: Query biên (rỗng / ký tự đặc biệt) không crash ---")
    edge_queries = ["", "   ", "!!!@@@###", "a"]
    for q in edge_queries:
        try:
            dense = semantic_search_top_k(q, k=3)
            sparse = sparse_search_top_k(q, k=3)
            weighted = weighted_hybrid_search_top_k(q, k=3)
            rrf = hybrid_search_top_k(q, k=3)
            ok = all(isinstance(x, list) for x in (dense, sparse, weighted, rrf))
            _check(f"Query {q!r} không crash, trả list", ok)
        except Exception as e:
            _check(f"Query {q!r} không crash, trả list", False, f"Exception: {e}")


def main():
    parser = argparse.ArgumentParser(description="Search test thật (không mock)")
    parser.add_argument("--query", type=str, default=DEFAULT_QUERY)
    args = parser.parse_args()
    query = args.query

    print("=" * 60)
    print("SEARCH TEST -- gọi model + DB thật, không mock")
    print(f"Query dùng để test: {query!r}")
    print("=" * 60)

    count = test_00_data_precondition()
    has_data = count > 0

    test_01_model_loads_real()
    test_02_encode_query_real(query)
    test_03_semantic_search_real(query, has_data)
    test_04_sparse_search_real(query, has_data)
    test_05_weighted_hybrid_search_real(query, has_data)
    test_06_rrf_hybrid_search_real(query, has_data)
    test_07_top_k_respected(query)
    test_08_empty_query_does_not_crash()

    print("\n" + "=" * 60)
    print(f"KẾT QUẢ: {len(PASSED)} PASS / {len(FAILED)} FAIL (tổng {len(PASSED) + len(FAILED)})")
    if FAILED:
        print("Các test FAIL:")
        for name in FAILED:
            print(f"  - {name}")
    if not has_data:
        print(
            "\nLƯU Ý: bảng job_postings đang RỖNG -- các test yêu cầu "
            "'có ít nhất 1 kết quả' sẽ fail cho tới khi bạn chạy "
            "`python main.py ingest`."
        )
    print("=" * 60)

    sys.exit(0 if not FAILED else 1)


if __name__ == "__main__":
    main()
