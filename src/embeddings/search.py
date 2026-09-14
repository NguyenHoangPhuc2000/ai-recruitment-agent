"""
search.py
----------
Tìm kiếm trên bảng job_postings đã được index sẵn. Cung cấp 3 chế độ:

- `semantic_search_top_k()`: Dense search thuần túy, dùng khoảng cách
  COSINE của pgvector (`<=>`). Đã cập nhật theo notebook mới nhất (dùng
  BGE-M3 + normalize_embeddings=True + cosine distance thay vì L2).
- `weighted_hybrid_search_top_k()`: Hybrid Search kiểu WEIGHTED SCORE
  — kết hợp điểm semantic (chuẩn hóa 1/(1+distance)) và điểm keyword
  (ts_rank_cd chuẩn hóa theo max trong batch) bằng trọng số
  semantic_weight/keyword_weight. Đây là cách hybrid search bạn tự
  implement trong notebook mới nhất (cell 24), giữ đúng logic gốc.
- `hybrid_search_top_k()`: Hybrid Search kiểu RECIPROCAL RANK FUSION
  (RRF) — cách làm ở phiên bản trước, KHÔNG cần chuẩn hóa điểm số thủ
  công. Giữ lại làm lựa chọn thay thế/so sánh, không phải cách chính
  bạn đang dùng trong notebook mới nhất.

QUAN TRỌNG: toán tử khoảng cách đã đổi từ `<->` (L2) sang `<=>` (cosine)
để khớp với việc đổi sang model BGE-M3 + normalize_embeddings=True.
Nếu dữ liệu embedding cũ trong DB được tạo bằng model/khoảng cách khác
(Qwen2-0.5B, không normalize), cần NẠP LẠI toàn bộ embedding trước khi
dùng các hàm search bên dưới — trộn lẫn 2 loại embedding trong cùng 1
cột sẽ cho kết quả sai.
"""

from psycopg2 import sql

from config import settings
from db import get_db_connection
from embedding import encode_query
from fusion import reciprocal_rank_fusion
from sparse_search import sparse_search_top_k


def semantic_search_top_k(query: str, k: int | None = None) -> list[dict]:
    """Tương đương hàm semantic_search_top_k() ở cell 6 của notebook
    mới nhất: encode câu truy vấn (có instruction prefix, normalize),
    tìm k job posting gần nhất theo khoảng cách COSINE (`<=>`), trả về
    danh sách dict dễ dùng ở tầng ứng dụng (API, CLI...)."""
    k = k or settings.default_top_k

    conn = get_db_connection()
    if not conn:
        return []

    cur = conn.cursor()

    try:
        query_embedding = encode_query(query)

        search_query = sql.SQL(
            """
            SELECT job_id, title, company, experience, description,
                   (embedding <=> %s::vector) AS distance
            FROM job_postings
            ORDER BY distance ASC
            LIMIT %s;
            """
        )

        cur.execute(search_query, (query_embedding, k))
        results = cur.fetchall()

        formatted_results = []
        for row in results:
            formatted_results.append(
                {
                    "job_id": row[0],
                    "title": row[1],
                    "company": row[2],
                    "experience": row[3],
                    "description": row[4],
                    "distance": float(row[5]),
                }
            )
        return formatted_results
    except Exception as e:
        print(f"Lỗi trong quá trình tìm kiếm ngữ nghĩa: {e}")
        return []
    finally:
        cur.close()
        conn.close()


def weighted_hybrid_search_top_k(
    query: str,
    k: int | None = None,
    semantic_weight: float | None = None,
    keyword_weight: float | None = None,
    candidate_pool_size: int = 100,
) -> list[dict]:
    """Tương đương hàm hybrid_search() ở cell 24 của notebook mới nhất:
    Hybrid Search kiểu WEIGHTED SCORE, thực hiện hoàn toàn trong 1 câu
    SQL bằng CTE (Common Table Expression):

    1. `semantic_results`: lấy top-N theo cosine distance, quy đổi
       distance -> similarity score bằng công thức 1/(1+distance).
    2. `keyword_results`: lấy top-N theo ts_rank_cd với query đã được
       chuyển thành dạng OR (word1 | word2 | ...), loại bỏ stop words
       tiếng Anh thông dụng trong ngữ cảnh tuyển dụng.
    3. `normalized_keywords`: chuẩn hóa ts_rank_cd về [0, 1] bằng cách
       chia cho giá trị lớn nhất trong batch kết quả hiện tại (window
       function MAX() OVER()).
    4. Kết hợp 2 điểm đã chuẩn hóa bằng trọng số, JOIN LEFT OUTER để
       không bỏ sót job chỉ xuất hiện ở một trong hai phía.

    Args:
        semantic_weight, keyword_weight: mặc định lấy từ
            settings.semantic_weight / settings.keyword_weight (0.8/0.2),
            có thể override tại chỗ khi gọi hàm để thử nghiệm.
        candidate_pool_size: số ứng viên lấy từ MỖI nhánh (semantic,
            keyword) trước khi hợp nhất — mặc định 100 theo notebook gốc.
    """
    k = k or settings.default_top_k
    semantic_weight = semantic_weight if semantic_weight is not None else settings.semantic_weight
    keyword_weight = keyword_weight if keyword_weight is not None else settings.keyword_weight

    conn = get_db_connection()
    if not conn:
        return []

    cur = conn.cursor()

    try:
        query_embedding = encode_query(query)

        # Xử lý query thành dạng OR linh hoạt và loại bỏ từ dừng phổ
        # biến trong ngữ cảnh tuyển dụng (giữ đúng danh sách stop words
        # từ notebook gốc).
        stop_words = {"with", "and", "for", "the", "experience", "developer", "in", "at"}
        words = [w for w in query.replace(",", " ").split() if len(w) > 1 and w.lower() not in stop_words]
        if not words:
            words = query.split()
        or_query = " | ".join(words)

        search_query = sql.SQL(
            """
            WITH semantic_results AS (
                SELECT id, (1 / (1 + (embedding <=> %s::vector))) as s_score
                FROM job_postings
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s
            ),
            keyword_results AS (
                SELECT id, ts_rank_cd(fts_tokens, to_tsquery('simple', %s)) as raw_k_score
                FROM job_postings
                WHERE fts_tokens @@ to_tsquery('simple', %s)
                ORDER BY raw_k_score DESC
                LIMIT %s
            ),
            normalized_keywords AS (
                SELECT id, raw_k_score / (MAX(raw_k_score) OVER() + 0.0001) as k_score
                FROM keyword_results
            )
            SELECT
                j.job_id, j.title, j.company, j.experience, j.description,
                (COALESCE(s.s_score, 0) * %s + COALESCE(nk.k_score, 0) * %s) as hybrid_score,
                CASE WHEN s.id IS NOT NULL THEN true ELSE false END as in_semantic,
                CASE WHEN nk.id IS NOT NULL THEN true ELSE false END as in_keyword
            FROM job_postings j
            LEFT JOIN semantic_results s ON j.id = s.id
            LEFT JOIN normalized_keywords nk ON j.id = nk.id
            WHERE s.id IS NOT NULL OR nk.id IS NOT NULL
            ORDER BY hybrid_score DESC
            LIMIT %s;
            """
        )

        cur.execute(
            search_query,
            (
                query_embedding, query_embedding, candidate_pool_size,
                or_query, or_query, candidate_pool_size,
                semantic_weight, keyword_weight,
                k,
            ),
        )
        results = cur.fetchall()

        formatted_results = []
        for row in results:
            formatted_results.append(
                {
                    "job_id": row[0],
                    "title": row[1],
                    "company": row[2],
                    "experience": row[3],
                    "description": row[4],
                    "hybrid_score": float(row[5]),
                    "in_semantic": row[6],
                    "in_keyword": row[7],
                }
            )
        return formatted_results
    except Exception as e:
        print(f"Lỗi Hybrid Search: {e}")
        return []
    finally:
        cur.close()
        conn.close()


def hybrid_search_top_k(
    query: str,
    k: int | None = None,
    candidate_pool_size: int = 20,
    rrf_k: int = 60,
) -> list[dict]:
    """Hybrid Search kiểu RECIPROCAL RANK FUSION (cách làm ở phiên bản
    trước — KHÔNG phải cách bạn đang dùng trong notebook mới nhất, giữ
    lại làm lựa chọn thay thế/so sánh). Chạy song song Dense search
    (semantic_search_top_k) và Sparse search (sparse_search_top_k), rồi
    hợp nhất bằng Reciprocal Rank Fusion, trả về top-k kết quả cuối
    cùng.

    Ưu điểm so với weighted_hybrid_search_top_k(): không cần chọn
    trọng số semantic_weight/keyword_weight thủ công, không cần chuẩn
    hóa điểm số qua công thức 1/(1+distance) hay MAX() OVER() — RRF chỉ
    dựa vào THỨ HẠNG (rank), không dựa vào giá trị điểm số tuyệt đối,
    nên ổn định hơn khi 2 nguồn có phân phối điểm số rất khác nhau.

    Args:
        query: câu truy vấn (VD: nội dung/kỹ năng trích từ CV).
        k: số kết quả cuối cùng muốn lấy (mặc định theo settings.default_top_k).
        candidate_pool_size: số kết quả lấy từ MỖI nguồn (dense, sparse)
            trước khi fusion — nên lớn hơn k để RRF có đủ ứng viên tốt
            từ cả hai phía; mặc định 20.
        rrf_k: hằng số làm mượt của công thức RRF (mặc định 60, xem
            fusion.py để biết chi tiết công thức).

    Returns:
        list[dict]: top-k job posting, mỗi dict có thêm khóa "rrf_score"
        thể hiện điểm hợp nhất — score càng CAO càng liên quan (ngược
        hướng so với "distance" của semantic_search_top_k()).
    """
    k = k or settings.default_top_k

    dense_results = semantic_search_top_k(query, k=candidate_pool_size)
    sparse_results = sparse_search_top_k(query, k=candidate_pool_size)

    fused = reciprocal_rank_fusion(
        [dense_results, sparse_results],
        id_key="job_id",
        k=rrf_k,
    )

    return fused[:k]
