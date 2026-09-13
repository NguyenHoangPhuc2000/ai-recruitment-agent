"""
sparse_search.py
------------------
Tìm kiếm theo từ khóa (lexical / sparse retrieval) dùng full-text
search có sẵn của PostgreSQL (tsvector + ts_rank), đóng vai trò tương
đương BM25 trong kiến trúc Hybrid Search đã mô tả ở đề cương và ở
Chương 3 (Literature Review) của báo cáo — không cần thêm service mới
(Elasticsearch...), tận dụng đúng hạ tầng Postgres đang có.

Cột `fts_tokens` (loại TSVECTOR) được tạo và tự động cập nhật bởi
trigger `trg_job_postings_fts_tokens` (xem db.py:create_job_postings_table).

QUAN TRỌNG: dùng dictionary 'simple' (không phải 'english') cho cả
phía index (db.py) lẫn phía query (hàm dưới đây), để nhất quán với
cách notebook gốc xử lý — 'simple' không áp dụng stemming, phù hợp hơn
khi JD chứa nhiều mã công nghệ/tên riêng mà 'english' dictionary có
thể biến dạng không mong muốn.
"""

from psycopg2 import sql

from config import settings
from db import get_db_connection


def sparse_search_top_k(query: str, k: int | None = None) -> list[dict]:
    """Tìm kiếm top-K job posting theo độ khớp từ khóa, dùng
    `plainto_tsquery('simple', ...)` (tự động tách từ, bỏ dấu câu —
    không yêu cầu người dùng gõ đúng cú pháp tsquery) và xếp hạng bằng
    `ts_rank`.

    Trả về list[dict] có cùng "hình dạng" (shape) với
    search.semantic_search_top_k() để fusion.py có thể xử lý đồng nhất
    cả hai nguồn kết quả — điểm khác biệt duy nhất là key "score" thay
    vì "distance" (ts_rank càng CAO càng liên quan, ngược hướng với
    distance của pgvector càng THẤP càng liên quan).
    """
    k = k or settings.default_top_k

    conn = get_db_connection()
    if not conn:
        return []

    cur = conn.cursor()

    try:
        search_query = sql.SQL(
            """
            SELECT job_id, title, company, experience, description,
                   ts_rank(fts_tokens, plainto_tsquery('simple', %s)) AS score
            FROM job_postings
            WHERE fts_tokens @@ plainto_tsquery('simple', %s)
            ORDER BY score DESC
            LIMIT %s;
            """
        )

        cur.execute(search_query, (query, query, k))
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
                    "score": row[5],
                }
            )
        return formatted_results
    except Exception as e:
        print(f"Lỗi trong quá trình tìm kiếm từ khóa (sparse search): {e}")
        return []
    finally:
        cur.close()
        conn.close()
