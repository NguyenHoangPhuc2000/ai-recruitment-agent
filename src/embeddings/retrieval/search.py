"""
search.py
----------
Tìm kiếm trên bảng job_postings đã được index sẵn. Cung cấp 3 chế độ:

- `semantic_search_top_k()`: Dense search thuần túy, dùng khoảng cách
  COSINE của pgvector (`<=>`). Đã cập nhật theo notebook mới nhất (dùng
  BGE-M3 + normalize_embeddings=True + cosine distance thay vì L2).
- `weighted_hybrid_search_top_k()`: Hybrid Search kiểu WEIGHTED SCORE
  — kết hợp điểm semantic (min-max trong nhóm ứng viên) và điểm keyword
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

import os

from psycopg2 import sql

from config import settings
from db import get_db_connection
from embedding import encode_query, _debug_step
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.sparse_search import (  # noqa: F401  (re-export: explain_hybrid, debug_nurse_case, baseline1_lexical dùng)
    STOP_WORDS,
    _MAX_OR_QUERY_WORDS,
    _extract_safe_words,
    _select_top_words_for_or_query,
    build_or_tsquery,
    sparse_search_top_k,
)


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
    cur.execute("SET ivfflat.probes = %s;", (settings.ivfflat_probes,))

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


# Như nhánh semantic của câu SQL trong weighted_hybrid_search_top_k(), nhưng điểm keyword chỉ tính cho N ứng viên
# semantic (chuẩn hoá theo max trong N ứng viên đó) -> ts_rank_cd chạy trên 100 dòng thay vì hàng chục nghìn.
_SCOPED_TEMPLATE = """
    WITH semantic_raw AS (
        __SEMANTIC_RAW__
    ),
    semantic_results AS (
        SELECT id, dist,
               (MAX(dist) OVER() - dist)
               / (MAX(dist) OVER() - MIN(dist) OVER() + 0.0001) AS s_score
        FROM semantic_raw
    ),
    keyword_raw AS (
        SELECT s.id, ts_rank_cd(j.fts_tokens, to_tsquery('simple', %s)) AS raw_k_score
        FROM semantic_results s JOIN job_postings j ON j.id = s.id
    ),
    normalized_keywords AS (
        SELECT id, raw_k_score / (MAX(raw_k_score) OVER() + 0.0001) AS k_score
        FROM keyword_raw
    )
    SELECT
        j.job_id, j.title, j.company, j.experience, j.description,
        (s.s_score * %s + nk.k_score * %s) AS hybrid_score,
        true AS in_semantic,
        nk.k_score > 0 AS in_keyword,
        1 - s.dist AS semantic_sim
    FROM semantic_results s
    JOIN normalized_keywords nk ON nk.id = s.id
    JOIN job_postings j ON j.id = s.id
    ORDER BY hybrid_score DESC
    LIMIT %s;
    """
_SEMANTIC_SCOPED_SQL = sql.SQL(_SCOPED_TEMPLATE.replace("__SEMANTIC_RAW__", """SELECT id, (embedding <=> %s::vector) AS dist
        FROM job_postings
        ORDER BY embedding <=> %s::vector ASC
        LIMIT %s"""))


def _filter_sql(filters: dict | None) -> tuple:
    """Bộ lọc của người dùng -> (điều kiện SQL, tham số, có nên tìm CHÍNH XÁC không).
    filters: market "vn" (tin mới crawl ITviec / VietnamWorks) | "intl" (LinkedIn); lang "vi" | "en"; level (cấp độ
    LinkedIn); max_age_days (tin đăng trong N ngày, chỉ job crawl có ngày đăng).
    Tập VN chỉ ~1–2 nghìn / 95 nghìn job: tìm bằng IVFFlat rồi lọc sẽ gần như không còn job nào -> tìm chính xác
    trên tập đã lọc (nhỏ, nhanh). Bộ lọc rộng (intl, level, en) vẫn dùng index, lấy rộng hơn rồi lọc."""
    f = filters or {}
    cond, params = [], []
    if f.get("market") == "vn":
        cond.append("source IS NOT NULL")
    elif f.get("market") == "intl":
        cond.append("source IS NULL")
    if f.get("lang") == "vi":
        cond.append("lang = 'vi'")
    elif f.get("lang") == "en":
        cond.append("(lang = 'en' OR source IS NULL)")
    if f.get("level"):
        cond.append("experience = %s")
        params.append(f["level"])
    if f.get("max_age_days"):
        cond.append("date_posted >= to_char(current_date - %s::int, 'YYYY-MM-DD')")
        params.append(int(f["max_age_days"]))
    exact = f.get("market") == "vn" or f.get("lang") == "vi" or bool(f.get("max_age_days"))
    return " AND ".join(cond), params, exact


def _scoped_sql(where: str, exact: bool) -> sql.SQL:
    """_SEMANTIC_SCOPED_SQL với bộ lọc. exact: tính khoảng cách cho mọi job thoả điều kiện (không qua IVFFlat)."""
    if exact:
        raw = f"""SELECT id, dist FROM (SELECT id, (embedding <=> %s::vector) AS dist FROM job_postings
                 WHERE {where}) x ORDER BY dist LIMIT %s"""
    else:
        raw = f"""SELECT id, (embedding <=> %s::vector) AS dist FROM job_postings WHERE {where}
                 ORDER BY embedding <=> %s::vector ASC LIMIT %s"""
    return sql.SQL(_SCOPED_TEMPLATE.replace("__SEMANTIC_RAW__", raw))


def weighted_hybrid_search_top_k(
    query: str,
    k: int | None = None,
    semantic_weight: float | None = None,
    keyword_weight: float | None = None,
    candidate_pool_size: int = 100,
    keyword_scope: str | None = None,
    raise_errors: bool = False,
    filters: dict | None = None,
) -> list[dict]:
    """Tương đương hàm hybrid_search() ở cell 24 của notebook mới nhất:
    Hybrid Search kiểu WEIGHTED SCORE, thực hiện hoàn toàn trong 1 câu
    SQL bằng CTE (Common Table Expression):

    1. `semantic_results`: lấy top-N theo cosine distance, rồi chuẩn
       hóa MIN-MAX trong nhóm N ứng viên về [0, 1] (gần nhất = 1, xa
       nhất trong nhóm = 0). Trước đây dùng 1/(1+distance): thang này
       bị nén rất hẹp (~0.05 giữa các ứng viên tốt) trong khi điểm
       keyword trải đủ 0..1, khiến keyword có ảnh hưởng thực tế lớn hơn
       nhiều so với trọng số khai báo; benchmark (Eval/vector_db_tuning.py,
       thí nghiệm B2) cho thấy test MRR giảm ~0.07 so với min-max.
    2. `keyword_results`: lấy top-N theo ts_rank_cd với query đã được
       chuyển thành dạng OR (word1 | word2 | ...), loại bỏ stop words
       tiếng Anh (dùng NLTK, xem STOP_WORDS/_load_stop_words() ở đầu
       file).
    3. `normalized_keywords`: chuẩn hóa ts_rank_cd về [0, 1] bằng cách
       chia cho giá trị lớn nhất trong batch kết quả hiện tại (window
       function MAX() OVER()).
    4. Kết hợp 2 điểm đã chuẩn hóa bằng trọng số, JOIN LEFT OUTER để
       không bỏ sót job chỉ xuất hiện ở một trong hai phía.

    Args:
        semantic_weight, keyword_weight: mặc định lấy từ
            settings.semantic_weight / settings.keyword_weight (0.8/0.2),
            có thể override tại chỗ khi gọi hàm để thử nghiệm.
        raise_errors: True = ném lỗi (vd statement_timeout) thay vì trả [] — agent cần phân biệt "DB lỗi" với
            "không có job phù hợp" để chọn cách xử lý (agent/graph/job_nodes.py). Mỗi job có thêm semantic_sim = cosine
            thô với query (hybrid_score đã chuẩn hoá min-max trong lượt nên không cho biết lượt tìm tốt hay kém).
        candidate_pool_size: số ứng viên lấy từ MỖI nhánh (semantic,
            keyword) trước khi hợp nhất — mặc định 100 theo notebook gốc.
        keyword_scope: "semantic" (mặc định, env KEYWORD_SCOPE) = chỉ chấm ts_rank_cd cho N ứng viên semantic
            (job chỉ có ở nhánh keyword được tối đa kw=0,1 điểm nên gần như không vào top: 0/190 trong top-10
            của 20 CV có nhãn); "all" = cách cũ, nhánh keyword quét cả bảng — khớp 5k–90k dòng, mỗi dòng
            tsvector ~5 KB, 17–30 s khi cache Postgres lạnh (Ollama vừa chiếm RAM). Đo: agent/Eval/eval_search_speed.py.
    """
    scope = keyword_scope or os.getenv("KEYWORD_SCOPE", "semantic")
    k = k or settings.default_top_k
    semantic_weight = semantic_weight if semantic_weight is not None else settings.semantic_weight
    keyword_weight = keyword_weight if keyword_weight is not None else settings.keyword_weight

    _debug_step("weighted_hybrid_search_top_k() — chuan bi goi get_db_connection()")
    conn = get_db_connection()
    _debug_step(f"weighted_hybrid_search_top_k() — get_db_connection() xong, conn={'OK' if conn else 'NONE'}")
    if not conn:
        return []

    cur = conn.cursor()
    # DEBUG: gioi han statement_timeout=30s rieng cho session nay, de neu
    # cau SQL hybrid CTE ben duoi bi Postgres planner chon ke hoach te
    # (hoac bi lock cho tien trinh khac), no se TU BAO LOI ro rang sau
    # toi da 30s thay vi treo vo han khong dau vet.
    _debug_step("weighted_hybrid_search_top_k() — dang SET statement_timeout='30s'")
    cur.execute("SET statement_timeout = '30s';")
    cur.execute("SET ivfflat.probes = %s;", (settings.ivfflat_probes,))
    # pgvector ước lượng chi phí index IVFFlat rất cao (535k so với 31k của seq scan) nên planner tự chọn Parallel
    # Seq Scan đọc cả 94k vector (~437k block, 3,4 GB): 18,6 s khi cache ấm, vượt statement_timeout 30 s khi cache
    # lạnh (nguồn các lượt "0 job"). Ép dùng index: 20,5k block, 1,3–2,5 s (EXPLAIN ANALYZE 2026-10-13).
    # Chỉ áp cho phiên của hàm này; các join còn lại vẫn dùng index pkey / GIN như cũ.
    cur.execute("SET enable_seqscan = off;")
    _debug_step("weighted_hybrid_search_top_k() — SET statement_timeout xong")

    try:
        _debug_step("weighted_hybrid_search_top_k() — chuan bi goi encode_query()")
        query_embedding = encode_query(query)
        _debug_step("weighted_hybrid_search_top_k() — encode_query() xong, chuan bi cur.execute()")

        # Query -> to_tsquery dạng OR (bỏ stop word, tối đa _MAX_OR_QUERY_WORDS từ) — xem sparse_search.build_or_tsquery
        or_query = build_or_tsquery(query)

        search_query = sql.SQL(
            """
            WITH semantic_raw AS (
                SELECT id, (embedding <=> %s::vector) AS dist
                FROM job_postings
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s
            ),
            semantic_results AS (
                SELECT id, dist,
                       (MAX(dist) OVER() - dist)
                       / (MAX(dist) OVER() - MIN(dist) OVER() + 0.0001) AS s_score
                FROM semantic_raw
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
                CASE WHEN nk.id IS NOT NULL THEN true ELSE false END as in_keyword,
                1 - s.dist AS semantic_sim
            FROM job_postings j
            LEFT JOIN semantic_results s ON j.id = s.id
            LEFT JOIN normalized_keywords nk ON j.id = nk.id
            WHERE s.id IS NOT NULL OR nk.id IS NOT NULL
            ORDER BY hybrid_score DESC
            LIMIT %s;
            """
        )

        where, fparams, exact = _filter_sql(filters)
        if where:  # bộ lọc của người dùng (luôn dùng nhánh keyword chỉ chấm ứng viên semantic)
            if exact:
                cur.execute("SET enable_seqscan = on;")  # tập đã lọc nhỏ: để planner tự chọn
                search_query = _scoped_sql(where, True)
                params = (query_embedding, *fparams, candidate_pool_size, or_query, semantic_weight, keyword_weight, k)
            else:
                search_query = _scoped_sql(where, False)
                params = (query_embedding, *fparams, query_embedding, max(candidate_pool_size, 400), or_query,
                          semantic_weight, keyword_weight, k)
        elif scope == "semantic":
            search_query, params = _SEMANTIC_SCOPED_SQL, (
                query_embedding, query_embedding, candidate_pool_size, or_query,
                semantic_weight, keyword_weight, k)
        else:
            params = (query_embedding, query_embedding, candidate_pool_size,
                      or_query, or_query, candidate_pool_size, semantic_weight, keyword_weight, k)
        _debug_step("weighted_hybrid_search_top_k() — BAT DAU cur.execute() cau SQL hybrid CTE")
        cur.execute(search_query, params)
        _debug_step("weighted_hybrid_search_top_k() — cur.execute() DA XONG, dang fetchall()")
        results = cur.fetchall()
        _debug_step(f"weighted_hybrid_search_top_k() — fetchall() xong, {len(results)} dong")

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
                    "semantic_sim": float(row[8]) if row[8] is not None else None,
                }
            )
        return formatted_results
    except Exception as e:
        print(f"Lỗi Hybrid Search: {e}")
        if raise_errors:
            raise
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
