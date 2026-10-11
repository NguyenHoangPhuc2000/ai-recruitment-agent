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

import re

from psycopg2 import sql

from config import settings
from db import get_db_connection
from embedding import encode_query, _debug_step
from fusion import reciprocal_rank_fusion
from sparse_search import sparse_search_top_k

# Ky tu co y nghia dac biet trong cu phap to_tsquery cua Postgres
# (!, &, |, (, ), :, ', *, ...). Neu de nguyen trong text goc (VD JD
# chua "(singing!)"), to_tsquery se nem "syntax error in tsquery".
# Regex nay chi giu lai chu cai (ke ca co dau/Unicode) va so, coi moi
# ky tu khac la dau phan tach tu.
_TSQUERY_WORD_RE = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)


def _load_stop_words() -> set[str]:
    """Tai danh sach stop words tieng Anh day du tu NLTK (corpus
    'stopwords', ~179 tu: as, is, to, our, we, of, or, all, on, will,
    be, that, this, you, your, ...).

    Truoc day danh sach nay chi co 8 tu cung ("with", "and", "for",
    "the", "experience", "developer", "in", "at") - qua thieu, khien
    hang loat stop word thuc su (as, is, to, our, of, or, all, on...)
    lot qua bo loc va chiem het _MAX_OR_QUERY_WORDS vi trong
    _select_top_words_for_or_query() uu tien tu co TAN SUAT cao, ma
    stop word luon xuat hien day dac trong JD. Ket qua: or_query toan
    tu vo nghia, khien to_tsquery OR khop GAN HET 94k dong (da xac
    nhan qua EXPLAIN ANALYZE - Parallel Seq Scan choan ~13.7s/14s tong
    thoi gian) thay vi loc chon loc theo tu khoa that su noi bat.

    Tu dong tai corpus 'stopwords' qua nltk.download() NEU may chua
    co san (chi xay ra 1 lan, cache lai o ~/nltk_data) - tranh bat
    nguoi dung phai chay lenh download thu cong truoc. Neu ca viec tai
    lan tai cung that bai (VD may khong co mang luc runtime), fallback
    ve mot danh sach stop word tieng Anh toi thieu duoc hardcode san,
    de KHONG lam sap pipeline hybrid search chi vi thieu 1 dependency
    phu (danh sach fallback van tot hon 8 tu cu, nhung khong day du
    bang NLTK that).
    """
    try:
        import nltk
        from nltk.corpus import stopwords

        try:
            return set(stopwords.words("english"))
        except LookupError:
            # Corpus chua duoc tai ve may nay - tai mot lan (im lang,
            # khong in log rac ra stdout cua ung dung).
            nltk.download("stopwords", quiet=True)
            return set(stopwords.words("english"))
    except Exception as e:
        print(
            f"CANH BAO: khong tai duoc NLTK stopwords ({e}). "
            f"Dang dung danh sach stop word du phong (it day du hon).",
            flush=True,
        )
        # Danh sach du phong toi thieu - chi dung khi NLTK khong co san
        # HOAC khong tai duoc corpus (VD moi truong khong co mang).
        return {
            "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
            "you", "your", "yours", "yourself", "yourselves", "he", "him",
            "his", "himself", "she", "her", "hers", "herself", "it", "its",
            "itself", "they", "them", "their", "theirs", "themselves",
            "what", "which", "who", "whom", "this", "that", "these", "those",
            "am", "is", "are", "was", "were", "be", "been", "being", "have",
            "has", "had", "having", "do", "does", "did", "doing", "a", "an",
            "the", "and", "but", "if", "or", "because", "as", "until",
            "while", "of", "at", "by", "for", "with", "about", "against",
            "between", "into", "through", "during", "before", "after",
            "above", "below", "to", "from", "up", "down", "in", "out", "on",
            "off", "over", "under", "again", "further", "then", "once",
            "here", "there", "when", "where", "why", "how", "all", "any",
            "both", "each", "few", "more", "most", "other", "some", "such",
            "no", "nor", "not", "only", "own", "same", "so", "than", "too",
            "very", "s", "t", "can", "will", "just", "don", "should", "now",
        }


# Danh sach stop words dung chung cho toan bo module - tai MOT LAN duy
# nhat luc import (khong tai lai moi lan goi ham) de khong anh huong
# toi hieu nang. Dung chung cho weighted_hybrid_search_top_k() o day
# VA explain_hybrid.py (import truc tiep tu day, tranh dinh nghia 2 lan
# co nguy co lech nhau ve sau).
STOP_WORDS: set[str] = _load_stop_words()


def _extract_safe_words(text: str) -> list[str]:
    """Tach text thanh danh sach tu AN TOAN cho to_tsquery - loai bo
    hoan toan ky tu dac biet (!, &, |, (, ), :, ', *, ...) thay vi chi
    tach theo khoang trang nhu truoc, tranh loi cu phap khi text nguon
    (JD/job description) chua cac ky tu nay."""
    return _TSQUERY_WORD_RE.findall(text)


# Gioi han so tu DUY NHAT dua vao to_tsquery kieu OR ("|") cho nhanh
# keyword_results. Ly do: JD dai (~3000-4000 ky tu, nhu
# _MAX_JD_CHARS_FOR_EMBEDDING trong agent/nodes.py) co the sinh ra hang
# tram tu khac nhau. Voi to_tsquery OR, CHI CAN 1 trong so do khop la
# dong duoc tinh - hang tram tu OR gan nhu chac chan khop GAN HET bang
# (94k dong), bien Bitmap Heap Scan thanh doc gan toan bo heap thay vi
# loc chon loc (da xac nhan qua EXPLAIN ANALYZE: query 3 tu OR chi mat
# ~4.5s, query JD that ~3600 ky tu bi Postgres statement_timeout huy sau
# 60s). Gioi han con toi da _MAX_OR_QUERY_WORDS tu giup nhanh keyword
# giu dung y nghia "tim theo tu khoa noi bat" thay vi gan nhu full-scan.
_MAX_OR_QUERY_WORDS = 20


def _select_top_words_for_or_query(
    words: list[str], max_words: int = _MAX_OR_QUERY_WORDS
) -> list[str]:
    """Chon toi da max_words tu DUY NHAT tu danh sach words, uu tien:
    1) tu xuat hien NHIEU LAN trong JD (thuong la thuat ngu/ky nang lap
       lai nhieu lan, tin hieu manh hon tu chi xuat hien 1 lan ngau nhien
       trong cau van thong thuong), roi
    2) trong so tu cung tan suat, uu tien tu DAI hon (tu ky thuat/ten
       rieng - VD 'Kubernetes', 'PostgreSQL' - thuong dai hon tu noi dung
       chung chung nhu 'work', 'team').

    Neu so tu duy nhat da <= max_words thi tra ve nguyen (khong cat gi).
    Giu nguyen thu tu xuat hien lan dau cho cac tu duoc chon, de or_query
    de doc/debug hon (khong bat buoc ve mat ket qua truy van).
    """
    if not words:
        return words

    seen_order: list[str] = []
    counts: dict[str, int] = {}
    for w in words:
        key = w.lower()
        if key not in counts:
            counts[key] = 0
            seen_order.append(key)
        counts[key] += 1

    if len(seen_order) <= max_words:
        return seen_order

    ranked = sorted(
        seen_order,
        key=lambda key: (counts[key], len(key)),
        reverse=True,
    )
    top_keys = set(ranked[:max_words])

    return [w for w in seen_order if w in top_keys]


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
        candidate_pool_size: số ứng viên lấy từ MỖI nhánh (semantic,
            keyword) trước khi hợp nhất — mặc định 100 theo notebook gốc.
    """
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
    _debug_step("weighted_hybrid_search_top_k() — SET statement_timeout xong")

    try:
        _debug_step("weighted_hybrid_search_top_k() — chuan bi goi encode_query()")
        query_embedding = encode_query(query)
        _debug_step("weighted_hybrid_search_top_k() — encode_query() xong, chuan bi cur.execute()")

        # Xử lý query thành dạng OR linh hoạt và loại bỏ stop word
        # tiếng Anh — dùng STOP_WORDS (NLTK corpus 'stopwords', ~179
        # từ) thay vì danh sách 8 từ cũ, để các từ như "as", "is",
        # "to", "our", "of", "or", "all", "on"... không còn lọt vào
        # or_query và chiếm chỗ của từ khóa thực sự có ý nghĩa.
        raw_words = _extract_safe_words(query.replace(",", " "))
        words = [w for w in raw_words if len(w) > 1 and w.lower() not in STOP_WORDS]
        if not words:
            words = raw_words or ["job"]
        # Gioi han con toi da _MAX_OR_QUERY_WORDS tu TRUOC KHI noi OR, tranh
        # JD dai sinh hang tram tu OR lam Bitmap Heap Scan doc gan het bang
        # (xem docstring _select_top_words_for_or_query() va _MAX_OR_QUERY_WORDS).
        words = _select_top_words_for_or_query(words)
        or_query = " | ".join(words)

        search_query = sql.SQL(
            """
            WITH semantic_raw AS (
                SELECT id, (embedding <=> %s::vector) AS dist
                FROM job_postings
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s
            ),
            semantic_results AS (
                SELECT id,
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
                CASE WHEN nk.id IS NOT NULL THEN true ELSE false END as in_keyword
            FROM job_postings j
            LEFT JOIN semantic_results s ON j.id = s.id
            LEFT JOIN normalized_keywords nk ON j.id = nk.id
            WHERE s.id IS NOT NULL OR nk.id IS NOT NULL
            ORDER BY hybrid_score DESC
            LIMIT %s;
            """
        )

        _debug_step("weighted_hybrid_search_top_k() — BAT DAU cur.execute() cau SQL hybrid CTE")
        cur.execute(
            search_query,
            (
                query_embedding, query_embedding, candidate_pool_size,
                or_query, or_query, candidate_pool_size,
                semantic_weight, keyword_weight,
                k,
            ),
        )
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
