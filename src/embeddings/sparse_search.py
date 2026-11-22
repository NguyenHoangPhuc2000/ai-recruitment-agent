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

import math
import os
import re

from psycopg2 import sql

from config import settings
from db import get_db_connection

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


def _select_idf_words(words: list[str], max_words: int = _MAX_OR_QUERY_WORDS,
                      max_df: float = 0.10, min_ndoc: int = 5) -> list[str] | None:
    """Chọn từ theo TF·IDF trên kho job (bảng fts_term_df, db.rebuild_term_df): bỏ từ có trong > max_df số job
    (từ phổ biến làm OR khớp gần hết bảng) và từ < min_ndoc job (tên riêng, lỗi OCR, email).
    None nếu chưa có bảng fts_term_df -> nơi gọi dùng cách chọn theo tần suất cũ."""
    from db import fetch_term_df

    counts: dict[str, int] = {}
    for w in words:
        counts[w.lower()] = counts.get(w.lower(), 0) + 1
    df, n = fetch_term_df(counts)
    if not n:
        return None
    keep = {w: c * math.log(n / df[w]) for w, c in counts.items()
            if w in df and min_ndoc <= df[w] <= max_df * n}
    return sorted(keep, key=keep.get, reverse=True)[:max_words]


def build_or_tsquery(text: str, terms: str | None = None) -> str:
    """Text tự do (JD, CV...) -> chuỗi to_tsquery dạng OR "w1 | w2 | ...": tách từ an toàn, bỏ stop word
    tiếng Anh, giữ tối đa _MAX_OR_QUERY_WORDS từ nổi bật. Dùng chung cho sparse_search_top_k() và nhánh
    keyword của search.weighted_hybrid_search_top_k() để 2 nơi không lệch nhau.
    terms: "idf" (mặc định, env KEYWORD_TERMS) = từ hiếm theo TF·IDF; "tf" = cách cũ, tần suất trong query."""
    raw_words = _extract_safe_words((text or "").replace(",", " "))
    words = [w for w in raw_words if len(w) > 1 and w.lower() not in STOP_WORDS]
    if not words:
        words = raw_words or ["job"]
    if (terms or os.getenv("KEYWORD_TERMS", "idf")) == "idf":
        chosen = _select_idf_words(words)
        if chosen:
            return " | ".join(chosen)
    return " | ".join(_select_top_words_for_or_query(words))



def sparse_search_top_k(query: str, k: int | None = None) -> list[dict]:
    """Tìm kiếm top-K job posting theo độ khớp từ khóa: query -> build_or_tsquery() (OR các từ nổi bật,
    bỏ stop word) -> `to_tsquery('simple', ...)`, xếp hạng bằng `ts_rank` (job khớp nhiều từ hơn xếp trên).

    Trước đây dùng `plainto_tsquery` = AND MỌI từ: query dài (cả một CV/JD) không job nào chứa đủ nên
    luôn trả RỖNG (đã gặp: rỗng với cả 20 CV khi tạo pool gán nhãn CV -> Job).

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
                   ts_rank(fts_tokens, to_tsquery('simple', %s)) AS score
            FROM job_postings
            WHERE fts_tokens @@ to_tsquery('simple', %s)
            ORDER BY score DESC
            LIMIT %s;
            """
        )

        or_query = build_or_tsquery(query)
        cur.execute(search_query, (or_query, or_query, k))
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
