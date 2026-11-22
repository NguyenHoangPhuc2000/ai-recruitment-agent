"""
explain_hybrid.py
-------------------
Chay EXPLAIN ANALYZE cho DUNG cau SQL cua weighted_hybrid_search_top_k()
(khong phai semantic_search_top_k don gian) de xem sau khi da rebuild
index, cau CTE phuc tap nay co con cham khong, va cham o CTE nao
(semantic_results, keyword_results, hay o buoc JOIN cuoi).
"""

import time
from db import get_db_connection
from embedding import encode_query
from config import settings
from search import _extract_safe_words, _select_top_words_for_or_query, STOP_WORDS

# --- Lay JD THAT tu chinh DB (cot description cua job_postings), dung
# CACH GIONG HET _sample_jobs() trong agent/workflow.py va cat bot theo
# DUNG _MAX_JD_CHARS_FOR_EMBEDDING=4000 nhu agent/nodes.py._truncate_for_embedding()
# - de tai hien chinh xac do dai query nhu khi chay that qua agent.workflow,
# thay vi query ngan 42 ky tu khong dai dien cho van de dang gap.
_MAX_JD_CHARS_FOR_EMBEDDING = 4000

_bootstrap_conn = get_db_connection()
if not _bootstrap_conn:
    raise RuntimeError("Khong ket noi duoc DB de lay JD mau.")
_bootstrap_cur = _bootstrap_conn.cursor()
_bootstrap_cur.execute(
    """
    SELECT job_id, title, description
    FROM job_postings
    WHERE description IS NOT NULL AND length(description) > 3000
    ORDER BY random()
    LIMIT 1;
    """
)
_row = _bootstrap_cur.fetchone()
_bootstrap_cur.close()
_bootstrap_conn.close()
if not _row:
    raise RuntimeError("Khong tim thay job posting nao co description > 3000 ky tu.")

_sample_job_id, _sample_title, _raw_description = _row
query_text = _raw_description.strip()
if len(query_text) > _MAX_JD_CHARS_FOR_EMBEDDING:
    _truncated = query_text[:_MAX_JD_CHARS_FOR_EMBEDDING]
    _last_space = _truncated.rfind(" ")
    if _last_space > 0:
        _truncated = _truncated[:_last_space]
    query_text = _truncated.strip()

print(f"JD mau: job_id={_sample_job_id} | title={_sample_title!r}", flush=True)
print(f"Do dai query sau khi cat: {len(query_text)} ky tu", flush=True)
print("Dang encode query...", flush=True)
t0 = time.perf_counter()
query_embedding = encode_query(query_text)
print(f"Encode xong ({time.perf_counter()-t0:.2f}s)", flush=True)

# Dung DUNG STOP_WORDS (NLTK corpus 'stopwords', ~179 tu) tu search.py
# thay vi tu dinh nghia lai mot set 8 tu rieng o day - truoc day 2 noi
# co 2 danh sach khac nhau, de gay lech ket qua giua explain_hybrid.py
# (chi de debug) va weighted_hybrid_search_top_k() (code that su chay
# trong agent.workflow). Gio ca 2 dung chung 1 nguon duy nhat.
raw_words = _extract_safe_words(query_text.replace(",", " "))
words = [w for w in raw_words if len(w) > 1 and w.lower() not in STOP_WORDS]
if not words:
    words = raw_words or ["job"]
# Dung DUNG ham gioi han trong search.py (khong tu ghep logic rieng o day
# nua) - de test nay phan anh dung code thuc te agent.workflow se chay.
words = _select_top_words_for_or_query(words)
or_query = " | ".join(words) if words else "job"
print(f"So tu DUY NHAT dua vao or_query: {len(words)}", flush=True)
print(f"or_query: {or_query}", flush=True)

conn = get_db_connection()
conn.autocommit = True
cur = conn.cursor()

# Dat statement_timeout rieng cho phien nay de KHONG treo vo han khi
# EXPLAIN ANALYZE (van thuc thi that ca cau query, chi la co in them
# thong tin) - 60 giay la du de biet co van de hay khong.
cur.execute("SET statement_timeout = '60s';")

candidate_pool_size = 100
k = 5
semantic_weight = settings.semantic_weight
keyword_weight = settings.keyword_weight

explain_query = f"""
EXPLAIN ANALYZE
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

print("Dang chay EXPLAIN ANALYZE cho weighted_hybrid_search_top_k (timeout 60s)...", flush=True)
t0 = time.perf_counter()
try:
    cur.execute(
        explain_query,
        (
            query_embedding, query_embedding, candidate_pool_size,
            or_query, or_query, candidate_pool_size,
            semantic_weight, keyword_weight,
            k,
        ),
    )
    for row in cur.fetchall():
        print(row[0])
    print(f"\nThoi gian roundtrip (python-side): {time.perf_counter()-t0:.2f}s", flush=True)
except Exception as e:
    print(f"LOI hoac TIMEOUT sau {time.perf_counter()-t0:.2f}s: {e}", flush=True)

cur.close()
conn.close()
