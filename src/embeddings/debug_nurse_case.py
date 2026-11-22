"""
debug_nurse_case.py
--------------------
Debug chuyên biệt cho case self-retrieval FAIL: job_id 3902332039
("Registered Nurse") không tìm lại được chính nó trong top-5.

Chạy: python debug_nurse_case.py (từ đúng thư mục src/embeddings/)

Mục đích: trả lời 3 câu hỏi cụ thể
1. or_query sinh ra cho JD gốc của job 3902332039 là gì? Có bị loãng
   bởi từ chung ngành y tế (nurse, patient, shift, hospital...) không?
2. Job gốc 3902332039 có nằm trong candidate_pool_size=100 của NHÁNH
   semantic không? Của nhánh keyword không? Hay bị loại từ cả 2?
3. 5 job trả về ở top-5 là gì (title/company) — chúng có giống JD gốc
   đến mức "trùng lặp gần" (near-duplicate) không?
"""

from db import get_db_connection
from embedding import encode_query
from search import _extract_safe_words, _select_top_words_for_or_query, STOP_WORDS
from config import settings

TARGET_JOB_ID = "3902332039"
_MAX_JD_CHARS_FOR_EMBEDDING = 4000


def _truncate(text: str, max_chars: int = _MAX_JD_CHARS_FOR_EMBEDDING) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated.strip()


def main():
    conn = get_db_connection()
    if not conn:
        print("Không kết nối được DB.")
        return
    cur = conn.cursor()

    # 1. Lấy đúng JD gốc của job_id target
    cur.execute(
        "SELECT id, job_id, title, company, description FROM job_postings WHERE job_id = %s;",
        (TARGET_JOB_ID,),
    )
    row = cur.fetchone()
    if not row:
        print(f"Không tìm thấy job_id={TARGET_JOB_ID} trong DB.")
        return
    internal_id, job_id, title, company, description = row
    print(f"=== JD GỐC: job_id={job_id} | title={title!r} | company={company!r} ===")
    print(f"Độ dài description: {len(description)} ký tự\n")

    query_text = _truncate(description)
    print(f"--- Query text (sau truncate, {len(query_text)} ký tự) ---")
    print(query_text[:500], "..." if len(query_text) > 500 else "")
    print()

    # 2. or_query sinh ra
    raw_words = _extract_safe_words(query_text.replace(",", " "))
    words = [w for w in raw_words if len(w) > 1 and w.lower() not in STOP_WORDS]
    if not words:
        words = raw_words or ["job"]
    words = _select_top_words_for_or_query(words)
    or_query = " | ".join(words)
    print(f"=== OR_QUERY ({len(words)} từ) ===")
    print(or_query)
    print()

    # 3. Encode query
    print("Đang encode query...")
    query_embedding = encode_query(query_text)

    # 4. Kiểm tra job gốc có nằm trong candidate_pool semantic không
    candidate_pool_size = 100
    cur.execute(
        """
        SELECT id, job_id,
               (embedding <=> %s::vector) AS distance,
               ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector ASC) AS rnk
        FROM job_postings
        ORDER BY embedding <=> %s::vector ASC
        LIMIT %s;
        """,
        (query_embedding, query_embedding, query_embedding, candidate_pool_size),
    )
    semantic_pool = cur.fetchall()
    self_in_semantic = [r for r in semantic_pool if r[1] == TARGET_JOB_ID]
    print(f"=== SEMANTIC POOL (top {candidate_pool_size}) ===")
    if self_in_semantic:
        r = self_in_semantic[0]
        print(f"Job gốc CÓ trong pool semantic — rank={r[3]}, distance={r[2]:.5f}")
    else:
        print(f"Job gốc KHÔNG nằm trong top {candidate_pool_size} semantic candidates!")
        cur.execute(
            "SELECT (embedding <=> %s::vector) FROM job_postings WHERE job_id = %s;",
            (query_embedding, TARGET_JOB_ID),
        )
        own_dist = cur.fetchone()
        print(f"  (Distance thực tế của chính job này tới query: {own_dist[0]:.5f})")
    print()

    # 5. Kiểm tra job gốc có nằm trong candidate_pool keyword không
    cur.execute(
        """
        SELECT id, job_id, ts_rank_cd(fts_tokens, to_tsquery('simple', %s)) as score,
               ROW_NUMBER() OVER (ORDER BY ts_rank_cd(fts_tokens, to_tsquery('simple', %s)) DESC) AS rnk
        FROM job_postings
        WHERE fts_tokens @@ to_tsquery('simple', %s)
        ORDER BY score DESC
        LIMIT %s;
        """,
        (or_query, or_query, or_query, candidate_pool_size),
    )
    keyword_pool = cur.fetchall()
    self_in_keyword = [r for r in keyword_pool if r[1] == TARGET_JOB_ID]
    print(f"=== KEYWORD POOL (top {candidate_pool_size}, tổng match={len(keyword_pool)}) ===")
    if self_in_keyword:
        r = self_in_keyword[0]
        print(f"Job gốc CÓ trong pool keyword — rank={r[3]}, ts_rank_cd={r[2]:.6f}")
    else:
        print(f"Job gốc KHÔNG nằm trong top {candidate_pool_size} keyword candidates!")
        cur.execute(
            "SELECT ts_rank_cd(fts_tokens, to_tsquery('simple', %s)) FROM job_postings WHERE job_id = %s;",
            (or_query, TARGET_JOB_ID),
        )
        own_score = cur.fetchone()
        print(f"  (ts_rank_cd thực tế của chính job này: {own_score[0] if own_score else 'N/A'})")
    print()

    # 6. Lấy 5 job thực tế trả về ở top-5 (chạy lại đúng hybrid query) để so sánh title/company
    from search import weighted_hybrid_search_top_k

    results = weighted_hybrid_search_top_k(query_text, k=5)
    print("=== TOP-5 THỰC TẾ TRẢ VỀ (so sánh với JD gốc) ===")
    for i, r in enumerate(results, 1):
        marker = " <-- ĐÂY LÀ JOB GỐC" if r["job_id"] == TARGET_JOB_ID else ""
        print(
            f"{i}. job_id={r['job_id']} | title={r['title']!r} | company={r['company']!r} "
            f"| hybrid_score={r['hybrid_score']:.5f} | in_semantic={r['in_semantic']} "
            f"| in_keyword={r['in_keyword']}{marker}"
        )

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
