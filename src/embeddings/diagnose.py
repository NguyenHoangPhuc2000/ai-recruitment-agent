import time
from db import get_db_connection, count_job_postings

# 1. Đo số lượng bản ghi
print("=== COUNT ===")
t0 = time.perf_counter()
count_job_postings()
print(f"Thoi gian count: {time.perf_counter()-t0:.2f}s\n")

# 2. Đo thời gian kết nối DB thuần (không query)
print("=== CONNECT ONLY ===")
t0 = time.perf_counter()
conn = get_db_connection()
print(f"Thoi gian ket noi: {time.perf_counter()-t0:.2f}s\n")

# 3. Đo thời gian encode query (BGE-M3, không đụng DB)
print("=== ENCODE QUERY (embedding model only) ===")
from embedding import encode_query
t0 = time.perf_counter()
vec = encode_query("python developer 3 years experience")
print(f"Thoi gian encode: {time.perf_counter()-t0:.2f}s, dim={len(vec)}\n")

# 4. Đo thời gian search dense đơn giản (đã có vector, chỉ đo phần DB)
print("=== RAW SQL semantic-only, EXPLAIN ANALYZE ===")
cur = conn.cursor()
t0 = time.perf_counter()
cur.execute(
    "EXPLAIN ANALYZE SELECT job_id, (embedding <=> %s::vector) AS d "
    "FROM job_postings ORDER BY d ASC LIMIT 100;",
    (vec,),
)
for row in cur.fetchall():
    print(row[0])
print(f"Thoi gian EXPLAIN ANALYZE roundtrip (python-side): {time.perf_counter()-t0:.2f}s\n")
cur.close()
conn.close()

# 5. Đo full semantic_search_top_k() end-to-end
print("=== semantic_search_top_k() full ===")
from search import semantic_search_top_k
t0 = time.perf_counter()
r = semantic_search_top_k("python developer 3 years experience", k=5)
print(f"Thoi gian: {time.perf_counter()-t0:.2f}s, ket qua: {len(r)}\n")

# 6. Đo full weighted_hybrid_search_top_k() end-to-end
print("=== weighted_hybrid_search_top_k() full ===")
from search import weighted_hybrid_search_top_k
t0 = time.perf_counter()
r = weighted_hybrid_search_top_k("python developer 3 years experience", k=5)
print(f"Thoi gian: {time.perf_counter()-t0:.2f}s, ket qua: {len(r)}\n")
