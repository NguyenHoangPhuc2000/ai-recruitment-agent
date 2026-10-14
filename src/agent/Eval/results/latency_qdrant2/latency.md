# Thời gian từng bước — Agent CV -> Job (trọn luồng)

20 lượt sau khi đã nạp model (nửa PDF, nửa ảnh OCR); lượt nạp model: 98.3 s (không tính). LLM lõi: cv2job-core. Đơn vị: giây.

| Bước | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| parse_cv | 20 | 9.4 | 22.0 | 10.9 | 25.7 |
| review_profile | 20 | 0.0 | 0.0 | 0.0 | 0.0 |
| record_feedback | 20 | 0.0 | 0.0 | 0.0 | 0.0 |
| retrieve_jobs | 20 | 8.0 | 14.7 | 8.2 | 15.6 |
| rank_jobs | 20 | 2.8 | 13.6 | 5.2 | 19.6 |
| explain_jobs | 20 | 0.0 | 0.0 | 0.0 | 0.0 |
| verify_explanations | 20 | 0.0 | 0.0 | 0.0 | 0.0 |
| career_advice | 20 | 7.3 | 12.4 | 7.4 | 12.9 |
| log_to_db | 20 | 0.1 | 0.1 | 0.1 | 0.2 |
| **Tổng lượt** | 20 | 31.1 | 51.6 | 31.8 | 52.0 |
|   CV PDF | 10 | 20.1 | 26.5 | 19.6 | 26.6 |
|   CV ảnh (OCR) | 10 | 44.8 | 51.8 | 44.1 | 52.0 |

LLM viết theo yêu cầu trên web (không nằm trong lượt chạy):

| Bước | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| explain_job1 | 20 | 4.8 | 6.6 | 5.1 | 9.5 |
| career_advice_llm | 20 | 4.9 | 5.3 | 4.9 | 5.4 |

Quyết định của agent trong 20 lượt: drop_ungrounded 17.

Đo trên laptop 8 GB RAM, GPU 4 GB (Ollama + bge-m3 CPU + cross-encoder + Postgres Docker cùng máy). RAM trống chỉ ~0,4 GB trong lúc đo -> Postgres bị đẩy ra đĩa, retrieve_jobs dao động 0,2–30 s. rank_jobs / career_advice gồm trích kỹ năng job chưa có trong cache (LLM lõi), nên giảm khi cache đầy.
