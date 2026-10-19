# Thời gian từng bước — Agent CV -> Job (trọn luồng)

20 lượt sau khi đã nạp model; lượt nạp model: 125.5 s (không tính) (nửa PDF, nửa ảnh OCR). LLM lõi: cv2job-core. Đơn vị: giây.

| Bước | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| parse_cv | 20 | 9.6 | 15.8 | 8.7 | 18.1 |
| review_profile | 20 | 0.0 | 0.0 | 0.0 | 0.0 |
| record_feedback | 20 | 0.0 | 0.0 | 0.0 | 0.0 |
| retrieve_jobs | 20 | 5.6 | 8.9 | 5.4 | 10.9 |
| rank_jobs | 20 | 2.8 | 8.6 | 3.5 | 9.6 |
| explain_jobs | 20 | 0.0 | 0.0 | 0.0 | 0.0 |
| verify_explanations | 20 | 0.0 | 0.0 | 0.0 | 0.0 |
| career_advice | 20 | 9.2 | 32.0 | 10.8 | 51.3 |
| log_to_db | 20 | 0.1 | 0.2 | 0.1 | 1.3 |
| **Tổng lượt** | 20 | 33.5 | 60.3 | 28.6 | 64.2 |
|   CV PDF | 10 | 12.6 | 42.1 | 17.7 | 60.1 |
|   CV ảnh (OCR) | 10 | 35.9 | 54.5 | 39.4 | 64.2 |

LLM viết theo yêu cầu trên web (không nằm trong lượt chạy):

| Bước | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| explain_job1 | 20 | 2.7 | 3.7 | 2.8 | 4.2 |
| career_advice_llm | 20 | 2.9 | 3.6 | 2.9 | 5.0 |

Tài nguyên mỗi lượt (MB; GPU = cả máy qua nvidia-smi, gồm Ollama; % dùng GPU trung bình):

| Chỉ số | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| rss_peak_mb | 20 | 237.5 | 500.1 | 257.4 | 578.0 |
| ram_avail_min_mb | 20 | 496.0 | 627.4 | 503.7 | 634.0 |
| gpu_mem_peak_mb | 20 | 2672.0 | 2672.0 | 2671.3 | 2672.0 |
| gpu_util_mean | 20 | 12.2 | 34.2 | 13.9 | 37.5 |

Quyết định của agent trong 20 lượt: drop_ungrounded 18.

Đo trên laptop 8 GB RAM, GPU 4 GB (Ollama + bge-m3 CPU + Postgres Docker cùng máy). RAM trống chỉ ~0,4 GB trong lúc đo -> Postgres bị đẩy ra đĩa, retrieve_jobs dao động 0,2–30 s. rank_jobs / career_advice gồm trích kỹ năng job chưa có trong cache (LLM lõi), nên giảm khi cache đầy.
