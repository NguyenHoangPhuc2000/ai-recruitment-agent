# Thời gian từng bước — Agent CV -> Job (trọn luồng)

10 lượt sau khi đã nạp model; lượt nạp model: 73.0 s (không tính) (nửa PDF, nửa ảnh OCR). LLM lõi: cv2job-core. Đơn vị: giây.

| Bước | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| parse_cv | 10 | 9.7 | 19.7 | 10.6 | 21.0 |
| review_profile | 10 | 0.0 | 0.0 | 0.0 | 0.0 |
| record_feedback | 10 | 0.0 | 0.0 | 0.0 | 0.0 |
| retrieve_jobs | 10 | 3.9 | 8.2 | 4.7 | 10.0 |
| rank_jobs | 10 | 10.8 | 18.5 | 11.3 | 18.6 |
| explain_jobs | 10 | 0.0 | 0.0 | 0.0 | 0.0 |
| verify_explanations | 10 | 0.0 | 0.0 | 0.0 | 0.0 |
| career_advice | 10 | 8.0 | 9.0 | 7.1 | 9.3 |
| log_to_db | 10 | 0.1 | 0.1 | 0.1 | 0.1 |
| **Tổng lượt** | 10 | 35.3 | 47.1 | 33.8 | 48.9 |
|   CV PDF | 5 | 25.6 | 31.9 | 24.5 | 32.9 |
|   CV ảnh (OCR) | 5 | 44.5 | 48.1 | 43.0 | 48.9 |

LLM viết theo yêu cầu trên web (không nằm trong lượt chạy):

| Bước | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| explain_job1 | 10 | 4.4 | 4.8 | 4.4 | 4.9 |
| career_advice_llm | 10 | 4.5 | 4.7 | 4.5 | 4.7 |

Tài nguyên mỗi lượt (MB; GPU = cả máy qua nvidia-smi, gồm Ollama; % dùng GPU trung bình):

| Chỉ số | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| rss_peak_mb | 10 | 1281.0 | 1410.0 | 1297.0 | 1495.0 |
| ram_avail_min_mb | 10 | 17.5 | 48.8 | 23.6 | 51.0 |
| gpu_mem_peak_mb | 10 | 2470.0 | 2470.0 | 2470.0 | 2470.0 |
| gpu_util_mean | 10 | 18.4 | 31.6 | 20.5 | 33.0 |

Quyết định của agent trong 10 lượt: drop_ungrounded 9.

Đo trên laptop 8 GB RAM, GPU 4 GB (Ollama + bge-m3 CPU + cross-encoder + Postgres Docker cùng máy). RAM trống chỉ ~0,4 GB trong lúc đo -> Postgres bị đẩy ra đĩa, retrieve_jobs dao động 0,2–30 s. rank_jobs / career_advice gồm trích kỹ năng job chưa có trong cache (LLM lõi), nên giảm khi cache đầy.
