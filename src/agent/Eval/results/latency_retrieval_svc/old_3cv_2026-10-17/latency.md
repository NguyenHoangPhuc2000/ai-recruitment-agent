# Thời gian từng bước — Agent CV -> Job (trọn luồng)

3 lượt sau khi đã nạp model; lượt nạp model: 73.8 s (không tính) (nửa PDF, nửa ảnh OCR). LLM lõi: cv2job-core. Đơn vị: giây.

| Bước | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| parse_cv | 3 | 4.0 | 5.8 | 4.7 | 6.0 |
| review_profile | 3 | 0.0 | 0.0 | 0.0 | 0.0 |
| record_feedback | 3 | 0.0 | 0.0 | 0.0 | 0.0 |
| retrieve_jobs | 3 | 5.3 | 7.0 | 4.4 | 7.2 |
| rank_jobs | 3 | 3.7 | 8.6 | 4.8 | 9.2 |
| explain_jobs | 3 | 0.0 | 0.0 | 0.0 | 0.0 |
| verify_explanations | 3 | 0.0 | 0.0 | 0.0 | 0.0 |
| career_advice | 3 | 4.3 | 11.5 | 6.0 | 12.3 |
| log_to_db | 3 | 0.1 | 0.1 | 0.1 | 0.1 |
| reparse_cv | 1 | 19.4 | 19.4 | 19.4 | 19.4 |
| **Tổng lượt** | 3 | 18.1 | 45.6 | 26.4 | 48.7 |
|   CV PDF | 2 | 15.2 | 17.8 | 15.2 | 18.1 |
|   CV ảnh (OCR) | 1 | 48.7 | 48.7 | 48.7 | 48.7 |

LLM viết theo yêu cầu trên web (không nằm trong lượt chạy):

| Bước | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| explain_job1 | 3 | 4.5 | 5.0 | 4.6 | 5.0 |
| career_advice_llm | 3 | 4.8 | 4.9 | 4.8 | 4.9 |

Tài nguyên mỗi lượt (MB; GPU = cả máy qua nvidia-smi, gồm Ollama; % dùng GPU trung bình):

| Chỉ số | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| rss_peak_mb | 3 | 106.0 | 369.7 | 186.0 | 399.0 |
| ram_avail_min_mb | 3 | 18.0 | 155.7 | 67.3 | 171.0 |
| gpu_mem_peak_mb | 3 | 2643.0 | 2644.8 | 2643.7 | 2645.0 |
| gpu_util_mean | 3 | 11.0 | 15.3 | 12.4 | 15.8 |

Quyết định của agent trong 3 lượt: drop_ungrounded 2, reparse 1.

Đo trên laptop 8 GB RAM, GPU 4 GB (Ollama + bge-m3 CPU + Postgres Docker cùng máy). RAM trống chỉ ~0,4 GB trong lúc đo -> Postgres bị đẩy ra đĩa, retrieve_jobs dao động 0,2–30 s. rank_jobs / career_advice gồm trích kỹ năng job chưa có trong cache (LLM lõi), nên giảm khi cache đầy.
