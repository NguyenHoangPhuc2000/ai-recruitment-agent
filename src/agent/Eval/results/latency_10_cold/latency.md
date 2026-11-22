# Thời gian từng bước — Agent CV -> Job (trọn luồng)

10 lượt KHÔNG warm-up: lượt đầu gồm cả nạp model (nửa PDF, nửa ảnh OCR). LLM lõi: cv2job-core. Đơn vị: giây.

| Bước | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| parse_cv | 10 | 4.3 | 20.1 | 8.4 | 20.9 |
| review_profile | 10 | 0.0 | 0.0 | 0.0 | 0.0 |
| record_feedback | 10 | 0.0 | 0.0 | 0.0 | 0.0 |
| retrieve_jobs | 10 | 5.8 | 38.5 | 10.9 | 62.8 |
| rank_jobs | 8 | 17.8 | 59.6 | 27.8 | 63.6 |
| explain_jobs | 10 | 0.0 | 0.0 | 0.0 | 0.0 |
| verify_explanations | 10 | 0.0 | 3.1 | 0.6 | 5.6 |
| career_advice | 10 | 10.3 | 18.8 | 9.8 | 22.1 |
| log_to_db | 10 | 0.1 | 0.2 | 0.1 | 0.2 |
| reparse_cv | 2 | 0.2 | 0.2 | 0.2 | 0.2 |
| accept_result | 2 | 0.0 | 0.0 | 0.0 | 0.0 |
| **Tổng lượt** | 10 | 50.2 | 112.4 | 52.1 | 112.6 |
|   CV PDF | 5 | 53.1 | 103.4 | 61.3 | 112.1 |
|   CV ảnh (OCR) | 5 | 47.5 | 100.7 | 42.8 | 112.6 |

LLM viết theo yêu cầu trên web (không nằm trong lượt chạy):

| Bước | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| explain_job1 | 8 | 4.7 | 6.3 | 5.0 | 7.1 |
| career_advice_llm | 10 | 4.5 | 4.8 | 4.5 | 4.8 |

Tài nguyên mỗi lượt (MB; GPU = cả máy qua nvidia-smi, gồm Ollama; % dùng GPU trung bình):

| Chỉ số | n | p50 | p95 | mean | max |
|---|---|---|---|---|---|
| rss_peak_mb | 10 | 1258.0 | 1325.3 | 1195.0 | 1346.0 |
| ram_avail_min_mb | 10 | 13.5 | 145.7 | 38.8 | 161.0 |
| gpu_mem_peak_mb | 10 | 2470.0 | 2470.0 | 2470.0 | 2470.0 |
| gpu_util_mean | 10 | 16.9 | 30.8 | 17.0 | 31.3 |

Quyết định của agent trong 10 lượt: drop_ungrounded 6, re_extract 1, reparse_failed 2, accept_result 2.

Đo trên laptop 8 GB RAM, GPU 4 GB (Ollama + bge-m3 CPU + cross-encoder + Postgres Docker cùng máy). RAM trống chỉ ~0,4 GB trong lúc đo -> Postgres bị đẩy ra đĩa, retrieve_jobs dao động 0,2–30 s. rank_jobs / career_advice gồm trích kỹ năng job chưa có trong cache (LLM lõi), nên giảm khi cache đầy.
