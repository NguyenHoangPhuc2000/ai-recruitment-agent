# Prometheus + Grafana với số thật (2026-10-19)

Stack 4 service (image GHCR, `--profile qdrant --profile ollama --profile monitoring`), Prometheus thu `GET /metrics`
của container app mỗi 15 s. Tải: Locust 10 người dùng, 8 phút (`tests/load/locustfile.py`: 8 người gõ gợi ý + 2 người
tải CV), từ host vào `127.0.0.1:8000`.

- `grafana_cv2job.jpg`: dashboard "CV2Job agent" (lượt/phút, p50/p95 trọn lượt, p95 từng node, RAM tiến trình web)
- `prometheus_queries.txt`: số lấy thẳng từ Prometheus (cửa sổ 30 phút)
- `monitoring_u10_stats.csv`, `monitoring_u10.html`: báo cáo Locust

## Kết quả

| Chỉ số | Giá trị |
|---|---|
| Request (Locust) | 11.012, **0 lỗi**, ~23 request/s; p50 32 ms / p95 250 ms (gộp) |
| Gợi ý khi gõ (`/api/suggest?kind=title`) | 6.373 request, p50 23 ms / p95 130 ms — vẫn nhanh khi agent đang chạy CV |
| Lượt CV xong (`agent_runs_total`) | 6 (server chạy 1 lượt / lúc, lượt khác nhận 429 rồi thử lại) |
| Trọn lượt trong server (`agent_run_seconds`) | p50 ~52 s / p95 ~246 s |
| Trọn lượt phía người dùng (Locust, kể cả chờ hàng) | 1 lượt không chờ 109 s; 5 lượt phải chờ p50 158 s / p95 176 s |
| p95 từng node | rank_jobs ~105 s, career_advice ~52 s, retrieve_jobs ~20 s, parse_cv ~5 s |
| RAM tiến trình web (đỉnh) | 219 MiB |

p50/p95 lấy từ histogram (bucket thô) trên 6 lượt — chỉ để minh hoạ giám sát, số latency chính thức xem
`latency_retrieval_svc/` (20 CV, p50 33,5 s / p95 60,3 s). Lượt trong container chậm hơn chủ yếu ở rank_jobs: cross-encoder
chạy CPU (`CV2JOB_RERANK_DEVICE=cpu`) và trích kỹ năng job mới bằng LLM, cùng lúc với tải gợi ý từ 8 người dùng.
