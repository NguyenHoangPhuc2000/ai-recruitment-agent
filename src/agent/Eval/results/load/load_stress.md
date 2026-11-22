# Thử tải tăng dần để tìm điểm sập: 100 / 200 / 400 người (2026-11-12)

`tests/load/locustfile.py` (9 phần xem / gõ sửa hồ sơ, 2 người tải CV liên tục), 3 phút mỗi nấc, tăng 20 người/giây, host `127.0.0.1`,
stack Docker của commit `bb24b0f`. Số liệu thô: `u100_stats.csv`, `u200_stats.csv`, `u400_stats.csv` (+ `_history`, `.html`),
RAM / CPU container mỗi 10 giây: `ram_u*.txt`. Đơn vị: ms. Locust chạy trên CÙNG laptop (8 GB RAM, gần hết RAM trống) nên số
latency bị chính máy đo kéo xấu thêm; xem các con số là cận trên.

| Người dùng | Request | Lỗi | Request/giây | p50 | p95 | Lỗi 5xx / mất kết nối | RAM app cuối nấc |
|---|---|---|---|---|---|---|---|
| 25 (2026-11-11) | 9.995 | 0 | 27,7 | 300 | 1.900 | 0 | — |
| 50 (2026-11-11) | 10.729 | 0 | 29,9 | 990 | 3.500 | 0 | — |
| 100 | 1.871 | 7 (0,4%) | 10,3 | 5.300 | 26.000 | 0 | 387 MiB |
| 200 | 5.890 | 19 (0,3%) | 33,1 | 4.500 | 13.000 | 0 | 437 MiB |
| 400 | 5.248 | 15 (0,3%) | 29,3 | 12.000 | 27.000 | 0 | 504 MiB |

- **Không sập tới 400 người:** 0 lỗi 5xx, 0 mất kết nối, container app không khởi động lại, RAM app 387 → 504 MiB. Các lỗi duy nhất là
  404 khi mở lại một lượt cũ (`/api/runs/[id]`, id lấy từ thư mục log, một số lượt không còn đọc được), không phải lỗi server.
- **Suy giảm từ khoảng 50–100 người:** thông lượng chạm trần ~30 request/giây (đỉnh ngắn 50), thêm người chỉ làm hàng chờ dài ra.
  Theo ngưỡng "p95 > 10 giây", hệ thống vượt ngưỡng từ nấc 100 người (50 người: p95 3,5 giây). Gợi ý khi gõ (`/api/suggest`) p50 2,9 s ở
  100 người, 11 s ở 400 người: không còn dùng được để gợi ý theo từng ký tự.
- Nấc 100 người kém hơn nấc 200 (10 so với 33 request/giây): trong nấc 100 có một lượt agent chạy cùng lúc (container retrieval 330% CPU),
  và máy đo dùng chung CPU / RAM. Thứ tự giữa các nấc vì thế không chính xác; kết luận "trần ~30 request/giây, quá 50 người thì chậm rõ" giữ nguyên.
- Agent: chỉ 1–2 lượt CV xong mỗi nấc 3 phút (một lượt mỗi lúc, 130–165 giây ở 400 người).
- Nút cổ chai: một tiến trình web Python (CPU app ~100–120%, tức một lõi) và một lượt agent mỗi lúc (GPU 4 GB). Muốn phục vụ hơn ~50 người
  cùng lúc cần nhiều tiến trình web (uvicorn `--workers`) và hàng đợi lượt chạy; chưa làm.
