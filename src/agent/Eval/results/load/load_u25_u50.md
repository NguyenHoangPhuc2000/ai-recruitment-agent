# Test tải web app — 25 và 50 người dùng cùng lúc (Locust)

`tests/load/locustfile.py`, 6 phút mỗi mức, 2026-11-11, host `127.0.0.1`, tăng 5 người/giây. Tỉ lệ người dùng như lần 10 người:
9 phần xem / gõ sửa hồ sơ, 1 phần tải CV liên tục (tải -> xác nhận hồ sơ -> chờ xong -> mở giải thích + tư vấn).
Số liệu thô: `u25_stats.csv`, `u50_stats.csv`, `u25.html`, `u50.html`. Đơn vị: ms.

**Khác lần 10 người (2026-10-14), nên không so trực tiếp được:** lần này server chạy trong Docker (image dựng 2026-11-11, bge-m3 ở
container riêng), lần trước chạy `python main.py` trực tiếp; thời gian 6 phút thay vì 15 phút; không ghi RAM.

| Request | 25 người: n | p50 | p95 | 50 người: n | p50 | p95 |
|---|---|---|---|---|---|---|
| GET /api/suggest?kind=title | 5.678 | 220 | 1.100 | 6.200 | 920 | 3.200 |
| GET /api/suggest?kind=skill | 2.508 | 440 | 2.200 | 2.691 | 1.000 | 3.300 |
| GET /api/suggest/check | 455 | 430 | 2.400 | 478 | 1.100 | 3.300 |
| GET /api/suggest/related-skills (DB) | 461 | 840 | 13.000 | 491 | 1.400 | 6.000 |
| GET /api/runs/[id] | 242 | 370 | 1.900 | 273 | 1.000 | 4.200 |
| GET /api/health | 128 | 150 | 960 | 145 | 800 | 3.500 |
| GET / | 130 | 770 | 3.700 | 145 | 2.800 | 8.500 |
| POST /api/runs (202 hoặc 429) | 15 | 280 | 1.500 | 19 | 890 | 3.600 |
| POST /api/runs/[id]/confirm | 17 | 390 | 2.100 | 14 | 2.100 | 4.800 |
| **Trọn lượt CV, không phải chờ** | 5 | 49 s | 110 s | 5 | 46 s | 89 s |
| **Trọn lượt CV, phải chờ máy bận** | 6 | 54 s | 115 s | 4 | 89 s | 145 s |
| Tất cả | 9.995 | 300 | 1.900 | 10.729 | 990 | 3.500 |
| Request/giây | 27,7 | | | 29,9 | | |

Nhận xét:

- **Không có lỗi 5xx hay timeout** ở cả hai mức. Locust ghi 21 và 29 "lỗi", tất cả là 404 của `GET /api/runs/[id]`: kịch bản xem lại
  lượt cũ lấy id từ `logs/web_runs/` trên máy chủ thử, còn container vừa dựng lại không có các lượt đó. Đây là lỗi của kịch bản thử,
  không phải của server.
- **Thông lượng đã chạm trần ở khoảng 28–30 request/giây.** Tăng gấp đôi số người (25 -> 50) chỉ thêm 8% request, còn thời gian phản
  hồi tăng khoảng ba lần (p50 300 -> 990 ms, p95 1,9 -> 3,5 s). Trang chủ p50 2,8 s ở 50 người: đã chậm thấy rõ.
- **Số lượt CV xong không tăng theo số người:** 11 lượt trong 6 phút ở 25 người, 9 lượt ở 50 người. Server chạy một lượt agent mỗi
  lúc (GPU 4 GB), nên đây là giới hạn thiết kế: thêm người chỉ làm hàng chờ dài hơn (chờ p50 54 s -> 89 s).
- API gợi ý khi gõ (p50 0,2–1,0 s ở 25–50 người) chậm hơn nhiều so với lần 10 người (18–33 ms); một phần do khác môi trường chạy
  nên không tách được bao nhiêu là do tải.
- Kết luận cho báo cáo: trên một laptop 8 GB RAM / GPU 4 GB, hệ thống phục vụ ổn khoảng 10 người cùng lúc, còn dùng được nhưng chậm
  ở 25 người, và quá tải về thời gian phản hồi ở 50 người dù không sập. Muốn hơn cần hàng đợi lượt chạy + thêm GPU / máy.
