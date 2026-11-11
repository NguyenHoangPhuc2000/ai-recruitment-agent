# LLM lõi trước / sau lượng tử hoá (cv2job-core: Qwen2.5-3B + QLoRA 4 nhiệm vụ)

Máy đo: NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, Ollama trong Docker. Hai nhiệm vụ agent thật sự gọi LLM khi chạy, đúng prompt và tham số của agent (JSON mode, temperature 0, num_ctx 4096): trích kỹ năng tin tuyển dụng (40 JD có nhãn gold) và đọc CV thành hồ sơ (12 CV tổng hợp có nhãn, 6 EN + 6 VI). Mỗi bản chạy 3 lượt trên cả hai bộ, không tính lượt nạp model. Giải thích từng job là câu mẫu từ code, tư vấn nghề mặc định cũng là câu mẫu, nên không có gì để đo.

**FP16 (chưa nén, file 6,18 GB) không đo được trên máy này.** Ollama báo cần 7,5 GB khi nạp, trong khi Docker có 4,3 GB RAM và GPU 4 GB: chỉ 14/37 lớp lên GPU, 3,8 GB còn lại nằm trên CPU. Thử 2026-11-11: nạp model mất 176 s, lời gọi thử đầu tiên (vài token) chưa trả sau hơn 1 phút thì dừng. Vì vậy bảng lấy Q8_0 làm mốc "trước".

## Bộ nhớ

| Bản | File (GB) | Bộ nhớ khi nạp (GB) | Phần trên GPU | Đỉnh VRAM khi sinh (MB, tăng so với trước khi nạp) | Nạp model (s) |
|---|---|---|---|---|---|
| Q8_0 (8-bit) | 3.29 | 4.57 | 3.46 GB (76%) | 3004 (đỉnh 3435, trước 431) | 96.4 |
| Q4_K_M (4-bit, đang dùng) | 1.93 | 2.92 | 2.92 GB (100%) | 2399 (đỉnh 2902, trước 503) | 23.9 |

## Trích kỹ năng tin tuyển dụng

| Bản | Sinh (token/s) | ms/token (min–max 3 lượt) | Token sinh TB | Đọc prompt (token/s) | Một lời gọi: TB / p50 / p95 (s) | F1 exact | F1 soft |
|---|---|---|---|---|---|---|---|
| Q8_0 (8-bit) | 5.6 | 179.9 (146.3–225.0) | 50 | 747.9 | 9.9 / 8.9 / 15.3 | 0.354 | 0.564 |
| Q4_K_M (4-bit, đang dùng) | 40.6 | 24.6 (23.9–25.5) | 48 | 3298.2 | 1.4 / 1.4 / 1.9 | 0.346 | 0.550 |

## Đọc CV thành hồ sơ

| Bản | Sinh (token/s) | ms/token (min–max 3 lượt) | Token sinh TB | Đọc prompt (token/s) | Một lời gọi: TB / p50 / p95 (s) | Tên đúng | Chức danh đúng | Số năm đúng | Recall kỹ năng |
|---|---|---|---|---|---|---|---|---|---|
| Q8_0 (8-bit) | 5.0 | 199.9 (151.9–276.0) | 128 | 787.7 | 26.4 / 24.3 / 40.9 | 12/12 | 12/12 | 12/12 | 0.981 |
| Q4_K_M (4-bit, đang dùng) | 44.7 | 22.4 (22.2–22.6) | 119 | 5969.1 | 2.8 / 2.7 / 3.4 | 12/12 | 11/12 | 12/12 | 0.870 |

So với Q8_0 (8-bit):

- **Q4_K_M (4-bit, đang dùng)**: file nhỏ hơn 41% (3.29 → 1.93 GB); đỉnh VRAM tăng thêm 3004 → 2399 MB.
  - Trích kỹ năng tin tuyển dụng: ms/token 179.9 → 24.6 (7.3 lần nhanh hơn); một lời gọi 9.9 → 1.4 s; số câu trả lời đổi giữa các lượt: 0 và 0 / 40.
  - Đọc CV thành hồ sơ: ms/token 199.9 → 22.4 (8.9 lần nhanh hơn); một lời gọi 26.4 → 2.8 s; số câu trả lời đổi giữa các lượt: 0 và 0 / 12.

Cách đọc:

- Chênh tốc độ chủ yếu do bản lớn KHÔNG VỪA GPU 4 GB (xem cột "Phần trên GPU"): phần còn lại chạy trên CPU. Trên GPU đủ VRAM cho cả hai bản, chênh lệch sẽ nhỏ hơn nhiều; số này là của máy demo, không phải của phép lượng tử hoá nói chung.
- Chênh F1 nằm trong nhiễu: khoảng tin cậy 95% của F1 soft trên 40 JD này rộng cỡ ±0,05 (results/job_skills/job_skills.md), nên chỉ kết luận được là không thấy mất độ chính xác đo được, không kết luận được bản nào tốt hơn. Bộ CV chỉ 12 file: chênh 1 file là 8 điểm phần trăm.
- Đỉnh VRAM là mức của CẢ GPU (nvidia-smi) trừ mức trước khi nạp; tiến trình khác dùng GPU trong lúc đo sẽ lẫn vào.
- Giới hạn: một máy; nhãn gold JD do LLM gán; CV là CV tổng hợp dựng bằng mẫu, sạch hơn CV thật; không đo ô chat (không có nhãn).
