# LLM lõi trước / sau lượng tử hoá (cv2job-core: Qwen2.5-3B + QLoRA 4 nhiệm vụ)

Máy đo: NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, Ollama trong Docker. Nhiệm vụ: trích kỹ năng yêu cầu của tin tuyển dụng, 40 JD có nhãn gold, đúng prompt và tham số agent dùng (JSON mode, temperature 0, num_ctx 4096). Mỗi bản chạy một lượt, không tính lượt nạp model.

**FP16 (chưa nén, file 6,18 GB) không đo được trên máy này.** Ollama báo cần 7,5 GB khi nạp, trong khi Docker có 4,3 GB RAM và GPU 4 GB: chỉ 14/37 lớp lên GPU, 3,8 GB còn lại nằm trên CPU. Thử 2026-11-11: nạp model mất 176 s, lời gọi thử đầu tiên (vài token) chưa trả sau hơn 1 phút thì dừng. Vì vậy bảng lấy Q8_0 làm mốc "trước".

| Bản | File (GB) | Bộ nhớ khi nạp (GB) | Phần trên GPU | Sinh (token/s) | ms/token | Đọc prompt (token/s) | Một lời gọi: TB / p50 / p95 (s) | F1 exact | F1 soft |
|---|---|---|---|---|---|---|---|---|---|
| Q8_0 (8-bit) | 3.29 | 4.57 | 3.46 GB (76%) | 6.3 | 158.2 | 739.0 | 8.8 / 8.4 / 12.4 | 0.354 | 0.564 |
| Q4_K_M (4-bit, đang dùng) | 1.93 | 2.92 | 2.92 GB (100%) | 45.4 | 22.0 | 3212.0 | 1.3 / 1.2 / 1.8 | 0.346 | 0.550 |

So với Q8_0 (8-bit):

- **Q4_K_M (4-bit, đang dùng)**: file nhỏ hơn 41% (3.29 → 1.93 GB); ms/token 158.2 → 22.0 (7.2 lần nhanh hơn); một lời gọi 8.8 → 1.3 s; F1 soft 0.564 → 0.550 (-0.013).

Cách đọc:

- Chênh tốc độ chủ yếu do bản lớn KHÔNG VỪA GPU 4 GB (xem cột "Phần trên GPU"): phần còn lại chạy trên CPU. Trên GPU đủ VRAM cho cả hai bản, chênh lệch sẽ nhỏ hơn nhiều; số này là của máy demo, không phải của phép lượng tử hoá nói chung.
- Chênh F1 nằm trong nhiễu: khoảng tin cậy 95% của F1 soft trên 40 JD này rộng cỡ ±0,05 (results/job_skills/job_skills.md), nên chỉ kết luận được là không thấy mất độ chính xác đo được, không kết luận được bản nào tốt hơn.
- Giới hạn: một nhiệm vụ (trích kỹ năng tin tuyển dụng), 40 JD, mỗi bản một lượt, nhãn gold do LLM gán.
