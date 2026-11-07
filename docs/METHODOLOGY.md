# Phương pháp matching CV → Job

Tài liệu này mô tả cách hệ thống xếp hạng job cho một CV và lý do mỗi lựa chọn, kèm số liệu đo. Số liệu lấy từ
`src/agent/Eval/results/labeling_cv2job/` (20 CV, nhãn fit 0/1/2 tự gán); xem `EVALUATION.md` cho bảng đầy đủ.

## 1. Luồng

```
CV (PDF/DOCX/ảnh) -> đọc chữ (text layer / OCR) -> cv_guard (chữ ẩn, injection) -> parse hồ sơ (LLM lõi + luật)
  -> query = text CV thô 2000 ký tự
  -> Hybrid search trên Qdrant "jobs" (bge-m3 dense + sparse), top-10
  -> Rerank đa yếu tố -> top-5
  -> cv_guard hạ CV bị đánh giá high/critical xuống cuối -> giải thích bằng LLM từ dữ kiện đã kiểm
```

## 2. Thành phần và lựa chọn

| Thành phần | Cách làm | Vì sao |
|---|---|---|
| Semantic search | bge-m3 dense (1024 chiều, cosine), mỗi job một vector (cắt 1024 token) | Mạnh nhất trong các cấu hình chạy local; chia đoạn không giúp thêm (§3) |
| BM25 / keyword | Baseline B1: BM25. Trong hệ thống: nhánh sparse của bge-m3 (trọng số từ học được), trước đó là `ts_rank_cd` của Postgres FTS | BM25 một mình kém dense rõ rệt (P@5 nghiêm ngặt 0,31 so với 0,47) |
| Hybrid | Min-max điểm từng nhánh rồi cộng có trọng số, semantic 0,9 / keyword 0,1. RRF (k=60) vẫn có trong `embeddings/fusion.py` để so sánh | Quét trọng số trên query thô: P@5 bằng nhau (0,83) từ semantic 1,0 xuống 0,7, tụt từ 0,6 (0,79) và rõ ở 0,5 (0,61); chọn 0,9/0,1 vì nằm trong vùng phẳng, cách xa điểm tụt |
| Rerank | `điểm = 1·z(thứ hạng hybrid) + 2·z(độ phủ kỹ năng) + 0·z(khớp cấp độ)`; z-score trong danh sách của một CV; trọng số chọn leave-one-CV-out (20/20 fold cùng chọn) | Trong ba yếu tố, độ phủ kỹ năng (job yêu cầu bao nhiêu, CV có bao nhiêu) nhận trọng số lớn nhất; khớp cấp độ vẫn tính và lưu nhưng trọng số 0 |
| Cross-encoder | Đã thử, **không dùng** | Một mình làm P@5 tụt 0,83 → 0,52, và tốn VRAM/thời gian |
| An toàn | `cv_guard` làm sạch text trước embedding; CV high/critical bị đẩy xuống cuối, không loại | Không tự động loại ứng viên |

## 3. Cái đã thử và không dùng

- **Chia đoạn job** (window, section): nDCG@10 không hơn nhúng nguyên bài (0,668), section còn thấp hơn (0,633).
- **Chỉ sparse**: chỉ 36% top-10 có nhãn, không dùng riêng được.
- **Qwen3-embedding-0.6B**: nDCG@10 0,698 so với bge-m3 0,629 (+0,069, khoảng tin cậy 95% [−0,019, +0,151] gồm 0), nhúng chậm hơn 2,7 lần (131 so với 48 ms/job). Chưa đủ bằng chứng để đổi.
- **Qdrant so với pgvector**: tương đương (Δ nDCG@10 −0,008, khoảng tin cậy chứa 0); Qdrant dùng cho nhánh sparse và lọc metadata.

## 4. Giới hạn đã biết

- 20 CV, phần lớn CV tiếng Anh từ Resume.csv; chưa đo riêng CV tiếng Việt, CV scan, CV phức tạp.
- Nhãn gom từ top-K của các cấu hình tìm kiếm (pooling), nên thiếu cặp "dễ"; job chưa nhãn được tính là không phù hợp, và hệ thống nào ra job lạ sẽ bị chấm thiệt (cột `judged@5`).
- Độ đồng thuận nhãn người–người–LLM: κ 0,61 (κ trọng số bậc hai 0,81) trên 99 cặp, mức khá cao nhưng nhãn 1 ("hợp một phần") hay bị lệch sang 2.
- Trọng số rerank chọn trên chính 20 CV (leave-one-out), chưa kiểm trên CV ngoài.
