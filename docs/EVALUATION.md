# Báo cáo đánh giá xếp hạng: P@5, MRR, nDCG@5

Nguồn: `src/agent/Eval/results/labeling_cv2job/` (`ablation/`, `rerank/`, `weights/`, `qdrant/`, `agreement/`), sinh bởi các script
`src/agent/Eval/eval_*.py`. Cài đặt metric: `src/embeddings/metrics.py` (P@K, MRR, nDCG@K) và các script eval ở trên.

## 1. Thiết lập

- 20 CV, 1.028 nhãn fit 0/1/2 (0 không hợp, 1 hợp một phần, 2 hợp). Query = text CV thô 2000 ký tự, top-10 → top-5.
- **P@5**: tỉ lệ job trong top-5 có nhãn ≥ 1 (cột "≥ 2" là P@5 nghiêm ngặt, chỉ tính nhãn 2).
- **MRR**: 1 / hạng của job phù hợp đầu tiên trong top-5.
- **nDCG@5**: gain 2^nhãn − 1, chiết khấu log2(hạng+1), chuẩn hoá theo xếp hạng lý tưởng.
- Job chưa nhãn tính là không phù hợp; `judged@5` là tỉ lệ top-5 đã có nhãn (1,00 = không bị chấm thiệt).
- Khoảng tin cậy 95%: bootstrap ghép cặp theo CV. Δ so với Baseline 2 (bge-m3 dense).

## 2. Ablation (nhãn ≥ 1)

| Cấu hình | P@5 | MRR | nDCG@5 | Δ P@5 so với B2 | Δ nDCG@5 so với B2 |
|---|---|---|---|---|---|
| B1 BM25 | 0,81 | 0,888 | 0,481 | −0,050 [−0,190, +0,090] | −0,129 [−0,284, +0,035] |
| B2 bge-m3 dense | 0,86 | 0,912 | 0,610 | — | — |
| V1 hybrid | 0,86 | 0,950 | 0,619 | 0,000 | +0,009 [−0,010, +0,034] |
| V2 + cross-encoder | 0,86 | 0,925 | 0,598 | 0,000 [−0,040, +0,040] | −0,012 [−0,087, +0,065] |
| **V3 đa yếu tố (agent)** | **0,92** | **0,975** | **0,679** | **+0,060 [+0,020, +0,100]** | **+0,069 [+0,008, +0,130]** |

Ngưỡng nghiêm ngặt (nhãn ≥ 2): P@5 B1 0,31 → B2 0,47 → V3 0,55; MRR 0,426 → 0,672 → 0,742; nDCG@5 giữ như trên.
Cải thiện của V3 so với B2 có ý nghĩa thống kê ở P@5 và nDCG@5 (khoảng tin cậy không chứa 0); hybrid và cross-encoder thì không.

## 3. Kết quả khác

- **Quét trọng số semantic/keyword** (query thô, nhãn ≥ 1): P@5 0,83 từ 1,0/0,0 đến 0,7/0,3; 0,79 ở 0,6/0,4; 0,61 ở 0,5/0,5; 0,41 ở 0,3/0,7; 0,38 ở 0/1. Tăng keyword quá 0,4 làm tụt rõ.
- **Qdrant so với pgvector** (843 nhãn, top-10): nDCG@10 0,606 so với 0,614; P@5 0,870 so với 0,820; MRR@10 0,950 so với 0,957. Không khác biệt có ý nghĩa; chỉ 48% top-10 trùng nhau.
- **Đồng thuận nhãn** (99 cặp): trùng 73,7%, Cohen κ 0,606, κ trọng số bậc hai 0,809, κ nhị phân (≥ 1) 0,780. Người gán thứ hai là Khánh; bộ LLM-as-judge kiểm riêng (xem `agreement/`).

## 4. Chỗ các kết quả không khớp nhau

Phép đo rerank riêng (`rerank/rerank.md`, 379 nhãn) cho P@5 của R2 đa yếu tố thấp hơn hybrid (0,77 so với 0,83, Δ −0,06) và nDCG@5 gần bằng (+0,010, không có ý nghĩa), trong khi ablation trên 1.028 nhãn cho V3 cao hơn (P@5 +0,06). Hai bộ nhãn khác nhau; phần nhãn bổ sung có thể làm thay đổi kết luận. Chưa kiểm cụ thể nguyên nhân, nên độ tin cậy của "rerank đa yếu tố tốt hơn hybrid" là vừa phải, không phải chắc chắn.

## 5. Giới hạn

- 20 CV, chủ yếu tiếng Anh. Chưa có số liệu theo nhóm CV (Việt/Anh, scan, nhiều cột, giả).
- Nhãn từ pooling các cấu hình tìm kiếm; trên `agent_top10` khoảng 88% cặp đã phù hợp nên các bộ phân loại accuracy gần như chỉ đoán "phù hợp" (bal. acc ≈ 0,5).
- Trọng số rerank chọn trên chính tập này bằng leave-one-CV-out, chưa kiểm trên tập ngoài.
