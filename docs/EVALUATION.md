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

- 20 CV, chủ yếu tiếng Anh. Số liệu theo nhóm CV (Việt/Anh, scan, nhiều cột, giả) chỉ có cho BƯỚC ĐỌC CV (mục 7), chưa có cho chất lượng gợi ý việc.
- **Không có nhãn của người làm tuyển dụng.** Đây là đề tài tốt nghiệp, nhóm không có chuyên viên HR tham gia chấm. Nhãn trong báo cáo thuộc ba loại, ghi rõ ở từng phép đo: nhãn fit do thành viên nhóm gán (mục 1–4), nhãn do LLM chấm (LLM-as-judge), và nhãn đúng theo cách xây dựng dữ liệu tổng hợp (mục 6–7). Không phép đo nào được gọi là "đánh giá của HR".
- Nhãn từ pooling các cấu hình tìm kiếm; trên `agent_top10` khoảng 88% cặp đã phù hợp nên các bộ phân loại accuracy gần như chỉ đoán "phù hợp" (bal. acc ≈ 0,5).
- Trọng số rerank chọn trên chính tập này bằng leave-one-CV-out, chưa kiểm trên tập ngoài.

## 6. So khớp kỹ năng JD với CV: báo nhầm (2026-11-10)

Phần "đã có / chưa thấy" do code tính (`agent/explain.py`, `SkillMatcher`): tìm chữ trong toàn văn CV (nguyên văn, cùng từ khác dạng, viết tắt, nhóm đồng nghĩa), sau đó so nghĩa bằng bge-m3 với các cụm trong hồ sơ đã đọc (cosine ≥ 0,72). LLM không tham gia quyết định này.

**Bộ đo** (`src/agent/Eval/false_missing_cases.json`, chạy `python -m agent.Eval.eval_false_missing`): 12 CV tổng hợp (8 Anh, 4 Việt), mỗi CV có 8 cặp (kỹ năng JD, câu CV chứng minh kỹ năng đó), 5 kỹ năng khác nghề và 5 kỹ năng cùng nghề không có trong CV. Tổng 96 cặp "có", 120 kỹ năng "không có". Các cặp do LLM (Claude) viết; nhãn đúng theo cách xây dựng, không phải nhãn người. Bộ này cố ý dồn các kiểu diễn đạt khó (chỉ 12/96 cặp nguyên văn), nên các tỉ lệ dưới đây cho biết kiểu nào máy bắt được, **không phải tỉ lệ ngoài thực tế**.

| Kiểu diễn đạt | Số cặp | Báo "chưa thấy" nhầm |
|---|---|---|
| Nguyên văn (Anh + Việt) | 12 | 0 |
| Cùng từ khác dạng ("Lead generation" ~ "Generated leads") | 16 | 0 (trước khi sửa: 6) |
| Viết tắt ("Accounts payable" ~ "AP") | 8 | 0 (trước khi sửa: 7) |
| Công cụ ngầm chứa kỹ năng ("Version control" ~ Git) | 12 | 8 |
| JD tiếng Anh, CV tiếng Việt | 12 | 11 |
| Việc cụ thể, không chung từ ("Content creation" ~ "wrote press releases"), CV Anh | 24 | 24 |
| Như trên, JD và CV tiếng Việt | 12 | 12 |
| **Tổng** | **96** | **55 (57,3%)**; trước khi sửa 68 (70,8%) |

Hai kiểu về 0 được sửa trên chính bộ này (hậu tố -ation/-ated, bảng 30 viết tắt) nên không phải số đo độc lập.

**Báo "đã có" nhầm:** kỹ năng khác nghề 0/60. Kỹ năng cùng nghề: 0/60 nếu chỉ tìm chữ; với bước so nghĩa là 1/60 khi hồ sơ đã đọc chỉ gồm tên công cụ và 10/60 khi hồ sơ gồm mọi kỹ năng CV có (trần trên). Cả 10 ca cùng kiểu: chung từ đầu hoặc cuối, khác đối tượng ("Payroll processing" ≈ "Invoice processing", cosine 0,72–0,84). Trong khi đó bước so nghĩa chỉ nhận đúng thêm 4/96 cặp.

**Xử lý:** giao diện tách ba mức: *đã có* (thấy chữ trong CV), *gần giống* (chỉ khớp nhờ so nghĩa; nêu cụm của CV mà máy dựa vào, không tính là đã có), *chưa thấy*. Ở trang phiên, mục gần giống tính nửa điểm khi xếp hạng CV. Xếp hạng việc làm (mục 2) không đổi vì ngưỡng 0,72 đã được chọn theo nhãn fit.

**Giới hạn đã khảo sát:** 55 cặp còn lại đều cần hiểu nghĩa (việc cụ thể, công cụ, khác ngôn ngữ). Các hướng đã thử và loại, đều có số đo:

| Hướng | Kết quả | Lý do loại |
|---|---|---|
| So nghĩa kỹ năng với từng câu CV bằng bge-m3 | Ca đúng cosine 0,63–0,65, ca sai 0,73–0,77 | Không có ngưỡng tách được; thêm 5–6 s/CV |
| Bảng đồng nghĩa sinh offline bằng LLM lớn | Phủ khoảng 30–35% lượt kỹ năng với 600 mục | Không phủ JD mới |
| Cross-encoder `bge-reranker-v2-m3` chấm (kỹ năng, dòng CV) | AUC 0,933; cho phép 1/60 nhầm thì cứu 16/55, 3/60 thì 38/55 | Kỹ năng không có điểm cao nhất (0,913) cao hơn mọi cặp đúng; khoảng 16 s/CV trên CPU với CV 11 dòng; âm tính trong phép thử đều khác nghề nên số còn lạc quan |
| LLM lõi suy kỹ năng từ phần kinh nghiệm | Không thử | Mô hình 3B: câu chat tự do lệch dữ kiện 2/3 lần trong phép thử thật; kỹ năng bịa sẽ vào thẳng "đã có", lỗi nặng hơn báo "chưa thấy" nhầm; phải huấn luyện lại |

Vì vậy hệ thống nói "chưa thấy trong CV" thay cho "thiếu", và người duyệt cần mở CV khi một kỹ năng quan trọng bị báo chưa thấy.

## 7. Bước đọc CV theo nhóm CV (2026-11-10)

`python -m parsers.Eval.bench_cv_groups` chạy đúng bước đọc CV của agent (đọc file / OCR → LLM lõi → schema → kiểm mâu thuẫn) trên 150 CV tổng hợp có nhãn do code sinh dữ liệu ghi. Kết quả đầy đủ: `src/parsers/Eval/results/cv_groups/cv_groups.md`.

| Nhóm | CV đọc được | Tên đúng hẳn | Số năm (lệch ≤ 1) | Kỹ năng (recall) | Thời gian/CV |
|---|---|---|---|---|---|
| Tiếng Anh | 48 | 43/48 | 45/45 | 1,00 | 5 s |
| Tiếng Việt | 48 | 48/48 | 45/45 | 0,95 | 5 s |
| DOCX | 30 | 30/30 | 30/30 | 1,00 | 3 s |
| PDF có lớp chữ | 36 | 35/36 | 36/36 | 0,98 | 4 s |
| Ảnh PNG (OCR) | 6 | 4/6 | 6/6 | 0,94 | 22 s |
| Ảnh scan JPG (OCR) | 6 | 4/6 | 6/6 | 0,81 | 16 s |

- Bố cục (1 cột, sidebar 2 cột, 3 cột, timeline) không tạo khác biệt đáng kể: kỹ năng 0,98–1,00.
- Tên: trước khi sửa chỉ đúng 37/96 vì LLM trả tên mất dấu ("Nguyen Van An"); sau khi lấy lại cụm có dấu từ chữ của CV là 91/96. 4/5 ca còn sai là ảnh mà OCR đã đọc mất dấu.
- CV giả / mâu thuẫn: 48/48 file cho kết quả đúng sau khi LLM đọc. File không phải CV: từ chối đúng mã 21/21. 6 CV tối giản (chỉ tên + tóm tắt) bị từ chối `not_cv`.
- Cờ mâu thuẫn trên 300 CV thật Resume.csv: 44 CV bị cờ (trước khi sửa 64). Đọc tay 84 cờ cũ (LLM đọc, không phải người làm HR): 32/79 cờ chồng thời gian có một bên không phải việc làm; luật đã sửa để chỉ xét khoảng dưới mục việc làm.
- Giới hạn: CV dựng bằng mẫu, sạch hơn CV thật; mỗi nhóm nhỏ chỉ 6 file; chỉ đo bước đọc CV.

## 8. Xếp hạng CV theo JD của phiên (2026-11-11)

`python -m agent.Eval.eval_session_ranking` (kết quả: `src/agent/Eval/results/session_ranking/`). 12 JD thật lấy từ kho tin tuyển dụng (2 mỗi ngành: kế toán, nhân sự, đầu bếp, giáo viên, IT, bán hàng) và 60 CV thật Resume.csv (10 mỗi ngành, đọc bằng LLM lõi). Mỗi JD xếp hạng cả 60 CV như trang phiên: trích kỹ năng JD, so với hồ sơ đã đọc và toàn văn CV, điểm = (đã có + 0,5 × gần giống) / số kỹ năng JD. CV "đúng" = cùng ngành với JD (10/60). Nhãn ngành có sẵn trong Resume.csv và là nhãn THAY THẾ cho độ phù hợp: CV cùng ngành chưa chắc hợp JD cụ thể. Xếp ngẫu nhiên cho P@k = 0,167 và AUC = 0,5.

| Cấu hình | P@5 | P@10 | nDCG@10 | MRR | AUC |
|---|---|---|---|---|---|
| **Như phiên** (toàn văn CV, gần giống nửa điểm) | **0,745** | **0,613** | **0,669** | **0,896** | **0,847** |
| Gần giống tính đủ điểm (cách tính trước 2026-11-10) | 0,717 | 0,593 | 0,645 | 0,877 | 0,837 |
| Bỏ bước so nghĩa (chỉ tìm chữ) | 0,724 | 0,579 | 0,639 | 0,882 | 0,829 |
| Chỉ so hồ sơ đã đọc, không có toàn văn | 0,600 | 0,490 | 0,556 | 0,875 | 0,738 |

- Có toàn văn CV là yếu tố tạo khác biệt lớn nhất (P@5 0,600 → 0,745, AUC 0,738 → 0,847). Ba cấu hình có toàn văn chỉ lệch nhau 0,02–0,03 trên 12 JD, chưa đủ để nói cấu hình nào hơn.
- Theo ngành không đều: kế toán, giáo viên, IT tốt (P@5 0,6–1,0; AUC 0,87–1,00); bán hàng và một JD đầu bếp kém (P@5 0,34–0,49). JD bán hàng yêu cầu kỹ năng chung (giao tiếp khách hàng, CRM) mà CV nhiều ngành đều có.
- Hoà điểm nhiều: với 6/12 JD, từ 23 đến 51 trong 60 CV được 0 điểm, nên thứ tự phía dưới bảng là ngẫu nhiên. P@k và nDCG lấy trung bình 20 lần xáo để phá hoà.
- Giới hạn: 12 JD, 60 CV, toàn tiếng Anh; nhãn ngành thay cho nhãn phù hợp; không có khoảng tin cậy; kỹ năng JD do LLM trích một lần, chạy lại có thể khác vài mục.
