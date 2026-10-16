# Lỗi giải thích + tư vấn nghề: chỉ số tự động trước / sau (cv2job-core, 20 CV × top-5 = 100 giải thích + 20 tư vấn)

Cùng 20 CV với bộ chấm LLM-as-judge (human_rating/items.json). `python -m agent.Eval.eval_explain_errors`.

- **Trước**: text = rows_cv2job-core.jsonl (2026-10-14, bộ 2 giám khảo LLM đã chấm); "còn thiếu" tính lại từ job_skills đã lưu
  bằng matcher trước bản sửa (`--old-matcher`).
- **Sau**: rows_cv2job-core_v2.jsonl, sinh lại bằng code hiện tại (eval_core_llm --tag _v2) -> human_rating_v2/.

| Chỉ số | Trước | Sau |
|---|---|---|
| mục "thiếu" có trong toàn văn CV (false_missing) | 49/807 = 6,1% | 0/757 = 0% |
| giải thích có ≥ 1 mục "thiếu" sai | 33/100 | 0/100 |
| câu nêu số năm khác parsers/experience.py | 69/100 | 0/100 |
| câu lộ điểm kỹ thuật (0,83) | 7/100 | 0/100 |
| kỹ năng "nên học" mà CV đã có | 12/107 = 11,2% | 0/100 |
| tư vấn nêu Director / Executive / giám đốc ngoài cấp tiếp theo | 9/20 | 1/20 |

Lưu ý khi đọc:
- false_missing đo bằng CHÍNH luật agent dùng để sửa (explain.text_evidence: cùng từ gốc trong 5 từ, bằng cấp >= yêu
  cầu) -> "sau = 0" là theo định nghĩa. Luật bảo thủ: không bắt đồng nghĩa ("Cost control" vs "Control Project Budget"
  có; "Cashiering" vs "POS" không) nên số "trước" thấp hơn mức giám khảo LLM nêu (~2/3 mục). Phép đo độc lập là
  giám khảo LLM chấm lại human_rating_v2/rating.html.
- Số năm / điểm số / cấp độ: agent.hr_reasoning.check bỏ câu LLM vi phạm -> câu mẫu (explain_llm_ok 0,917, career 0,958).
- Cấp độ hiện tại = min(theo số năm, theo chức danh CV); chỉ số năm thì tối đa Mid-Senior (career.current_level).
- Xếp hạng không đổi: độ phủ kỹ năng cho rerank giữ cách tính cũ (explain._rank_cov). Tính cả text_evidence vào xếp
  hạng: P@5 0,92 -> 0,90, nDCG@5 0,679 -> 0,710 (20 CV, ablation) -> không dùng.

## v2 -> v3 (2026-10-17, vòng cuối)

Đo cùng luật hiện tại (text_evidence v3, số năm với as_of = năm cuối ghi trong CV). v2 = rows_cv2job-core_v2.jsonl (2 giám
khảo LLM đã chấm: đúng 1,61/3), v3 = rows_cv2job-core_v3.jsonl -> human_rating_v3/rating.html.

| Chỉ số | v2 | v3 |
|---|---|---|
| giải thích có ≥ 1 mục "thiếu" mà CV có | 24/100 | 0/100 |
| mục "thiếu" có trong CV | 28/757 = 3,7% | 0/733 |
| câu nêu số năm khác code (as_of năm cuối CV) | 50/100 | 0/100 |
| kỹ năng "nên học" CV đã có | 4/100 | 0/91 |
| tư vấn vượt cấp | 1/20 | 0/20 |
| CV có job trùng trong top-5 | 4/20 | 0/20 |

Đổi ở v3: as_of = năm cuối trong CV cho eval (parsers/experience.latest_year_as_of, dùng chung với eval_rerank.cv_years;
production vẫn là hôm nay); text_evidence thêm nhóm đồng nghĩa (Office suite, cash handling, cost savings, insurance
verification, client relationship), entries ~ entry, bỏ "relationship", không ghép chữ của 2 mục CV; fixture top-5 gộp tin
trùng (agent/dedupe.py) + bù từ search hiện tại (cv2job_backfill.jsonl); bỏ "Verbal"/"Written" đứng riêng; câu mẫu không ghi
"k/n"; bỏ câu lặp nguyên văn. Ablation không đổi: Vfinal P@5 0,92, nDCG@5 0,679.

Còn lại (không làm v4): đồng nghĩa ngoài nhóm ("Content creation" vs "wrote press releases", "Lesson planning" khi CV chỉ ghi
"curriculum") vẫn sót — cần so nghĩa với câu CV; cosine bge-m3 vẫn ghép điểm khớp vô nghĩa với cụm rác trong CV
("Vast knowledge of strains"); 12/120 mục rơi về câu mẫu (quá dài / nhắc kỹ năng ngoài dữ kiện).
