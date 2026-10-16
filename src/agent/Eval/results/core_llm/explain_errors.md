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
