# LLM lõi: model gốc vs fine-tune 4 nhiệm vụ (code agent thật, cặp ngoài dữ liệu train)

24 CV x top-5 job = 120 cặp. Giá trị [KTC 95% bootstrap theo CV].

| Chỉ số | cv2job-core |
|---|---|
| job_skills_per_job | 10.942 [10.65; 11.2] |
| grounded | 0.958 [0.936; 0.975] |
| contradict | 0.0 [0.0; 0.0] |
| skill_s | 8.281 [6.84; 9.987] |
| explain_llm_ok | 0.917 [0.842; 0.975] |
| explain_words | 59.555 [55.999; 62.921] |
| explain_s | 4.85 [4.722; 4.988] |
| career_llm_ok | 0.958 [0.875; 1.0] |
| career_words | 56.652 [52.391; 61.611] |
| career_s | 4.492 [4.354; 4.65] |
| explain_fail | {"quá dài": 5, "nhắc kỹ năng ngoài dữ kiện": 5} |
| career_fail | {"cấp độ ngoài dữ kiện": 1} |
