# LLM lõi: model gốc vs fine-tune 4 nhiệm vụ (code agent thật, cặp ngoài dữ liệu train)

24 CV x top-5 job = 120 cặp. Giá trị [KTC 95% bootstrap theo CV].

| Chỉ số | cv2job-core |
|---|---|
| job_skills_per_job | 10.875 [10.575; 11.142] |
| grounded | 0.955 [0.933; 0.971] |
| contradict | 0.0 [0.0; 0.0] |
| skill_s | 6.992 [6.058; 8.208] |
| explain_llm_ok | 0.892 [0.792; 0.975] |
| explain_words | 59.72 [56.37; 62.904] |
| explain_s | 4.572 [4.493; 4.652] |
| career_llm_ok | 0.958 [0.875; 1.0] |
| career_words | 53.522 [50.0; 57.304] |
| career_s | 4.354 [4.246; 4.471] |
| explain_fail | {"quá dài": 6, "nhắc kỹ năng ngoài dữ kiện": 7} |
| career_fail | {"nhắc kỹ năng ngoài dữ kiện": 1} |
