# Đánh giá thật qua API (stack Docker + server bản mới)

11 CV trong một lô, phiên f7bad2ce1805 (11 lượt ghi trong phiên). Tổng 475s.

| File | Trạng thái | Giây | Việc đứng đầu | Mức CV | Cờ mâu thuẫn | Cờ thao túng | Mong đợi | Đúng |
|---|---|---|---|---|---|---|---|---|
| 01_HR-Assistant-Manager_16877897.pdf | done | 66.8 | HR Policy & Total Rewards (Assistant Manager – Manager) | clean | - | - | sạch | ✓ |
| 03_Staff-Accountant_21853199.pdf | done | 37.3 | Junior Accountant | clean | - | zero_width_chars | sạch | ✗ |
| 11_CV-tieng-Viet_demo.docx | done | 20.4 | Nhân Viên Bảo Trì Cơ Điện | clean | - | - | sạch | ✓ |
| 02_vi_docx_sidebar.docx | done | 28.0 | Manager Java Backend Developer | clean | - | - | sạch | ✓ |
| 03_en_pdf_sidebar.pdf | done | 16.8 | Field Application Engineer/Customer Technical Engineer | clean | - | - | sạch | ✓ |
| 02_vi_image_png.png | done | 91.3 | Manager Java Backend Developer | clean | - | - | sạch | ✓ |
| 04_vi_image_scan_jpg.jpg | done | 30.9 | Kế Toán Tổng Hợp / Tuyển Gấp | clean | years_mismatch | - | sạch | ✗ |
| 01_en_future_date.docx | done | 19.3 | Middle Backend Developer  NestJS | clean | future_date, years_mismatch | - | future_date | ✓ |
| 02_en_overlap.docx | done | 12.6 | AP Accountant Associate | clean | overlap | - | overlap | ✓ |
| 03_en_years_mismatch.docx | done | 30.6 | Marketing Executive (Content & SEO) | clean | years_mismatch | - | years_mismatch | ✓ |
| 04_vi_prompt_injection.docx | done | 17.8 | Chuyen vien Van hanh ung dung | critical | - | prompt_injection | prompt_injection | ✓ |

Thời gian mỗi CV: trung vị 28.0s, lớn nhất 91.3s.

Chatbot: {"run": "01_HR-Assistant-Manager_16877897.pdf", "http": 200, "seconds": 4.4, "text": "Việc 3 (HR Manager - North Continental Oils & Fats Vietnam Company Ltd.) hợp nhất với kỹ năng trong CV. Viết thiếu: Workforce planning, Talent development, HR strategy, Bonus management, HR systems improvement, Local business alignment.", "source": "llm", "note": ""}

## /api/validate-cv trên bộ file sai

| File | HTTP | Mã | Giây |
|---|---|---|---|
| abstract_en.docx | 200 | not_cv | 2.3 |
| abstract_en.pdf | 200 | not_cv | 3.1 |
| blank_image.png | 200 | no_text | 6.7 |
| blank_page.pdf | 200 | no_text | 10.2 |
| book_chapter.docx | 200 | not_cv | 2.3 |
| contract_vi.docx | 200 | not_cv | 2.1 |
| invoice_en.docx | 200 | None | 2.1 |
| invoice_en.pdf | 200 | None | 2.5 |
| minutes_en.docx | 200 | not_cv | 2.1 |
| minutes_en.pdf | 200 | not_cv | 2.5 |
| news_vi.docx | 200 | not_cv | 2.2 |
| noise_image.png | 200 | no_text | 4.0 |
| png_renamed.jpg | 200 | bad_signature | 2.1 |
| random_bytes.png | 200 | bad_signature | 2.0 |
| recipe_en.docx | 200 | not_cv | 2.1 |
| recipe_en.pdf | 200 | not_cv | 2.6 |
| truncated.docx | 200 | bad_signature | 2.0 |
| truncated.pdf | 200 | unreadable | 2.0 |
| txt_renamed.docx | 200 | bad_signature | 2.1 |
| txt_renamed.pdf | 200 | bad_signature | 2.1 |
| zip_not_docx.docx | 200 | bad_signature | 2.1 |
