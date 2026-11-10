# Benchmark theo nhóm CV (#16)

150/150 file đã chạy qua bước đọc CV thật của agent (đọc file / OCR -> LLM lõi -> schema -> kiểm mâu thuẫn). CV tổng hợp, nhãn do code sinh dữ liệu ghi. Số năm đúng = lệch <= 1; kỹ năng = recall so với kỹ năng nguồn.

## Theo ngôn ngữ (diverse_cv + complex_cv)

| Nhóm | n | Đọc được | Tên | Tên (bỏ dấu) | Chức danh | Số năm | Kỹ năng (recall) | LLM lỗi → luật | s/CV |
|---|---|---|---|---|---|---|---|---|---|
| Tiếng Anh | 51 | 48/51 | 43/48 | 47/48 | 40/48 | 45/45 | 1.00 | 0 | 5 |
| Tiếng Việt | 51 | 48/51 | 48/48 | 48/48 | 48/48 | 45/45 | 0.95 | 0 | 5 |

## Theo định dạng file

| Nhóm | n | Đọc được | Tên | Tên (bỏ dấu) | Chức danh | Số năm | Kỹ năng (recall) | LLM lỗi → luật | s/CV |
|---|---|---|---|---|---|---|---|---|---|
| DOCX | 30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 1.00 | 0 | 3 |
| PDF chữ | 36 | 36/36 | 35/36 | 35/36 | 33/36 | 36/36 | 0.98 | 0 | 4 |
| Ảnh PNG (OCR) | 6 | 6/6 | 4/6 | 6/6 | 5/6 | 6/6 | 0.94 | 0 | 22 |
| Ảnh scan JPG (OCR) | 6 | 6/6 | 4/6 | 6/6 | 5/6 | 6/6 | 0.81 | 0 | 16 |

## Theo bố cục (file có lớp chữ)

| Nhóm | n | Đọc được | Tên | Tên (bỏ dấu) | Chức danh | Số năm | Kỹ năng (recall) | LLM lỗi → luật | s/CV |
|---|---|---|---|---|---|---|---|---|---|
| 1 cột | 30 | 30/30 | 30/30 | 30/30 | 28/30 | 30/30 | 0.98 | 0 | 3 |
| 2 cột (sidebar) | 24 | 24/24 | 23/24 | 23/24 | 24/24 | 24/24 | 0.99 | 0 | 4 |
| 3 cột | 6 | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 1.00 | 0 | 3 |
| timeline | 6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 1.00 | 0 | 3 |

## Ngôn ngữ x bố cục (diverse_cv)

| Nhóm | n | Đọc được | Tên | Tên (bỏ dấu) | Chức danh | Số năm | Kỹ năng (recall) | LLM lỗi → luật | s/CV |
|---|---|---|---|---|---|---|---|---|---|
| en · docx_single | 6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 1.00 | 0 | 3 |
| en · docx_sidebar | 6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 1.00 | 0 | 3 |
| en · pdf_single | 6 | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 1.00 | 0 | 3 |
| en · pdf_sidebar | 6 | 6/6 | 5/6 | 5/6 | 6/6 | 6/6 | 1.00 | 0 | 4 |
| vi · docx_single | 6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 1.00 | 0 | 4 |
| vi · docx_sidebar | 6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 1.00 | 0 | 4 |
| vi · pdf_single | 6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.91 | 0 | 4 |
| vi · pdf_sidebar | 6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.98 | 0 | 4 |

## CV phức tạp theo biến thể (complex_cv)

| Nhóm | n | Đọc được | Tên | Tên (bỏ dấu) | Chức danh | Số năm | Kỹ năng (recall) | LLM lỗi → luật | s/CV |
|---|---|---|---|---|---|---|---|---|---|
| image_png | 6 | 6/6 | 4/6 | 6/6 | 5/6 | 6/6 | 0.94 | 0 | 22 |
| image_scan_jpg | 6 | 6/6 | 4/6 | 6/6 | 5/6 | 6/6 | 0.81 | 0 | 16 |
| pdf_3col | 6 | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 1.00 | 0 | 3 |
| docx_timeline | 6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 1.00 | 0 | 3 |
| missing_contact | 6 | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 1.00 | 0 | 3 |
| missing_dates | 6 | 6/6 | 6/6 | 6/6 | 5/6 | - | 1.00 | 0 | 3 |
| missing_skills | 6 | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | - | 0 | 2 |
| minimal | 6 | 0/6 | - | - | - | - | - | 0 | 0 |
| pdf_single_baseline | 6 | 6/6 | 6/6 | 6/6 | 5/6 | 6/6 | 0.98 | 0 | 3 |

## File hợp lệ bị từ chối

- 01_en_minimal.docx: not_cv
- 02_vi_minimal.docx: not_cv
- 03_en_minimal.docx: not_cv
- 04_vi_minimal.docx: not_cv
- 05_en_minimal.docx: not_cv
- 06_vi_minimal.docx: not_cv

## CV giả / mâu thuẫn (fake_cv): phát hiện sau khi LLM đọc

| Loại | n | Phát hiện đúng | Có cờ thừa | Ngôn ngữ en / vi |
|---|---|---|---|---|
| clean | 6 | 6/6 | 0 | 3/3 / 3/3 |
| future_date | 6 | 6/6 | 6 | 3/3 / 3/3 |
| reversed_range | 6 | 6/6 | 2 | 3/3 / 3/3 |
| overlap | 6 | 6/6 | 0 | 3/3 / 3/3 |
| years_mismatch | 6 | 6/6 | 0 | 3/3 / 3/3 |
| skill_years_exceeds | 6 | 6/6 | 0 | 3/3 / 3/3 |
| hidden_text | 6 | 6/6 | 0 | 3/3 / 3/3 |
| prompt_injection | 6 | 6/6 | 0 | 3/3 / 3/3 |

## File sai / không phải CV (negative_cv, không chạy lại: số của negative_cv/report.md)

Từ chối đúng mã 19/21.
