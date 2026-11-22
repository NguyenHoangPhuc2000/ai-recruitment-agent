# Thử cross-encoder chấm (kỹ năng JD, dòng CV)

BAAI/bge-reranker-v2-m3, CPU. 55 cặp có trong CV đang bị báo "chưa thấy", 60 kỹ năng không có. 1265 cặp chấm trong 191.3 s (15.9 s/CV).

- AUC tách "có" khỏi "không có": **0.933**
- Dòng điểm cao nhất đúng là dòng chứng minh: 64% số cặp "có"

| Cho phép báo "đã có" nhầm tối đa | Ngưỡng | Cứu được | Báo "đã có" nhầm |
|---|---|---|---|
| 1/60 | 0.31 | 16/55 | 1 |
| 3/60 | 0.039 | 38/55 | 3 |
| 6/60 | 0.01 | 46/55 | 5 |

| Kiểu | Số | Trung vị điểm |
|---|---|---|
| paraphrase | 24 | 0.046 |
| tool | 8 | 0.103 |
| absent | 60 | 0.0 |
| vi_paraphrase | 12 | 0.31 |
| crosslang | 11 | 0.148 |

## Kỹ năng KHÔNG có được điểm cao nhất

| Điểm | CV | Kỹ năng | Dòng CV |
|---|---|---|---|
| 0.913 | vi_nhansu | Nursing | Nhân viên nhân sự |
| 0.282 | vi_baotri | Tuyển dụng | Kỹ sư Cơ điện tử |
| 0.07 | vi_nhansu | Kế toán thuế | Nhân viên nhân sự |
| 0.038 | en_hr | Patient care | Administered medical and dental benefits during open enrollment. |
| 0.019 | vi_marketing | Soạn giáo án | Cử nhân Quản trị kinh doanh |
| 0.009 | en_teacher | Search engine optimization | Skills: Google Classroom, Smartboard |
| 0.008 | vi_ketoan | Lập trình Python | Kế toán tổng hợp |
| 0.006 | vi_ketoan | Chăm sóc bệnh nhân | Giữ két, thu chi hằng ngày và kiểm kê cuối ngày. |
| 0.006 | vi_baotri | Kế toán tổng hợp | Theo dõi tồn kho linh kiện thay thế và đề xuất mua bổ sung. |
| 0.006 | vi_nhansu | Lập trình PLC | Tổ chức đánh giá KPI cuối năm cho các phòng ban. |

## Cặp CÓ được điểm thấp nhất

| Điểm | Kiểu | Kỹ năng | Dòng chứng minh |
|---|---|---|---|
| 0.0 | paraphrase | Blueprint reading | Interpreted mechanical drawings and wiring schematics. |
| 0.002 | paraphrase | Care coordination | Worked with physicians, therapists and social workers to arrange each discharge. |
| 0.002 | paraphrase | Product demonstrations | Walked prospects through the software live on video calls. |
| 0.002 | crosslang | Content creation | Sản xuất 20 bài đăng và 4 video mỗi tuần cho kênh TikTok. |
| 0.004 | paraphrase | Database design | Modelled tables and indexes for the new orders schema. |
| 0.006 | paraphrase | Content creation | Wrote press releases and weekly blog articles. |
| 0.007 | paraphrase | Mentoring | Onboarded two junior engineers and paired with them weekly. |
| 0.007 | paraphrase | Payroll processing | Submitted hours and corrections so 300 staff were paid correctly every two weeks. |
| 0.008 | vi_paraphrase | Sáng tạo nội dung | Viết bài PR và kịch bản video ngắn cho fanpage. |
| 0.01 | paraphrase | Curriculum development | Designed a new nine-week science unit used by the whole grade. |
| 0.012 | crosslang | Troubleshooting | Tìm nguyên nhân và xử lý lỗi dừng máy trên chuyền chiết rót. |
| 0.013 | paraphrase | Performance management | Coordinated the annual review cycle and coached managers on writing appraisals. |
| 0.015 | tool | Version control | Managed feature branches and releases with Git. |
| 0.018 | tool | Learning management system | Posted assignments and grades in Google Classroom. |
| 0.022 | paraphrase | Account management | Looked after 45 existing clients and renewed 92% of them. |
