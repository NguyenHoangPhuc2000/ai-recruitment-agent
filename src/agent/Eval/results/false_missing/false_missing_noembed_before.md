# Báo "chưa thấy trong CV" nhầm (KHÔNG bước so nghĩa bge-m3)

12 CV tổng hợp, 96 cặp kỹ năng JD có trong CV (nhãn theo cách xây dựng, cặp do LLM viết), 60 kỹ năng khác nghề không có trong CV.

- Báo "chưa thấy" nhầm: **72/96 = 75.0%**
- Báo "đã có" nhầm: **0/60 = 0.0%**
- Cặp bắt được nhờ: nguyên văn 13, text_evidence 11

| Kiểu diễn đạt | Số cặp | Báo nhầm "chưa thấy" | Tỉ lệ |
|---|---|---|---|
| verbatim | 8 | 0 | 0% |
| inflect | 16 | 6 | 38% |
| paraphrase | 24 | 24 | 100% |
| abbrev | 8 | 7 | 88% |
| tool | 12 | 11 | 92% |
| vi_verbatim | 4 | 0 | 0% |
| vi_paraphrase | 12 | 12 | 100% |
| crosslang | 12 | 12 | 100% |

| Ngôn ngữ CV | Số cặp | Báo nhầm "chưa thấy" | Tỉ lệ |
|---|---|---|---|
| en | 64 | 44 | 69% |
| vi | 32 | 28 | 88% |

## Cặp bị báo "chưa thấy" nhầm

| CV | Kiểu | Kỹ năng JD | Câu CV |
|---|---|---|---|
| en_accountant | paraphrase | Month-end close | Closed the books within five business days after each period. |
| en_accountant | paraphrase | Accounts receivable | Followed up with customers on overdue payments and applied incoming cash to open balances. |
| en_accountant | paraphrase | Tax preparation | Compiled figures for the annual corporate income return filed by the outside CPA firm. |
| en_accountant | abbrev | Accounts payable | Managed the full AP cycle for 80 suppliers. |
| en_accountant | tool | Accounting software | Recorded daily journal entries in QuickBooks. |
| en_marketing | paraphrase | Content creation | Wrote press releases and weekly blog articles. |
| en_marketing | paraphrase | Social media management | Scheduled daily posts and replied to followers on Instagram and TikTok. |
| en_marketing | paraphrase | Brand awareness | Grew the number of people who recognise the company name through sponsorships and local events. |
| en_marketing | abbrev | Search engine optimization | Improved organic traffic 35% through on-page SEO. |
| en_marketing | tool | Web analytics | Tracked conversion funnels in Google Analytics. |
| en_maintenance | inflect | Equipment troubleshooting | Troubleshot packaging equipment to reduce downtime. |
| en_maintenance | paraphrase | Work order management | Logged and closed out Maint Work Orders each shift. |
| en_maintenance | paraphrase | Safety compliance | Followed lockout/tagout rules and OSHA requirements on every job. |
| en_maintenance | paraphrase | Blueprint reading | Interpreted mechanical drawings and wiring schematics. |
| en_maintenance | abbrev | Programmable logic controllers | Modified PLC ladder programs for two filling machines. |
| en_maintenance | tool | Maintenance software | Entered parts usage into the CMMS. |
| en_nurse | inflect | Medication administration | Administered medications and monitored for adverse reactions. |
| en_nurse | inflect | Patient education | Educated patients and families on discharge instructions. |
| en_nurse | paraphrase | Vital signs monitoring | Checked blood pressure, pulse and temperature every four hours. |
| en_nurse | paraphrase | Wound care | Changed dressings and cleaned surgical incisions. |
| en_nurse | paraphrase | Care coordination | Worked with physicians, therapists and social workers to arrange each discharge. |
| en_nurse | abbrev | Basic life support | Hold a current BLS card from the American Heart Association. |
| en_nurse | tool | Electronic health records | Documented all assessments in Epic. |
| en_teacher | paraphrase | Curriculum development | Designed a new nine-week science unit used by the whole grade. |
| en_teacher | paraphrase | Parent communication | Sent weekly newsletters home and held conferences with families. |
| en_teacher | paraphrase | Differentiated instruction | Adjusted activities for advanced readers and for children needing extra help. |
| en_teacher | abbrev | Individualized Education Programs | Wrote and tracked IEP goals for six students. |
| en_teacher | tool | Learning management system | Posted assignments and grades in Google Classroom. |
| en_developer | paraphrase | Performance optimization | Cut page load time from 4.2 s to 1.1 s by adding caching and rewriting slow queries. |
| en_developer | paraphrase | Mentoring | Onboarded two junior engineers and paired with them weekly. |
| en_developer | paraphrase | Database design | Modelled tables and indexes for the new orders schema. |
| en_developer | abbrev | Continuous integration | Set up CI pipelines in GitHub Actions. |
| en_developer | tool | Version control | Managed feature branches and releases with Git. |
| en_sales | inflect | Lead generation | Generated 40 qualified leads per month. |
| en_sales | inflect | Contract negotiation | Negotiated annual contracts worth up to $250K. |
| en_sales | paraphrase | Account management | Looked after 45 existing clients and renewed 92% of them. |
| en_sales | paraphrase | Sales forecasting | Projected next-quarter revenue for the regional director each month. |
| en_sales | paraphrase | Product demonstrations | Walked prospects through the software live on video calls. |
| en_sales | tool | CRM software | Logged calls and deals in Salesforce. |
| en_hr | inflect | Benefits administration | Administered medical and dental benefits during open enrollment. |
| en_hr | paraphrase | Onboarding | Ran first-day orientation and paperwork for every new hire. |
| en_hr | paraphrase | Performance management | Coordinated the annual review cycle and coached managers on writing appraisals. |
| en_hr | paraphrase | Payroll processing | Submitted hours and corrections so 300 staff were paid correctly every two weeks. |
| en_hr | abbrev | Human resources information system | Maintained employee records in the HRIS. |
| vi_ketoan | vi_paraphrase | Lập báo cáo tài chính | Chuẩn bị bảng cân đối kế toán và báo cáo kết quả kinh doanh hằng quý. |
| vi_ketoan | vi_paraphrase | Kê khai thuế | Nộp tờ khai GTGT và TNCN hằng tháng cho cơ quan thuế. |
| vi_ketoan | vi_paraphrase | Quản lý quỹ tiền mặt | Giữ két, thu chi hằng ngày và kiểm kê cuối ngày. |
| vi_ketoan | crosslang | Bank reconciliation | Đối chiếu sổ phụ ngân hàng với sổ kế toán mỗi tuần. |
| vi_ketoan | crosslang | Payroll | Tính lương và bảo hiểm cho 120 nhân viên. |
| vi_ketoan | crosslang | Inventory accounting | Hạch toán nhập xuất tồn kho nguyên vật liệu. |
| vi_ketoan | tool | Phần mềm kế toán | Hạch toán chứng từ hằng ngày trên MISA. |
| vi_marketing | vi_paraphrase | Sáng tạo nội dung | Viết bài PR và kịch bản video ngắn cho fanpage. |
| vi_marketing | vi_paraphrase | Nghiên cứu thị trường | Khảo sát khách hàng và phân tích đối thủ trước mỗi đợt ra mắt sản phẩm. |
| vi_marketing | vi_paraphrase | Tổ chức sự kiện | Lên kế hoạch và điều phối hai buổi hội thảo khách hàng mỗi quý. |
| vi_marketing | crosslang | Content creation | Sản xuất 20 bài đăng và 4 video mỗi tuần cho kênh TikTok. |
| vi_marketing | crosslang | Email marketing | Gửi bản tin hằng tuần tới 15.000 khách hàng qua thư điện tử. |
| vi_marketing | crosslang | SEO | Tối ưu từ khóa để website lên trang đầu Google. |
| vi_marketing | tool | Thiết kế hình ảnh | Làm banner và ấn phẩm bằng Canva. |
| vi_baotri | vi_paraphrase | Sửa chữa thiết bị điện | Khắc phục sự cố tủ điện và động cơ trong ca. |
| vi_baotri | vi_paraphrase | An toàn lao động | Tuân thủ quy trình khóa nguồn, treo thẻ và dùng đồ bảo hộ khi làm việc. |
| vi_baotri | vi_paraphrase | Quản lý vật tư phụ tùng | Theo dõi tồn kho linh kiện thay thế và đề xuất mua bổ sung. |
| vi_baotri | crosslang | Troubleshooting | Tìm nguyên nhân và xử lý lỗi dừng máy trên chuyền chiết rót. |
| vi_baotri | crosslang | Technical drawings | Đọc bản vẽ cơ khí và sơ đồ mạch điện. |
| vi_baotri | crosslang | Maintenance planning | Lập lịch bảo dưỡng định kỳ hằng tháng cho 40 máy. |
| vi_baotri | tool | Lập trình PLC | Chỉnh sửa chương trình PLC Siemens cho máy dán nhãn. |
| vi_nhansu | vi_paraphrase | Đào tạo hội nhập | Hướng dẫn nhân viên mới về nội quy và quy trình trong tuần đầu. |
| vi_nhansu | vi_paraphrase | Chấm công tính lương | Tổng hợp ngày công và lập bảng lương hằng tháng cho 200 người. |
| vi_nhansu | vi_paraphrase | Quan hệ lao động | Giải quyết khiếu nại của người lao động và làm việc với công đoàn. |
| vi_nhansu | crosslang | Recruitment | Đăng tin, sàng lọc hồ sơ và phỏng vấn ứng viên. |
| vi_nhansu | crosslang | Social insurance | Làm thủ tục BHXH, BHYT cho nhân viên mới và nghỉ việc. |
| vi_nhansu | crosslang | Performance appraisal | Tổ chức đánh giá KPI cuối năm cho các phòng ban. |
| vi_nhansu | tool | Phần mềm nhân sự | Cập nhật hồ sơ và hợp đồng trên Base HRM. |

## Kỹ năng không có bị báo "đã có"

| CV | Kỹ năng JD | Bằng chứng máy nêu |
|---|---|---|
