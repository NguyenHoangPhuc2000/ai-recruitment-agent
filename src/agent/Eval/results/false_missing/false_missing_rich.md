# Báo "chưa thấy trong CV" nhầm (có bước so nghĩa bge-m3)

12 CV tổng hợp, 96 cặp kỹ năng JD có trong CV (nhãn theo cách xây dựng, cặp do LLM viết), 120 kỹ năng không có trong CV.

- Báo "chưa thấy" nhầm: **0/96 = 0.0%**
- Báo "đã có" nhầm: **10/120 = 8.3%** (khác nghề 0/60, cùng nghề 10/60); hồ sơ đã parse = công cụ + cả 8 kỹ năng CV có
- Cặp bắt được nhờ: nguyên văn 13, so nghĩa 83

| Kiểu diễn đạt | Số cặp | Báo nhầm "chưa thấy" | Tỉ lệ |
|---|---|---|---|
| verbatim | 8 | 0 | 0% |
| inflect | 16 | 0 | 0% |
| paraphrase | 24 | 0 | 0% |
| abbrev | 8 | 0 | 0% |
| tool | 12 | 0 | 0% |
| vi_verbatim | 4 | 0 | 0% |
| vi_paraphrase | 12 | 0 | 0% |
| crosslang | 12 | 0 | 0% |

| Ngôn ngữ CV | Số cặp | Báo nhầm "chưa thấy" | Tỉ lệ |
|---|---|---|---|
| en | 64 | 0 | 0% |
| vi | 32 | 0 | 0% |

## Cặp bị báo "chưa thấy" nhầm

| CV | Kiểu | Kỹ năng JD | Câu CV |
|---|---|---|---|

## Kỹ năng không có bị báo "đã có"

| CV | Kỹ năng JD | Bằng chứng máy nêu |
|---|---|---|
| en_accountant | Payroll processing (absent_near) | ≈ Invoice processing (0.74) |
| en_marketing | Affiliate marketing (absent_near) | ≈ Email marketing (0.76) |
| en_marketing | Marketing budget management (absent_near) | ≈ Campaign management (0.74) |
| en_maintenance | HVAC repair (absent_near) | ≈ Electrical repair (0.76) |
| en_nurse | Pediatric care (absent_near) | ≈ Patient care (0.75) |
| en_developer | Penetration testing (absent_near) | ≈ Unit testing (0.72) |
| en_sales | Sales training (absent_near) | ≈ Sales forecasting (0.73) |
| vi_ketoan | Lập ngân sách (absent_near) | ≈ Lập báo cáo tài chính (0.84) |
| vi_marketing | Quảng cáo Google Ads (absent_near) | ≈ Facebook Ads (0.76) |
| vi_baotri | Lập trình CNC (absent_near) | ≈ Lập trình PLC (0.79) |
