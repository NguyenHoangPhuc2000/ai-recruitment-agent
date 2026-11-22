# Phân tích keyword JD và CV

JD: 200 job (cv2job-core v2). CV: 24 CV parse. Phân loại bằng luật, khớp bằng chuỗi: xem docstring `report_keywords.py`.

## Số keyword mỗi văn bản

| | n | trung bình | trung vị | min | max |
|---|---|---|---|---|---|
| JD | 200 | 10.84 | 11.0 | 4 | 12 |
| CV | 24 | 14.96 | 10.5 | 0 | 56 |

## Phân loại keyword

| | education | certification | soft_skill | tool_tech | domain_skill |
|---|---|---|---|---|---|
| JD | 2.2% | 1.2% | 13.0% | 10.3% | 73.3% |
| CV | 0.0% | 4.2% | 9.5% | 10.3% | 76.0% |

## Keyword hay gặp

JD: customer service (35), team collaboration (24), bachelor degree (17), microsoft excel (17), team leadership (17), financial reporting (16), regulatory compliance (15), problem solving (14), attention to detail (13), financial analysis (12)

CV: sales (4), excel (4), microsoft office (4), time management (4), accounting (3), powerpoint (3), haccp certified (3), lean manufacturing certified (3), six sigma certified champion (3), project management (3)

## Coverage: tỉ lệ kỹ năng JD có trong CV (98 cặp đã gán nhãn)

| nhãn fit | n cặp | strict | relaxed |
|---|---|---|---|
| 0 (không hợp) | 12 | 0.07 | 0.465 |
| 1 (hợp một phần) | 41 | 0.106 | 0.532 |
| 2 (hợp) | 45 | 0.16 | 0.627 |

Coverage tăng đều theo nhãn fit (relaxed). Nhãn chỉ có vài cặp mỗi nhóm nên đọc như xu hướng, không như kết luận thống kê.
