# Độ đúng metadata job (30 JD gán tay: 15 LinkedIn, 15 VN)

precision = đúng / số job hệ thống trả giá trị; recall = đúng / số job JD có ghi. Nhãn: embeddings/Eval/results/job_metadata/labels_holdout.csv.

## all

| trường | P | R | F1 | đúng | hệ thống trả | JD có ghi |
|---|---|---|---|---|---|---|
| employment_type | 0.80 | 1.00 | 0.89 | 4 | 5 | 4 |
| work_mode | 1.00 | 1.00 | 1.00 | 5 | 5 | 5 |
| years_required | 0.95 | 0.95 | 0.95 | 18 | 19 | 19 |
| education | 0.94 | 0.94 | 0.94 | 16 | 17 | 17 |
| salary | 0.91 | 0.91 | 0.91 | 10 | 11 | 11 |

## intl

| trường | P | R | F1 | đúng | hệ thống trả | JD có ghi |
|---|---|---|---|---|---|---|
| employment_type | 0.75 | 1.00 | 0.86 | 3 | 4 | 3 |
| work_mode | 1.00 | 1.00 | 1.00 | 3 | 3 | 3 |
| years_required | 0.88 | 0.88 | 0.88 | 7 | 8 | 8 |
| education | 0.88 | 0.88 | 0.88 | 7 | 8 | 8 |
| salary | 0.67 | 0.67 | 0.67 | 2 | 3 | 3 |

## vn

| trường | P | R | F1 | đúng | hệ thống trả | JD có ghi |
|---|---|---|---|---|---|---|
| employment_type | 1.00 | 1.00 | 1.00 | 1 | 1 | 1 |
| work_mode | 1.00 | 1.00 | 1.00 | 2 | 2 | 2 |
| years_required | 1.00 | 1.00 | 1.00 | 11 | 11 | 11 |
| education | 1.00 | 1.00 | 1.00 | 9 | 9 | 9 |
| salary | 1.00 | 1.00 | 1.00 | 8 | 8 | 8 |

## Lỗi (pred ≠ gold)

| job_id | title | trường | hệ thống | nhãn |
|---|---|---|---|---|
| 3891090692 | Safety Coordinator | education | None | associate |
| 3901984739 | GIS Engineer | years_required | 5.0 | None |
| 3884992282 | Sr. Manager Solutions Architecture - Generative AI | years_required | None | 5.0 |
| 3884992282 | Sr. Manager Solutions Architecture - Generative AI | salary | {'min': 160800.0, 'max': 160800.0, 'currency': 'USD', 'period': 'year'} | {'min': 160800.0, 'max': 312800.0, 'currency': 'USD', 'period': 'year'} |
| 3902753449 | Operations Manager - Hilton Home2 Suites | employment_type | full-time | None |
| 3902753449 | Operations Manager - Hilton Home2 Suites | education | bachelor | None |
