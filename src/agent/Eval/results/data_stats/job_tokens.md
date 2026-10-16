# Token corpus job (bge-m3) — 69,052 job trong Qdrant "jobs"

| chỉ số | giá trị |
|---|---|
| tổng token (toàn văn) | 57,326,232 |
| token thực sự nhúng (cắt ở 1024) | 49,883,119 |
| trung bình / trung vị | 830.2 / 760 |
| p95 / p99 / max | 1652 / 2169 / 5,655 |
| > 1024 token (bị cắt) | 29.2% |
| > 512 token | 73.1% |
| > 8.192 token (giới hạn bge-m3) | 0.00% |
| ước tính nhúng lại toàn bộ (GPU RTX 3050, ~69 ms/job dense + sparse) | ~79.4 phút |

## Theo nguồn

| nguồn | job | token TB | p95 | bị cắt |
|---|---|---|---|---|
| itviec | 664 | 877.7 | 1544 | 28.3% |
| linkedin | 64,743 | 841.4 | 1666 | 30.3% |
| vietnamworks | 3,645 | 621.6 | 1234 | 10.1% |

![token](7_job_token_hist.png)
