# Semantic Matching Accuracy — CV -> Job (nhãn fit thật)

20 CV. Mỗi cặp (CV, job) có nhãn: hệ thống quyết định phù hợp / không; accuracy = tỉ lệ trùng nhãn người. Ngưỡng / hồi quy học leave-one-CV-out; CI 95% bootstrap theo CV. `all` = mọi cặp có nhãn nằm trong cache vector (676); `agent_top10` = cặp trong top-10 của agent có đủ đặc trưng rerank (200). majority = đoán toàn lớp đa số.

Lưu ý: cặp có nhãn đến từ top-K của các cấu hình tìm kiếm (pooling), không phải cặp ngẫu nhiên -> thiếu cặp "dễ" (job khác hẳn ngành); accuracy trên cặp ngẫu nhiên sẽ cao hơn. Trên `agent_top10` gần 90% cặp đã phù hợp nên ở ngưỡng ≥ 1 mọi bộ phân loại gần như chỉ đoán "phù hợp" (bal. acc ≈ 0,5).

## Phù hợp = nhãn ≥ 1

| bộ phân loại | cặp | n | tỉ lệ phù hợp | majority | **accuracy** | CI | bal. acc | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| cos_bge-m3 | all | 676 | 0.67 | 0.67 | **0.797** | [0.73, 0.86] | 0.732 | 0.859 | 0.818 |
| cos_qwen3-emb | all | 676 | 0.67 | 0.67 | **0.821** | [0.75, 0.88] | 0.770 | 0.873 | 0.880 |
| cos_bge-m3 | agent_top10 | 200 | 0.88 | 0.88 | **0.860** | [0.76, 0.94] | 0.491 | 0.925 | 0.670 |
| lr_agent | agent_top10 | 200 | 0.88 | 0.88 | **0.865** | [0.76, 0.94] | 0.494 | 0.928 | 0.614 |
| lr_agent+ce | agent_top10 | 200 | 0.88 | 0.88 | **0.850** | [0.74, 0.94] | 0.486 | 0.919 | 0.690 |

## Phù hợp = nhãn 2 (strict)

| bộ phân loại | cặp | n | tỉ lệ phù hợp | majority | **accuracy** | CI | bal. acc | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| cos_bge-m3 | all | 676 | 0.31 | 0.69 | **0.675** | [0.61, 0.73] | 0.526 | 0.209 | 0.720 |
| cos_qwen3-emb | all | 676 | 0.31 | 0.69 | **0.686** | [0.63, 0.74] | 0.588 | 0.394 | 0.785 |
| cos_bge-m3 | agent_top10 | 200 | 0.47 | 0.53 | **0.545** | [0.43, 0.66] | 0.539 | 0.462 | 0.611 |
| lr_agent | agent_top10 | 200 | 0.47 | 0.53 | **0.560** | [0.46, 0.67] | 0.556 | 0.506 | 0.645 |
| lr_agent+ce | agent_top10 | 200 | 0.47 | 0.53 | **0.550** | [0.44, 0.66] | 0.546 | 0.494 | 0.628 |
