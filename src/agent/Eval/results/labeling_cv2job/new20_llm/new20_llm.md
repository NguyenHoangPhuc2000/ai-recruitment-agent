# Nhãn fit mở rộng: 20 CV mới, LLM chấm (LLM-as-judge)

19 CV thật Resume.csv (1 CV / ngành, không trùng 20 CV có nhãn người), 324 cặp CV-việc từ pool top-5 của 4 cấu hình. Nhãn 0/1/2 do LLM (Claude) chấm; 274 cặp chấm mù, 50 cặp (việc chỉ có trong top-5 của agent ở lô market=all) chấm sau và KHÔNG mù. Phân bố: 0 = 83, 1 = 127, 2 = 114. KHÔNG phải nhãn người; không trộn vào bảng chính. Quy ước của người chấm: CV đều là CV người Mỹ nên việc đặt tại Việt Nam tối đa 1, tin đăng bằng tiếng Việt 0.

## Ngưỡng phù hợp: nhãn >= 1

| Cấu hình | P@5 | MRR | nDCG@5 |
|---|---|---|---|
| B1 keyword | 0.821 | 0.912 | 0.552 |
| B2 bge-m3 dense | 0.863 | 0.87 | 0.659 |
| V1 hybrid | 0.874 | 0.886 | 0.659 |
| V3 agent (đa yếu tố), mọi thị trường | 0.916 | 0.974 | 0.749 |
| V3 agent, chỉ thị trường VN (không so trực tiếp) | 0.474 | 0.737 | 0.198 |

## Ngưỡng phù hợp: nhãn >= 2

| Cấu hình | P@5 | MRR | nDCG@5 |
|---|---|---|---|
| B1 keyword | 0.379 | 0.532 | 0.552 |
| B2 bge-m3 dense | 0.537 | 0.64 | 0.659 |
| V1 hybrid | 0.526 | 0.667 | 0.659 |
| V3 agent (đa yếu tố), mọi thị trường | 0.589 | 0.784 | 0.749 |
| V3 agent, chỉ thị trường VN (không so trực tiếp) | 0.011 | 0.053 | 0.198 |
