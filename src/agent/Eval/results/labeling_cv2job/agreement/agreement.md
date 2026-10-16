# Độ đồng thuận nhãn fit CV -> Job (99/99 cặp, phân tầng theo nhãn)

Nhãn gốc vs **LLM (không rõ model)**. Người gán thứ 2 là LLM thì đây là độ khớp người–LLM, không phải κ giữa người.

| chỉ số | giá trị | CI 95% | mức (Landis & Koch) |
|---|---|---|---|
| tỉ lệ trùng | 0.737 | [0.646; 0.828] |  |
| Cohen's κ | 0.606 | [0.465; 0.740] | khá cao |
| κ trọng số bậc hai | 0.779 | [0.674; 0.863] | khá cao |
| κ nhị phân (≥ 1) | 0.806 | [0.667; 0.926] | rất cao |

## Ma trận nhầm lẫn (hàng: nhãn gốc, cột: LLM (không rõ model))

| | 0 | 1 | 2 |
|---|---|---|---|
| **0** | 25 | 7 | 1 |
| **1** | 0 | 21 | 12 |
| **2** | 0 | 6 | 27 |
