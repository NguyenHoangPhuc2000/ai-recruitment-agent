# Độ đồng thuận nhãn fit CV -> Job (99/99 cặp, phân tầng theo nhãn)

Nhãn gốc vs **Khánh**. Người gán thứ 2 là LLM thì đây là độ khớp người–LLM, không phải κ giữa người.

| chỉ số | giá trị | CI 95% | mức (Landis & Koch) |
|---|---|---|---|
| tỉ lệ trùng | 0.737 | [0.646; 0.818] |  |
| Cohen's κ | 0.606 | [0.466; 0.729] | khá cao |
| κ trọng số bậc hai | 0.809 | [0.726; 0.874] | rất cao |
| κ nhị phân (≥ 1) | 0.780 | [0.635; 0.904] | khá cao |

## Ma trận nhầm lẫn (hàng: nhãn gốc, cột: Khánh)

| | 0 | 1 | 2 |
|---|---|---|---|
| **0** | 24 | 9 | 0 |
| **1** | 0 | 18 | 15 |
| **2** | 0 | 2 | 31 |
