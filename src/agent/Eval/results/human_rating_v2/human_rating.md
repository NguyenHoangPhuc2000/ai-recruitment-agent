# LLM-as-judge: giải thích + tư vấn nghề (cv2job-core)

2 giám khảo LLM (LLM-as-judge): Claude Opus 5.5, Gemini 4. 120/120 mục. Thang 1–3; bia = tỉ lệ mục có thông tin bịa; good = tỉ lệ mục đúng ≥ 2,5 và hữu ích ≥ 2,5 (trung bình người chấm). CI 95% bootstrap theo CV.

| nhiệm vụ | n | đúng | hữu ích | bịa | good |
|---|---|---|---|---|---|
| explain | 100 | 1.61 [1.52; 1.70] | 1.66 [1.55; 1.76] | 0.18 [0.07; 0.32] | 0.05 [0.02; 0.09] |
| career | 20 | 1.45 [1.23; 1.68] | 1.40 [1.25; 1.57] | 0.10 [0.00; 0.23] | 0.05 [0.00; 0.15] |

Đồng thuận Claude Opus 5.5 vs Gemini 4 (120 mục): đúng exact 0.55, κw 0.33; hữu ích exact 0.24, κw 0.18.
