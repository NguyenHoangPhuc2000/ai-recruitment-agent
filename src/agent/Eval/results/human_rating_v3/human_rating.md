# LLM-as-judge: giải thích + tư vấn nghề (cv2job-core)

2 giám khảo LLM (LLM-as-judge): Claude Opus 5.5, Gemini 4. 120/120 mục. Thang 1–3; bia = tỉ lệ mục có thông tin bịa; good = tỉ lệ mục đúng ≥ 2,5 và hữu ích ≥ 2,5 (trung bình người chấm). CI 95% bootstrap theo CV.

| nhiệm vụ | n | đúng | hữu ích | bịa | good |
|---|---|---|---|---|---|
| explain | 100 | 1.72 [1.61; 1.82] | 1.72 [1.60; 1.82] | 0.09 [0.02; 0.17] | 0.09 [0.05; 0.13] |
| career | 20 | 1.38 [1.18; 1.60] | 1.40 [1.25; 1.55] | 0.03 [0.00; 0.07] | 0.05 [0.00; 0.15] |

Đồng thuận Claude Opus 5.5 vs Gemini 4 (120 mục): đúng exact 0.53, κw 0.34; hữu ích exact 0.23, κw 0.14.
