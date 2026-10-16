# LLM-as-judge: giải thích + tư vấn nghề (cv2job-core)

2 giám khảo LLM (LLM-as-judge): Claude Opus 5.5, Gemini 4. 120/120 mục. Thang 1–3; bia = tỉ lệ mục có thông tin bịa; good = tỉ lệ mục đúng ≥ 2,5 và hữu ích ≥ 2,5 (trung bình người chấm). CI 95% bootstrap theo CV.

| nhiệm vụ | n | đúng | hữu ích | bịa | good |
|---|---|---|---|---|---|
| explain | 100 | 1.19 [1.10; 1.29] | 1.27 [1.19; 1.36] | 0.28 [0.12; 0.44] | 0.00 [0.00; 0.00] |
| career | 20 | 1.20 [1.07; 1.35] | 1.30 [1.15; 1.48] | 0.12 [0.00; 0.28] | 0.00 [0.00; 0.00] |

Đồng thuận Claude Opus 5.5 vs Gemini 4 (120 mục): đúng exact 0.86, κw 0.54; hữu ích exact 0.61, κw 0.16.
