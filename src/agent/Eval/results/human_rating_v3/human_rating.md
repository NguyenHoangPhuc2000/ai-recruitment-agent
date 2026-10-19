# LLM-as-judge: giải thích + tư vấn nghề (cv2job-core)

1 giám khảo LLM (LLM-as-judge): Claude Opus 5.5. 120/120 mục. Thang 1–3; bia = tỉ lệ mục có thông tin bịa; good = tỉ lệ mục đúng ≥ 2,5 và hữu ích ≥ 2,5 (trung bình người chấm). CI 95% bootstrap theo CV.

| nhiệm vụ | n | đúng | hữu ích | bịa | good |
|---|---|---|---|---|---|
| explain | 100 | 1.48 [1.38; 1.58] | 1.22 [1.14; 1.31] | 0.14 [0.02; 0.29] | 0.01 [0.00; 0.03] |
| career | 20 | 1.25 [1.10; 1.45] | 1.05 [1.00; 1.15] | 0.05 [0.00; 0.15] | 0.00 [0.00; 0.00] |
