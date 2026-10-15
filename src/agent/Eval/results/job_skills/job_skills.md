# Skill Extraction P / R / F1 — kỹ năng JOB (40 JD thật, nhãn gold)

40 JD (20 LinkedIn + 20 VN), 359 mục gold. Đầu ra = `extract_job_skills` + `normalize_skills` như agent. exact: trùng sau chuẩn hoá; soft: exact hoặc cosine bge-m3 ≥ 0.72. Khớp 1-1. F1 micro (cộng dồn), macro = trung bình F1 từng JD; CI 95% bootstrap theo JD. Model trả tối đa 12 mục -> R trần 0.972.

| model | khớp | tập | n JD | P | R | **F1** | CI F1 | macro F1 |
|---|---|---|---|---|---|---|---|---|
| cv2job-core | exact | all | 40 | 0.311 | 0.354 | **0.331** | [0.27, 0.39] | 0.319 |
| cv2job-core | exact | linkedin | 20 | 0.309 | 0.400 | **0.349** |  | 0.341 |
| cv2job-core | exact | vn | 20 | 0.313 | 0.317 | **0.315** |  | 0.298 |
| cv2job-core | soft | all | 40 | 0.505 | 0.574 | **0.537** | [0.48, 0.58] | 0.533 |
| cv2job-core | soft | linkedin | 20 | 0.507 | 0.656 | **0.572** |  | 0.572 |
| cv2job-core | soft | vn | 20 | 0.502 | 0.508 | **0.505** |  | 0.494 |
| qwen2.5:3b | exact | all | 40 | 0.224 | 0.184 | **0.202** | [0.14, 0.27] | 0.207 |
| qwen2.5:3b | exact | linkedin | 20 | 0.263 | 0.219 | **0.239** |  | 0.229 |
| qwen2.5:3b | exact | vn | 20 | 0.191 | 0.156 | **0.172** |  | 0.185 |
| qwen2.5:3b | soft | all | 40 | 0.529 | 0.435 | **0.477** | [0.41, 0.54] | 0.462 |
| qwen2.5:3b | soft | linkedin | 20 | 0.511 | 0.425 | **0.464** |  | 0.433 |
| qwen2.5:3b | soft | vn | 20 | 0.543 | 0.442 | **0.488** |  | 0.491 |
| qwen3:4b | exact | all | 40 | 0.327 | 0.418 | **0.367** | [0.31, 0.42] | 0.348 |
| qwen3:4b | exact | linkedin | 20 | 0.322 | 0.475 | **0.384** |  | 0.372 |
| qwen3:4b | exact | vn | 20 | 0.332 | 0.372 | **0.351** |  | 0.324 |
| qwen3:4b | soft | all | 40 | 0.516 | 0.660 | **0.579** | [0.52, 0.64] | 0.567 |
| qwen3:4b | soft | linkedin | 20 | 0.483 | 0.713 | **0.576** |  | 0.564 |
| qwen3:4b | soft | vn | 20 | 0.552 | 0.618 | **0.583** |  | 0.569 |
