# Skill Extraction P / R / F1 — kỹ năng JOB (40 JD thật, nhãn gold)

40 JD (20 LinkedIn + 20 VN), 359 mục gold. Đầu ra = `extract_job_skills` + `normalize_skills` như agent. exact: trùng sau chuẩn hoá; soft: exact hoặc cosine bge-m3 ≥ 0.72. Khớp 1-1. F1 micro (cộng dồn), macro = trung bình F1 từng JD; CI 95% bootstrap theo JD. Model trả tối đa 12 mục -> R trần 0.972.

| model | khớp | tập | n JD | P | R | **F1** | CI F1 | macro F1 |
|---|---|---|---|---|---|---|---|---|
| cv2job-core | exact | all | 40 | 0.300 | 0.354 | **0.325** | [0.26, 0.38] | 0.317 |
| cv2job-core | exact | linkedin | 20 | 0.302 | 0.400 | **0.344** |  | 0.338 |
| cv2job-core | exact | vn | 20 | 0.299 | 0.317 | **0.307** |  | 0.296 |
| cv2job-core | soft | all | 40 | 0.487 | 0.574 | **0.527** | [0.47, 0.58] | 0.523 |
| cv2job-core | soft | linkedin | 20 | 0.495 | 0.656 | **0.565** |  | 0.564 |
| cv2job-core | soft | vn | 20 | 0.479 | 0.508 | **0.493** |  | 0.482 |
| qwen2.5:3b | exact | all | 40 | 0.221 | 0.184 | **0.201** | [0.14, 0.27] | 0.204 |
| qwen2.5:3b | exact | linkedin | 20 | 0.261 | 0.219 | **0.238** |  | 0.227 |
| qwen2.5:3b | exact | vn | 20 | 0.189 | 0.156 | **0.171** |  | 0.180 |
| qwen2.5:3b | soft | all | 40 | 0.523 | 0.435 | **0.475** | [0.41, 0.53] | 0.459 |
| qwen2.5:3b | soft | linkedin | 20 | 0.507 | 0.425 | **0.463** |  | 0.431 |
| qwen2.5:3b | soft | vn | 20 | 0.537 | 0.442 | **0.485** |  | 0.486 |
| qwen3:4b | exact | all | 40 | 0.325 | 0.418 | **0.365** | [0.31, 0.42] | 0.347 |
| qwen3:4b | exact | linkedin | 20 | 0.319 | 0.475 | **0.382** |  | 0.371 |
| qwen3:4b | exact | vn | 20 | 0.330 | 0.372 | **0.350** |  | 0.323 |
| qwen3:4b | soft | all | 40 | 0.513 | 0.660 | **0.577** | [0.52, 0.64] | 0.565 |
| qwen3:4b | soft | linkedin | 20 | 0.479 | 0.713 | **0.573** |  | 0.562 |
| qwen3:4b | soft | vn | 20 | 0.549 | 0.618 | **0.582** |  | 0.568 |
