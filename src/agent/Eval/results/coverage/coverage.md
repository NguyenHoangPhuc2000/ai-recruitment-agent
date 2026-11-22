# Coverage của unit / integration test

52 file trong `src/`. Toàn bộ: **47%** (2889/6194 dòng). Chỉ code chạy trong sản phẩm (agent, embeddings, parsers, security, src/*.py, web): **52%** (2772/5347 dòng).

| Gói | Dòng lệnh | Coverage | Chạy trong sản phẩm |
|---|---|---|---|
| agent | 1799 | 37% | có |
| web | 971 | 56% | có |
| parsers | 964 | 50% | có |
| src/*.py | 601 | 63% | có |
| embeddings | 538 | 52% | có |
| security | 474 | 90% | có |
| crawler | 429 | 27% | không |
| finetune | 418 | 0% | không |

File chạy trong sản phẩm có coverage thấp nhất (> 60 dòng):

| File | Dòng | Coverage |
|---|---|---|
| `src/agent/batch_job_skills.py` | 72 | 0% |
| `src/agent/controller.py` | 129 | 0% |
| `src/agent/feedback.py` | 63 | 0% |
| `src/agent/job_nodes.py` | 244 | 0% |
| `src/agent/workflow.py` | 176 | 0% |
| `src/parsers/cv_ocr/eval_cv_extraction.py` | 125 | 0% |
| `src/parsers/cv_ocr/synth_cvs.py` | 95 | 0% |
| `src/retrieval_service.py` | 71 | 0% |
| `src/web/admin.py` | 337 | 16% |
| `src/parsers/cv_ocr/baselines.py` | 166 | 23% |
