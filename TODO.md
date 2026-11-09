# TODO – đối chiếu với bảng phân công (kiểm tra 2026-11-07, chốt 2026-11-09)

Ký hiệu: ✅ xong · 🟡 làm dở · ❌ chưa làm. Khả thi: dễ (≤1 ngày) / vừa (2–3 ngày) / khó. Gấp: 🔥 làm trước · ⏳ sau · 💤 bỏ qua được.

## A. Backend, AI Methodology & Intelligent Features

| # | Hạng mục | Trạng thái | Đã có (bằng chứng) | Còn thiếu | Khả thi | Gấp |
|---|---|---|---|---|---|---|
| 1 | Session Management | ✅ API (2026-11-07: `web/sessions.py`, `/api/sessions`, `session_id` ở /api/runs + /api/batches, `tests/test_sessions.py`, `docs/SESSIONS.md`); 2026-11-09: xếp hạng CV theo JD của phiên (`/api/sessions/{id}/ranking`, điểm = số kỹ năng JD thấy trong CV) + trang `/sessions` (tự xếp hạng khi có JD, tự làm mới khi CV chạy); chưa chạy xếp hạng với CV thật trên máy này (thiếu RAM), chưa sửa/xoá phiên | (cũ:) 🟡 | `src/web/runs.py`: mỗi CV = 1 run_id, lưu `logs/web_runs/<id>.json`, có batch (`/api/batches`), xem lại bằng id | Sửa/xoá phiên; chạy thật với CV thật (máy hiện tại thiếu RAM); các điểm P2/P3 của đánh giá giao diện (tên kỹ năng chỉ có trong tooltip, nhãn trạng thái CV, số thứ hạng khi hòa điểm) | vừa | ⏳ |
| 2 | CV/JD Pydantic Schema + Validation | ✅ CV (2026-11-07: `parsers/cv_schema.py`, nối vào `parse_cv_node`); ✅ JD (2026-11-09: `parsers/jd_schema.py` `JDProfile` + `validate_jd_fields`, nối vào `jd_parser._validate_shape` / fallback và `jd_parsing_node` → `jd_issues` trong state + log; test `tests/test_jd_schema.py`). Chưa: JD từ HR trong phiên đi qua `extract_job_skills` (chưa qua schema), `state.parsed_jd` vẫn kiểu `Dict` (không phải TypedDict) | (cũ:) 🟡 | Pydantic chỉ cho request body (`main.py`: ProfileEdits, NewJob…); `clean_edits()` chuẩn hoá chỉnh sửa | JD của phiên chưa qua schema; `state.parsed_jd` kiểu `Dict`; JD tiếng Việt vẫn lọt "2 năm kinh nghiệm" vào danh sách kỹ năng | dễ | 🔥 (nền cho #4, #9, #5) |
| 3 | Keyword Extraction Analysis | ✅ (2026-11-07: `src/agent/Eval/report_keywords.py` → `results/keywords/keywords.md`: 200 JD, 24 CV, phân loại theo luật, coverage trên 98 cặp có nhãn) | (cũ:) 🟡 | matched/missing skills theo job (`nodes.py`, `explain.py`), eval job_skills, `job_tokens.md` | Chưa có báo cáo gộp: số keyword JD/CV, phân loại (hard/soft/tool…), coverage trung bình | dễ (script đọc kết quả có sẵn) | ⏳ |
| 4 | CV Inconsistency Detection | ✅ rule-based (2026-11-07: `parsers/cv_consistency.py`, 5 luật, `tests/test_cv_consistency.py`); 2026-11-09: báo cáo tổng hợp `src/parsers/Eval/results/inconsistency.md` (`python -m parsers.Eval.inconsistency_report`: recall/precision theo luật trên fake_cv + fake_cv_llm, tỉ lệ cờ trên demo_cvs/diverse_cv/Resume.csv 300 CV) + hiện chi tiết cờ trên trang kiểm tra hồ sơ và trang kết quả; sửa luật overlap (khoảng ghi hai lần, khoảng tóm tắt cả sự nghiệp) và năm quá xa, Resume.csv bị gắn cờ 103 → 64/300. Còn: 64/300 CV thật vẫn bị cờ (chủ yếu overlap mức thấp, chưa có người xem xác nhận cờ đúng hay nhầm); chưa xem trên CV thật chạy qua agent (máy thiếu RAM) | (cũ:) 🟡→❌ | `security/cv_guard.py` chỉ chống **thao túng** (chữ ẩn, nhồi từ khoá, prompt injection, zero-width). `parsers/experience.py` có `work_intervals`/`merged_years` dùng lại được | Người có chuyên môn xem 64/300 CV thật còn bị gắn cờ; chưa thử trên CV thật qua agent | vừa (rule-based trên `work_intervals`) | 🔥 |
| 5 | Chatbot (HR hỏi AI Agent) | ✅ (2026-11-07: `agent/chat.py`, `POST /api/runs/{id}/chat[/stream]`, ô chat 'Hỏi về kết quả' trên trang kết quả, `tests/test_chat.py`; hỏi theo dữ kiện của MỘT lượt, 2026-11-09: chat cấp phiên (`POST /api/sessions/{id}/chat[/stream]`, ô 'Hỏi về phiên này' trên `/sessions`: hỏi xuyên các CV đã xong của phiên theo JD, thứ hạng 'hợp nhất' trả thẳng từ dữ kiện; chưa thử với mô hình thật vì máy thiếu RAM); model 3B có thể lệch dữ kiện, chưa kiểm câu trả lời bằng code) | (cũ:) ❌ | Chỉ có explain/career-advice stream SSE (`/api/runs/{id}/…/stream`), `llm_client.py` | Kiểm câu trả lời tự do bằng code; thử với mô hình thật | vừa (tái dùng SSE + run JSON, không cần RAG mới) | 🔥 (deliverable thấy được) |
| 6 | Matching Methodology doc | ✅ (2026-11-07: `docs/METHODOLOGY.md`; `*.md` bị gitignore nên cần `git add -f`) | (cũ:) 🟡 | Hybrid/RRF (`embeddings/fusion.py`), BM25 (`sparse_search.py`), rerank (`agent/rerank.py`), multi-factor, ablation, tune weights, kết quả trong `Eval/results/labeling_cv2job/{ablation,rerank,weights}` | Chưa có 1 tài liệu methodology gom lại | dễ (viết doc) | ⏳ |
| 7 | Evaluation Metrics (P@5, MRR, nDCG@5) | ✅ + báo cáo `docs/EVALUATION.md` (2026-11-07) | `embeddings/metrics.py`, `eval_ablation.py`, `eval_matching_accuracy.py`, CI bootstrap, `rerank.md`, `qdrant_vs_pgvector.md` | Chỉ cần gom thành Evaluation Report | dễ | 💤→⏳ |
| 8 | Infra Scalability | ✅ (phần lớn) | Docker/compose, k8s/, Prometheus+Grafana, Locust 10 user 15 phút 0 lỗi (`results/load`), nhiều báo cáo latency, Qdrant vs pgvector | Nút cổ chai thiết kế: chỉ 1 lượt agent/lúc (429). Chưa test >10 user | khó, ít giá trị | 💤 |
| 9 | Invalid CV Handling | ✅ (2026-11-07: `parsers/cv_validate.py`, mã lỗi bad_signature/unreadable/no_text/not_cv, `POST /api/validate-cv`, nối vào upload + parse_cv_node, `tests/test_cv_validate.py`; chưa hiện mã lỗi riêng trên UI) | (cũ:) 🟡 | Chặn đuôi file/10 MB/file rỗng (415/413/400, `test_api.py`), OCR cho PDF scan, báo lỗi run (`_fail`) | Hiện mã lỗi riêng trên UI | dễ–vừa | 🔥 |

## B. Data Pipeline, CV Diversity & Benchmarking

| # | Hạng mục | Trạng thái | Đã có | Còn thiếu | Khả thi | Gấp |
|---|---|---|---|---|---|---|
| 10 | CV Dataset Diversity | 🟡→✅ bộ dựng (2026-11-07: 48 file = 12 nghề x VI/EN x 4 bố cục DOCX/PDF 1 cột + sidebar tối, `src/parsers/Eval/diverse_cv/`, sinh bằng `diverse_cv.py`, Gemini viết nội dung). Quyết định (2026-11-09): KHÔNG thu CV người thật tiếng Việt, vì ẩn danh không đủ chắc (công ty, trường, mốc thời gian vẫn nhận ra người) và cần đồng ý bằng văn bản theo quy định bảo vệ dữ liệu cá nhân; dùng dữ liệu tổng hợp, nếu cần thêm CV tiếng Việt thì sinh bằng LLM theo vai giả. Ghi rõ trong báo cáo: bộ dữ liệu là tổng hợp | (cũ:) 🟡 | `Resume.csv` 2.484 CV (EN), `demo_cvs/` 14 file (PDF/DOCX, có tiếng Việt, 1–2 cột) | Chưa phân loại kết quả theo ngôn ngữ/định dạng/bố cục (xem #16) | xong phần dữ liệu tổng hợp | 💤 |
| 11 | Complex CV Testing | ✅ (2026-11-07: 54 file trong `src/parsers/Eval/complex_cv/`, sinh bằng `complex_cv.py`; phát hiện: OCR bỏ dấu tên Việt, scan JPG làm số năm đúng 2/6, CV chỉ tên+tóm tắt bị từ chối not_cv 0/6) | (cũ:) 🟡 | `parsers/cv_ocr/synth_cvs.py` (ảnh, 1–2 cột, giả scan), `tests/test_cv_reading.py` tự sinh PDF/DOCX trong tmp | Chưa lưu thành Parsing Test Dataset cố định kèm nhãn mong đợi | dễ (chạy synth + commit) | ⏳ |
| 12 | Fake CV Dataset | ✅ (2026-11-07: 48 DOCX tự sinh + `labels.jsonl` + `report.md` trong `src/parsers/Eval/fake_cv/`, sinh lại bằng `python -m parsers.Eval.fake_cv`; chỉ DOCX, chưa có PDF/ảnh). Bộ thứ 2 do LLM viết: `src/parsers/Eval/fake_cv_llm.py` (gemini-3.5-flash-lite, 18 CV) → 16/18 khớp nhãn yêu cầu (sau khi sửa regex 'kinh nghiệm về'; trước đó 15/18); 2 CV `overlap` Lite viết chồng chỉ 9–12 tháng (không đủ ngưỡng >12), detector không sai | (cũ:) — | Cần mẫu mâu thuẫn có nhãn (chồng chéo thời gian, KN phóng đại, ngày tương lai…) + mẫu thao túng. **Phụ thuộc #4** | dễ (sinh từ CV sạch + sửa) | 🔥 (làm cùng #4) |
| 13 | Wrong CV Testing | ✅ (21 file âm tính trong `src/parsers/Eval/negative_cv/`, sinh lại bằng `python src/parsers/Eval/negative_cv.py`: từ chối đúng mã 19/21; hoá đơn có email+ngày lọt qua; từ chối nhầm 0/14 demo_cvs, 7/300 Resume.csv vì Resume.csv không có liên hệ) | (cũ:) ❌ | — | PDF không chữ, DOCX hỏng, file không phải CV, đổi đuôi giả… **Phụ thuộc #9** | dễ (sinh bằng script) | 🔥 (làm cùng #9) |
| 14 | Dataset Scalability (Qdrant) | 🟡 | Qdrant collection `jobs` ~64k tin, `search_speed`, `latency_qdrant*`, `qdrant_vs_pgvector` | Qdrant giữ **job**, không giữ CV → "nhiều quy mô CV" chỉ có nghĩa nếu lưu CV vào Qdrant. Chưa có Scaling Report (1k/10k/50k) | vừa | 💤 (dùng lại số job 64k, ghi rõ giới hạn) |
| 15 | Benchmark Dataset / Ground Truth | ✅ (quy mô nhỏ) | 1.028 cặp fit 0/1/2 trên 20 CV (`fit_labels*.csv`), gold kỹ năng 40 JD, đồng thuận nhãn (`agreement/`) | Chỉ 20 CV; không có nhóm Việt/scan/phức tạp. Mở rộng chỉ khi #10–#11 xong | khó | 💤 |
| 16 | Benchmarking theo nhóm CV | 🟡 | Thống kê theo ngành (`data_stats`), kết quả theo CV | Chưa chia theo nhóm (VI/EN, 1/2 cột, scan, fake). **Phụ thuộc #10–#13** | vừa | ⏳ (làm sau cùng) |

## C. Giải thích / tư vấn nghề: báo "thiếu" sai (2026-11-09)

Lỗi: kỹ năng JD viết trừu tượng ("Content creation", "Work order management"), CV viết việc cụ thể ("wrote press releases", "Maint Work Orders") → code so khớp báo "thiếu" dù CV có. Model mới (`cv2job-core-v3-8b`) KHÔNG sửa được vì danh sách "thiếu" do code (`SkillMatcher`) tính, LLM chỉ viết lại (Gemini nêu lỗi này 28/50 câu model cũ và 29/50 model mới, đếm từ khoá trong lý do chấm).

| Việc | Trạng thái |
|---|---|
| Đổi "thiếu" thành "chưa thấy trong CV" (câu mẫu `explain.py`/`hr_reasoning.py`, chat, giao diện, tư vấn nghề) | ✅ chỉ đổi cách nói, **không bắt thêm kỹ năng** |
| Giải thích từng job: bỏ LLM, chỉ hai phía "đã có" / "chưa thấy" từ code (22 ms; trước ~4 s/job). Model fine-tune viết "chưa có X" nên bị bộ kiểm loại 12/12 | ✅ `hr_reasoning.generate("explain")` luôn là câu mẫu |
| Tư vấn nghề: câu mẫu; LLM chỉ bật khi đặt rõ `CV2JOB_HR_LLM` (không còn tự lấy `CV2JOB_LLM`) | ✅ |
| Giao diện: tab riêng "Hướng phát triển", báo "đang chuẩn bị…" / "mới"; tăng `?v=` CSS/JS | ✅ (chưa xem lúc chuyển trạng thái trong lượt đang chạy; chưa có phím mũi tên giữa tab; chưa xem màn hình nhỏ) |
| So nghĩa kỹ năng ~ câu CV bằng bge-m3 | ❌ đã thử, loại: ca đúng 0,63–0,65, ca sai 0,73–0,77 (không có ngưỡng tách được); thêm ~5–6 s/CV |
| Bảng đồng nghĩa sinh offline (LLM thầy) cho kỹ năng hay gặp | ❌ đã thử, loại: không phủ JD mới, chỉ ~30–35% lượt kỹ năng cho 600 mục |
| Kỹ năng suy ra từ kinh nghiệm phía CV (`cv_parse`, cùng mức trừu tượng với JD; không thêm lượt gọi) | ❌ chưa làm: cần xem `build_hr_sft_data.py`, huấn luyện lại, nhãn mới |
| Kiểm bằng LLM cho các mục thiếu của top-5 | ❌ bỏ (2026-11-09): thêm 1 lượt LLM/CV trên máy 4 GB, ngược hướng giảm LLM (giải thích từng job đã bỏ LLM xuống 22 ms); mô hình 3B có thể bịa "có", lỗi nặng hơn báo "chưa thấy" nhầm; chưa có số đo cho thấy hơn hai cách đã loại. Nếu cần giảm báo nhầm: làm bộ nhãn độc lập ~100 cặp trước để biết tỉ lệ thật |
| Đo tỉ lệ báo "chưa thấy" nhầm | ❌ cần: `false_missing = 0` hiện tự chấm bằng chính luật của agent. Hướng đã chọn (2026-11-09): sinh CV tổng hợp từ các cặp biết trước (kỹ năng JD trừu tượng + câu CV cụ thể) nên nhãn đúng có sẵn theo cách xây dựng, không cần người chấm; hạn chế: chỉ đo các kiểu diễn đạt đã nghĩ ra. Nhãn LLM-as-judge vẫn ghi là LLM-as-judge, không gọi là nhãn người; nếu có người làm HR thật thì chỉ nhờ xem ~30 mẫu để so với nhãn LLM |

Ghi chú:
- Dữ liệu SFT `hr_tasks` vẫn dùng cách nói "còn thiếu / nên học"; muốn bật lại LLM viết phải đổi dữ liệu rồi huấn luyện lại.
- `eval_core_llm` giờ đo câu mẫu cho giải thích (và tư vấn nếu không truyền model): `explain_llm_ok/words/s` không còn đo model.
- Không dùng `explain_llm_ok` (0,900 → 0,983) để nói giải thích "đúng hơn": nó chỉ đo định dạng, độ dài, không bịa ngoài danh sách.
- Cổng 8000 có thể đang chạy server cũ; dùng cấu hình `web-8010` để xem bản mới.

## Còn lại (chốt 2026-11-09)

1. **Kiểm trên máy đủ RAM:** xếp hạng theo JD với CV thật, cờ mâu thuẫn trên UI với CV thật qua agent, chat cấp phiên với mô hình thật, trích kỹ năng JD. Máy hiện tại sập khi nạp bge-m3, nên các phần này mới kiểm bằng dữ liệu giả.
2. **#16 Benchmark theo nhóm CV** (VI/EN, 1/2 cột, scan, fake): dữ liệu #10–#13 đã có, làm sau cùng.
3. **Đo báo "chưa thấy" nhầm** bằng CV tổng hợp có nhãn theo cách xây dựng (mục C).
4. Việc nhỏ: mã lỗi riêng trên UI (#9), sửa/xoá phiên (#1), JD phiên qua schema và `state.parsed_jd` thành TypedDict (#2), lọc "2 năm kinh nghiệm" tiếng Việt khỏi kỹ năng JD, các điểm P2/P3 của trang `/sessions`, phím mũi tên giữa tab và màn hình nhỏ (mục C), kiểm câu trả lời chat bằng code.
5. Tuỳ chọn, tốn công: kỹ năng suy ra từ kinh nghiệm phía CV (huấn luyện lại), chỉ làm nếu bước 3 cho thấy tỉ lệ nhầm đủ lớn.

## Bỏ qua được / ghi chú trung thực trong báo cáo
- #8 test tải thêm, #14 scaling CV trên Qdrant, #15 mở rộng ground truth: để nguyên, nêu rõ giới hạn (1 lượt agent/lúc; Qdrant chứa job; 20 CV).
- #1: chế độ "HR dán JD → xếp hạng CV" đã có (2026-11-09, `/sessions`); phiên không có JD thì chỉ là danh sách CV, không xếp hạng.
- #10: không thu CV người thật (quyền riêng tư); #8, #14, #15 như trên. Nhãn trong dự án là LLM-as-judge, không phải nhãn người.
