# Phiên tuyển dụng (Session Flow và Session API)

Phiên = một vị trí đang tuyển (tên, JD tuỳ chọn) gom mọi CV nộp cho vị trí đó. Mục đích: HR thấy lịch sử upload theo từng đợt,
không lẫn CV của các vị trí khác nhau. Mã: `src/web/sessions.py`; dữ liệu: `logs/web_runs/session_<id>.json` (cùng nơi với lượt và lô).

## Luồng

```
HR tạo phiên           POST /api/sessions {name, jd_title?, jd_text?}  -> {session_id}
HR nộp CV vào phiên    POST /api/runs      (form: file, ..., session_id)  -> {run_id}      mỗi CV là một lượt
                       POST /api/batches   (form: files[], ..., session_id) -> {batch_id}  mỗi CV của lô là một lượt
HR xếp hạng CV theo JD GET  /api/sessions/{id}/ranking   CV đã xong, điểm = tỉ lệ kỹ năng JD thấy trong CV; 400 nếu phiên không có JD
Hỏi về cả phiên        POST /api/sessions/{id}/chat[/stream]  {question, history}  dữ kiện = các CV đã xong (xếp theo JD nếu có JD); 409 nếu chưa CV nào xong
Giao diện              GET  /sessions   (tạo phiên, nộp lô CV, xem danh sách, xếp hạng)
HR xem lại             GET  /api/sessions            danh sách phiên (mới nhất trước, có n_runs)
                       GET  /api/sessions/{id}       JD + từng lượt: tên file, trạng thái, tên và chức danh đọc được,
                                                     việc hợp nhất, mức kiểm tra CV, lô (nếu có)
Xem một CV             GET  /api/runs/{run_id}  (có trường "session"); hỏi chatbot: POST /api/runs/{run_id}/chat
```

- `session_id` sai hoặc không tồn tại → 404; bỏ trống → lượt không thuộc phiên nào (hành vi cũ).
- Giới hạn: name 1–80 ký tự, jd_title ≤ 120, jd_text ≤ 6.000.
- Mỗi lượt thuộc nhiều nhất một phiên. Phiên sống qua khởi động lại server (lượt đã xong đọc lại từ đĩa).

## Chưa có

- Xếp hạng chỉ so kỹ năng + chức danh + học vấn đã parse của CV (không giữ toàn văn CV); số năm kinh nghiệm chỉ hiển thị.
- Không có xếp hạng JD → CV bằng embedding / rerank như luồng CV → job; JD trích kỹ năng bằng LLM (extract_job_skills) nên chạy 1 lần rồi lưu vào phiên.
- Chưa sửa / xoá phiên, chưa chuyển lượt giữa các phiên; trang /sessions chưa tự làm mới khi CV chạy xong.
