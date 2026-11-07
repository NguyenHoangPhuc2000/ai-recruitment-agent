# Phiên tuyển dụng (Session Flow và Session API)

Phiên = một vị trí đang tuyển (tên, JD tuỳ chọn) gom mọi CV nộp cho vị trí đó. Mục đích: HR thấy lịch sử upload theo từng đợt,
không lẫn CV của các vị trí khác nhau. Mã: `src/web/sessions.py`; dữ liệu: `logs/web_runs/session_<id>.json` (cùng nơi với lượt và lô).

## Luồng

```
HR tạo phiên           POST /api/sessions {name, jd_title?, jd_text?}  -> {session_id}
HR nộp CV vào phiên    POST /api/runs      (form: file, ..., session_id)  -> {run_id}      mỗi CV là một lượt
                       POST /api/batches   (form: files[], ..., session_id) -> {batch_id}  mỗi CV của lô là một lượt
HR xem lại             GET  /api/sessions            danh sách phiên (mới nhất trước, có n_runs)
                       GET  /api/sessions/{id}       JD + từng lượt: tên file, trạng thái, tên và chức danh đọc được,
                                                     việc hợp nhất, mức kiểm tra CV, lô (nếu có)
Xem một CV             GET  /api/runs/{run_id}  (có trường "session"); hỏi chatbot: POST /api/runs/{run_id}/chat
```

- `session_id` sai hoặc không tồn tại → 404; bỏ trống → lượt không thuộc phiên nào (hành vi cũ).
- Giới hạn: name 1–80 ký tự, jd_title ≤ 120, jd_text ≤ 6.000.
- Mỗi lượt thuộc nhiều nhất một phiên. Phiên sống qua khởi động lại server (lượt đã xong đọc lại từ đĩa).

## Chưa có

- JD chỉ lưu và hiển thị; agent chưa dùng nó để xếp hạng CV (agent chạy CV → job trong cơ sở dữ liệu, không phải JD → CV).
- Chưa có giao diện web cho phiên, chưa sửa / xoá phiên, chưa chuyển lượt giữa các phiên.
