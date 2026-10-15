# AI Recruitment Agent — gợi ý việc làm từ CV (FA26AI45)

Tải CV (PDF / DOCX / ảnh) → agent đọc hồ sơ, tìm trong ~66.000 tin tuyển dụng (Qdrant, bge-m3), xếp hạng lại,
giải thích yêu cầu đã đáp ứng / còn thiếu và gợi ý hướng nghề. Mọi mô hình chạy trên máy (Ollama, không gọi API ngoài).

Hướng dẫn dưới đây đi từ máy trắng đến lúc mở được trang web. Chi tiết Docker, dữ liệu, sự cố: [docker/README.md](docker/README.md).

---

## 1. Chuẩn bị (một lần)

| Cần | Ghi chú |
|---|---|
| Windows 10/11 + **Docker Desktop** (WSL2) | Settings → Resources: cấp ≥ 5 GB RAM cho Docker. Linux: Docker + nvidia-container-toolkit |
| **GPU NVIDIA** ≥ 4 GB + driver mới | Kiểm: `docker run --rm --gpus all pgvector/pgvector:pg16 nvidia-smi` thấy GPU |
| **Git** (kèm Git Bash) | Mọi lệnh bên dưới chạy trong **Git Bash** |
| ~20 GB đĩa trống | dữ liệu ~4 GB, image ~4 GB, model HuggingFace ~6,5 GB, Ollama ~2 GB |
| Mạng (lần đầu) | tải image Docker + model bge-m3 / reranker |

Không cần cài Python, Postgres, Qdrant hay Ollama — tất cả chạy trong Docker.

## 2. Lấy code

```bash
git clone https://github.com/NguyenHoangPhuc2000/ai-recruitment-agent.git
cd ai-recruitment-agent
git checkout feature/thang-vector-db
```

## 3. Lấy dữ liệu (bundle)

Dữ liệu và model không nằm trong git. Tải **`bundle.7z`** (~3,5 GB) từ Google Drive của nhóm, giải nén vào **thư mục
gốc repo** sao cho có đường dẫn `ai-recruitment-agent/bundle/cv_matching.dump` (không để lồng `bundle/bundle/`).

Nếu chưa có image app dựng sẵn: tải thêm **`wheels.7z`** (~3,2 GB, gói Python để build offline) và giải nén thành
`docker/wheels/`, hoặc tự tải theo [docker/README.md](docker/README.md#gói-python-cài-offline-dockerwheels).

## 4. Chạy (một lệnh)

```bash
bash docker/bootstrap.sh
```

Lần đầu mất ~20–40 phút: kiểm checksum bundle → tạo `.env` → nạp Postgres + Qdrant → tạo model LLM trong container
Ollama → build image app → khởi động → chờ app tải model bge-m3 / reranker. Thấy dòng `XONG: http://127.0.0.1:8000`
là xong. Chạy lại lệnh này lúc nào cũng an toàn (bước đã xong thì bỏ qua).

## 5. Dùng

- **Trang ứng viên:** http://127.0.0.1:8000 — chọn CV, (tuỳ chọn) bộ lọc: phạm vi, ngôn ngữ, cấp độ, loại việc, làm từ
  xa / văn phòng, bằng cấp, có ghi lương → "Tìm việc phù hợp" → kiểm tra hồ sơ máy đọc → "Tìm việc với hồ sơ này".
  Mỗi lượt ~3–6 phút trên GPU 4 GB.
- **Trang quản trị:** http://127.0.0.1:8000/admin — mã đăng nhập là `ADMIN_TOKEN` trong file `.env` (bootstrap tạo).
  Giám sát lượt chạy, thêm / xoá job, crawl job mới, cập nhật Vector DB / metadata, đổi model.
- Dùng `127.0.0.1` thay vì `localhost` (trên Windows `localhost:8000` đôi khi treo — xem phần sự cố).

## 6. Hằng ngày

```bash
docker compose --profile qdrant --profile ollama up -d     # bật (sau khi khởi động lại máy)
docker compose --profile qdrant --profile ollama down      # tắt (dữ liệu giữ nguyên trong volume)
docker compose logs -f app                                  # xem log app
```

Sửa code xong: `docker build -t ai-recruitment-agent:cv2job .` rồi chạy lại lệnh bật. Muốn sửa code thấy ngay không
cần build: chạy app bằng Python ngoài Docker — xem "Ba cách chạy" trong [docker/README.md](docker/README.md#ba-cách-chạy-trên-máy-khác).

## 7. Sự cố thường gặp

| Hiện tượng | Xử lý |
|---|---|
| `bash: ...\r: command not found` | File `.sh` bị đổi sang CRLF: `git pull` rồi `rm docker/*.sh && git checkout -- docker/` (repo có `.gitattributes` giữ LF) |
| `LỖI: bundle hỏng / chép thiếu` | Tải lại `bundle.7z`, giải nén lại |
| `localhost:8000` treo | Mở http://127.0.0.1:8000, hoặc `wsl --shutdown` rồi bật lại Docker Desktop |
| Giải thích là "Câu mẫu dựng từ dữ kiện (LLM lỗi)" | Ollama hết VRAM: kiểm `.env` có `CV2JOB_RERANK_DEVICE=cpu` (bootstrap tự đặt khi GPU < 6 GB), rồi bật lại |
| App báo không tải được bge-m3 | Kiểm mạng; hoặc chép `~/.cache/huggingface/hub/models--BAAI--bge-m3` + `models--BAAI--bge-reranker-v2-m3` từ máy khác |
| `chưa có docker/wheels` | Xem bước 3 |

Thêm: [docker/README.md → Sự cố thường gặp](docker/README.md#sự-cố-thường-gặp).

## 8. Cập nhật dữ liệu cho cả nhóm (người giữ dữ liệu)

Sau khi crawl / thêm job hoặc đổi luật metadata trên máy có dữ liệu:

```bash
bash docker/export_bundle.sh      # tạo lại bundle/ (~35 phút)
```

Nén thư mục `bundle/` thành `bundle.7z` (7-Zip, mức *Store*), up lên Drive thay bản cũ. Người khác: xoá `bundle/` cũ,
giải nén bản mới, rồi xoá dữ liệu cũ (bootstrap bỏ qua bước nạp nếu DB / Qdrant đã có dữ liệu) — **mất mọi thay đổi
cục bộ** (job tự thêm, lượt chạy):

```bash
docker compose --profile qdrant --profile ollama down
docker volume rm pgdata ai-recruitment-agent_qdrant_data      # `down -v` KHÔNG xoá pgdata (volume external)
bash docker/bootstrap.sh
```

Chỉ lệch luật metadata (cùng job): không cần làm lại — `/admin` → "Cập nhật metadata".

---

Cấu trúc mã nguồn: `src/agent` (LangGraph agent, rerank, giải thích), `src/embeddings` (bge-m3, Qdrant, metadata job),
`src/parsers` (đọc CV), `src/crawler` (ITviec, VietnamWorks), `src/web` (FastAPI + giao diện), `src/finetune`
(QLoRA), `tests` (pytest). Đánh giá: `src/*/Eval/`.
