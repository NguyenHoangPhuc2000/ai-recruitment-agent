# Hướng dẫn chạy CV2Job trên máy mới

Tài liệu này dành cho người lần đầu cài hệ thống gợi ý việc làm từ CV (đề tài FA26AI46, nhóm GFA26AI32) lên một máy
Windows chưa có gì. Làm lần lượt từ bước 1 đến bước 6. Lần đầu mất khoảng 1–2 giờ, phần lớn là thời gian tải file.

Bộ dữ liệu đi kèm chỉ có **4.311 tin tuyển dụng Việt Nam** (VietnamWorks, ITviec) và model LLM bản 09/11/2026.

---

## Bước 1. Kiểm tra máy

| Cần | Tối thiểu |
|---|---|
| Hệ điều hành | Windows 10 (bản 21H2 trở lên) hoặc Windows 11, 64-bit |
| Card đồ hoạ | Nên có NVIDIA **từ 4 GB VRAM** (ví dụ RTX 3050 Laptop). Không có GPU NVIDIA vẫn chạy được nhưng chậm hơn nhiều, cần RAM 16 GB và làm thêm mục *Máy không có GPU* ở bước 5 |
| RAM | 8 GB (khuyên 16 GB) |
| Ổ đĩa trống | 25 GB |
| Mạng | Cần lúc cài; lần chạy đầu tải thêm khoảng 2,2 GB model |

Cách xem VRAM: mở **Task Manager** → tab **Performance** → chọn **GPU** → dòng *Dedicated GPU memory*.

## Bước 2. Cài phần mềm (một lần)

Cài theo thứ tự, bản mới nhất, để mặc định mọi tuỳ chọn trừ chỗ được ghi chú:

1. **Driver NVIDIA** (bỏ qua nếu máy không có GPU NVIDIA) — tải từ https://www.nvidia.com/Download/index.aspx (hoặc ứng dụng NVIDIA App), cài xong khởi
   động lại máy.
2. **Git for Windows** — https://git-scm.com/download/win. Bộ cài kèm sẵn **Git Bash**; mọi lệnh trong tài liệu này
   gõ trong Git Bash.
3. **Docker Desktop** — https://www.docker.com/products/docker-desktop/. Khi cài, giữ dấu chọn **Use WSL 2**. Cài xong
   khởi động lại máy, mở Docker Desktop, chờ biểu tượng cá voi ở góc dưới bên phải chuyển sang *Engine running*.
4. **7-Zip** — https://www.7-zip.org/ để giải nén file `.7z`.

**Cấp đủ RAM cho Docker.** Docker chạy trong WSL2 và mặc định chỉ được khoảng một nửa RAM máy. Mở Notepad, dán nội
dung dưới đây, lưu thành file `.wslconfig` trong thư mục `C:\Users\<tên-bạn>\` (chọn *Save as type: All files* để
không bị thêm đuôi `.txt`):

```
[wsl2]
memory=6GB
```

Máy 8 GB RAM thì ghi `memory=5GB`. Sau đó mở PowerShell, chạy `wsl --shutdown`, rồi mở lại Docker Desktop.

**Kiểm tra Docker thấy GPU** (bỏ qua nếu máy không có GPU NVIDIA). Mở Git Bash, chạy:

```bash
docker run --rm --gpus all pgvector/pgvector:pg16 nvidia-smi
```

Phải thấy một bảng có tên card NVIDIA. Nếu báo lỗi, cập nhật driver NVIDIA và Docker Desktop rồi thử lại.

## Bước 3. Lấy mã nguồn

Mở Git Bash, chọn một thư mục ngắn, không dấu (ví dụ `C:\cv2job`):

```bash
cd /c
git clone https://github.com/NguyenHoangPhuc2000/ai-recruitment-agent.git cv2job
cd cv2job
```

Dùng `git clone`, **không** tải file ZIP từ GitHub. Từ đây về sau, mọi lệnh đều chạy trong thư mục `C:\cv2job`.

## Bước 4. Tải dữ liệu và gói cài đặt

Nhóm gửi link Google Drive chứa 2 file:

| File | Dung lượng | Giải nén vào |
|---|---|---|
| `bundle.7z` | 2,2 GB | `C:\cv2job`, để có `C:\cv2job\bundle\cv_matching.dump` |
| `wheels.7z` | 3,6 GB | cũng vào `C:\cv2job`, để có các file `.whl` nằm ngay trong `C:\cv2job\docker\wheels\` |

Giải nén bằng 7-Zip: nhấp phải vào file → **7-Zip** → **Extract files...** → ô *Extract to* chọn thư mục ở cột bên
phải, **bỏ trống ô tên thư mục con** để không bị lồng hai lớp.

Kiểm tra lại trong Git Bash, cả hai lệnh phải in ra tên file chứ không báo lỗi:

```bash
ls bundle/cv_matching.dump bundle/jobs.snapshot bundle/models/*.gguf
ls docker/wheels/torch-2.6.0*
```

Nếu lệnh thứ hai báo không thấy file, tìm xem các file `.whl` đang nằm ở đâu (ví dụ `docker\docker\wheels\` hoặc
`C:\cv2job\wheels\`) rồi chuyển chúng vào đúng `C:\cv2job\docker\wheels\`. Tương tự, nếu thấy
`bundle\bundle\` thì chuyển thư mục bên trong ra ngoài một cấp.

## Bước 5. Cài đặt tự động (một lệnh)

**Máy không có GPU NVIDIA:** trước lệnh cài đặt, chạy thêm hai lệnh này một lần. Chúng tạo file `.env` có dòng báo
Docker dùng thêm `docker-compose.cpu.yml`, file bỏ yêu cầu GPU để LLM và tìm kiếm chạy trên CPU:

```bash
ls docker-compose.cpu.yml || git pull      # thiếu file này nghĩa là chưa lấy bản mới
[ -f .env ] || cp bundle/env.example .env  # đã có .env thì giữ nguyên (trong đó có mật khẩu DB)
echo 'COMPOSE_FILE=docker-compose.yml;docker-compose.cpu.yml' >> .env
```

Đặt `memory=10GB` trong `.wslconfig` (bước 2) vì model LLM nạp vào RAM thay cho GPU. Mỗi CV có thể mất vài phút.
Các lệnh bật / tắt hằng ngày giữ nguyên.

Docker Desktop phải đang chạy. Trong Git Bash, tại `C:\cv2job`:

```bash
bash docker/bootstrap.sh
```

Lệnh này lần lượt in ra 7 bước:

| Bước | Việc | Thời gian lần đầu |
|---|---|---|
| `[1/7]` | Kiểm checksum bundle | dưới 1 phút |
| `[2/7]` | Tạo file `.env`, sinh mật khẩu DB và **mã trang quản trị** | tức thì |
| `[3/7]` | Nạp Postgres: phải thấy `nạp 4311 job` | 2–5 phút |
| `[4/7]` | Nạp Qdrant: phải thấy `Qdrant: 4311 job` | 1–3 phút |
| `[5/7]` | Tạo model LLM `cv2job-core` trong Ollama | 3–5 phút |
| `[6/7]` | Build 4 image Docker từ `docker/wheels` | 15–30 phút |
| `[7/7]` | Khởi động, tải model bge-m3 (~2,2 GB) | 5–15 phút |

Xong khi thấy dòng:

```
XONG: http://127.0.0.1:8000   (admin: http://127.0.0.1:8000/admin, mã trong .env ADMIN_TOKEN)
```

Ở bước `[2/7]` có dòng `mã trang /admin: ...`. Mã này cũng nằm trong file `.env` (dòng `ADMIN_TOKEN=`). Không gửi
file `.env` cho người khác.

Nếu lệnh dừng giữa chừng (mất mạng, tắt máy...), cứ chạy lại `bash docker/bootstrap.sh`: bước nào đã xong sẽ được bỏ qua.

## Bước 6. Dùng thử

Mở trình duyệt, vào **http://127.0.0.1:8000** (gõ `127.0.0.1`, không gõ `localhost`).

1. Chọn file CV (PDF, DOCX, ảnh) hoặc dán nội dung CV.
2. Ô **Phạm vi** để **Việt Nam** (mặc định). Bộ dữ liệu này không có tin quốc tế, nên chọn *Quốc tế* sẽ không ra kết quả.
3. Bấm **Tìm việc phù hợp** → kiểm tra hồ sơ máy đọc được, sửa nếu sai → **Tìm việc với hồ sơ này**.
4. Kết quả là 5 công việc. Mỗi việc có danh sách yêu cầu: ô đặc là CV đã có, ô nửa là gần giống, ô rỗng là chưa thấy
   trong CV. Có thể hỏi thêm ở ô chat và đánh dấu *Hợp* / *Không hợp*.

Lượt đầu tiên chậm hơn vì model đang được nạp lên GPU; các lượt sau thường dưới 1 phút.

Trang quản trị: http://127.0.0.1:8000/admin, đăng nhập bằng mã `ADMIN_TOKEN`.

---

## Bật / tắt hằng ngày

Sau khi khởi động lại máy: mở Docker Desktop, chờ *Engine running*, rồi trong Git Bash tại `C:\cv2job`:

```bash
docker compose --profile qdrant --profile ollama up -d      # bật
docker compose --profile qdrant --profile ollama down       # tắt, dữ liệu vẫn giữ
```

Chờ khoảng 1 phút sau lệnh bật rồi mở http://127.0.0.1:8000.

## Sự cố thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `bash: ...\r: command not found` | Mã nguồn bị đổi xuống dòng kiểu Windows. Chạy `git checkout -- docker/` rồi chạy lại. Nếu vẫn lỗi: xoá thư mục, `git clone` lại (bước 3) |
| `LỖI: thiếu bundle/...` | Chưa giải nén `bundle.7z` hoặc giải nén lồng. Làm lại bước 4 |
| `LỖI: bundle hỏng / chép thiếu` | File tải về bị lỗi. Tải lại `bundle.7z` và giải nén lại |
| `LỖI: chưa có docker/wheels` | Chưa giải nén `wheels.7z` hoặc giải nén sai chỗ. Làm lại bước 4 |
| `Postgres chưa sẵn sàng` hoặc `Qdrant chưa sẵn sàng` | Docker Desktop chưa chạy xong. Chờ *Engine running* rồi chạy lại bootstrap |
| Lỗi có chữ `gpu`, `nvidia` hoặc `device driver` | Docker không thấy GPU. Cập nhật driver NVIDIA và Docker Desktop, khởi động lại máy, thử lại lệnh kiểm tra ở bước 2 |
| Trang `localhost:8000` quay mãi | Dùng http://127.0.0.1:8000. Vẫn không được: PowerShell `wsl --shutdown`, mở lại Docker Desktop, bật lại hệ thống |
| Bước đọc CV hoặc ô chat báo lỗi LLM | GPU hết bộ nhớ: tắt game, trình duyệt có tăng tốc GPU, ứng dụng khác đang dùng GPU, rồi `docker restart cv2job_ollama` |
| Bước `[7/7]` chờ rất lâu | Lần đầu phải tải model bge-m3 khoảng 2,2 GB; kiểm tra mạng. Xem tiến độ: `docker compose logs -f retrieval` |
| Kết quả tìm việc trống | Kiểm tra ô **Phạm vi** đang là *Việt Nam* |
| Máy chậm, treo khi đang chạy | Thiếu RAM: tăng `memory=` trong `.wslconfig` (bước 2), đóng bớt ứng dụng |

Xem log khi cần báo lỗi cho nhóm:

```bash
docker compose ps
docker compose logs --tail 100 app
```

## Làm lại từ đầu

Khi nhóm gửi `bundle.7z` mới, hoặc muốn xoá sạch để cài lại (mất mọi lượt chạy và job tự thêm trên máy này):

```bash
docker compose --profile qdrant --profile ollama down
docker volume rm pgdata ai-recruitment-agent_qdrant_data
rm -rf bundle
```

Giải nén `bundle.7z` mới vào `C:\cv2job` (bước 4) rồi chạy lại `bash docker/bootstrap.sh`.
