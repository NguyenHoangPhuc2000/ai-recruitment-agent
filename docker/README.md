# Docker

```
docker build -t ai-recruitment-agent:cv2job .     # build image app (xem "Build" bên dưới)
docker compose --profile qdrant up -d             # app + Postgres + Redis + Qdrant; web: http://localhost:8000
docker compose logs -f app
docker compose --profile monitoring up -d         # (tuỳ chọn) Prometheus :9090 + Grafana :3000
```

Service: `app` (FastAPI + agent), `db` (Postgres pgvector), `redis` (cache tìm kiếm), `vector-db` (Qdrant —
agent tìm job ở đây; profile `qdrant`, không bật thì agent tự rơi về pgvector, chậm hơn), `prometheus` + `grafana`
(profile `monitoring`), `vllm` (profile `vllm`, cần GPU Linux >= 8 GB).

Cần trên máy host:
- Docker Desktop (WSL2) có GPU NVIDIA: `docker run --rm --gpus all pgvector/pgvector:pg16 nvidia-smi` thấy GPU.
- Ollama đang chạy, có model `.env` chỉ tới (`CV2JOB_LLM`, mặc định `cv2job-core` — xem mục "Chuyển sang máy
  khác"). Container gọi Ollama qua `host.docker.internal`.
- File `.env` ở thư mục gốc repo: `DB_USER`, `DB_PASSWORD`, `EMBEDDING_DEVICE=cpu`, `CV2JOB_LLM`, `ADMIN_TOKEN`, ...
- Volume Docker `pgdata` (Postgres, DB `cv_matching`: 66.088 job sau gộp trùng + bản sao ở `job_postings_dup`,
  embedding, FTS, job_skills) và `ai-recruitment-agent_qdrant_data` (Qdrant, collection `jobs`). Máy mới: xem mục
  "Chuyển sang máy khác" — chép dữ liệu thay vì nạp lại (nhúng lại 66k job mất nhiều giờ).
- Cache HuggingFace của host (mặc định `~/.cache/huggingface`, đổi bằng biến `HF_CACHE`) có `BAAI/bge-m3` và
  `BAAI/bge-reranker-v2-m3`. Nếu chưa có, app tự tải lần đầu (~4,5 GB).
- Docker được cấp ít nhất ~4 GB RAM. App nạp bge-m3 lên CPU (~2,3 GB). Mặc định Docker Desktop chỉ cấp 50% RAM
  máy; tăng trong `%USERPROFILE%\.wslconfig` (`[wsl2]` / `memory=5GB`) rồi chạy `wsl --shutdown`.

## Gói Python cài offline (`docker/wheels`)

Trên máy nhóm, pip trong lúc `docker build` tải PyPI chỉ ~150 kB/s (máy host 18 MB/s), nên Dockerfile cài từ
thư mục wheel tải sẵn trên host. Thư mục này nặng ~3,2 GB, không commit. Tạo lại bằng các lệnh sau (chạy từ
thư mục gốc repo, Python bất kỳ):

```bash
P="--platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_27_x86_64 --platform manylinux_2_28_x86_64 --platform linux_x86_64 --platform any --python-version 3.10 --implementation cp --only-binary=:all: -d docker/wheels"
pip download torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple $P
# phụ thuộc CUDA của torch có marker "Linux" nên pip trên Windows bỏ qua -> tải riêng
pip download nvidia-cuda-nvrtc-cu12==12.4.127 nvidia-cuda-runtime-cu12==12.4.127 nvidia-cuda-cupti-cu12==12.4.127 nvidia-cudnn-cu12==9.1.0.70 nvidia-cublas-cu12==12.4.5.8 nvidia-cufft-cu12==11.2.1.3 nvidia-curand-cu12==10.3.5.147 nvidia-cusolver-cu12==11.6.1.9 nvidia-cusparse-cu12==12.3.1.170 nvidia-cusparselt-cu12==0.6.2 nvidia-nccl-cu12==2.21.5 nvidia-nvtx-cu12==12.4.127 nvidia-nvjitlink-cu12==12.4.127 triton==3.2.0 --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple $P
grep -v '^#' docker/requirements.lock > /tmp/lock.txt && pip download --no-deps -r /tmp/lock.txt $P
# image app: EasyOCR + torch CPU (CV scan tiếng Việt) và model nhận dạng của nó
pip download --no-deps -r docker/requirements.ocr.lock --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple $P
curl -fsSL -o /tmp/latin_g2.zip https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/latin_g2.zip && unzip -o /tmp/latin_g2.zip -d docker/wheels/easyocr
```

Thư mục có cả `torch-2.6.0+cu124` lẫn `+cpu`: `Dockerfile.retrieval` ghi `torch==2.6.0` vẫn lấy bản CUDA vì pip chọn bản
cao hơn (`cu124` > `cpu`). Không có `docker/wheels/easyocr/latin_g2.pth` thì build image app lỗi.

`docker/requirements.lock` ghim toàn bộ cây phụ thuộc của `requirements.txt` theo phiên bản trong môi trường
dev (Python 3.10). Mạng nhanh thì có thể bỏ thư mục wheels: sửa 2 lệnh `pip install` trong Dockerfile thành cài
từ index (`--index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple`).

`docker/nltk_data`: stopwords tiếng Anh cho nhánh keyword của search, chép vào image để không phải tải lúc chạy.

## Build

`docker compose build` đôi khi lỗi `NotFound: forwarding Ping: no such job` (lớp bake của Compose trên Docker Desktop,
không phải lỗi Dockerfile). Khi đó build thẳng: `docker build -t ai-recruitment-agent:cv2job .` (cùng tag compose dùng),
rồi `docker compose up -d`. Code được COPY vào image lúc build -> mỗi lần đổi code phải build lại.

## Chuyển sang máy khác (2 lệnh)

Code đi qua git; dữ liệu và model KHÔNG nằm trong git / image -> đóng thành thư mục `bundle/` (~3,5 GB):

| Trong bundle | Nguồn | Cỡ (2026-10-15) |
|---|---|---|
| `cv_matching.dump` | Postgres `cv_matching` (pg_dump -Fc) | 805 MB |
| `jobs.snapshot` | Qdrant collection `jobs` (đúng luật metadata hiện tại) | 950 MB |
| `models/` | GGUF LLM lõi `cv2job-core` (fine-tune) + Modelfile | 1,8 GB |
| `env.example` | `.env` đã bỏ mọi khoá *PASSWORD/TOKEN/KEY/SECRET* | — |
| `SHA256SUMS` | checksum để phát hiện chép thiếu / hỏng | — |

Model KHÔNG cần chép: `bge-m3` + `bge-reranker-v2-m3` (~4,5 GB) app tự tải từ HuggingFace lần chạy đầu (cần mạng);
OCR và stopwords có sẵn trong image.

**Máy nguồn** (có dữ liệu, Git Bash, thư mục gốc repo):

```bash
bash docker/export_bundle.sh       # ~35 phút; GGUF là hard link nên không tốn thêm chỗ
```

Chép thư mục `bundle/` (USB / Drive) vào thư mục gốc repo ở máy đích.

**Máy đích** (Docker Desktop có GPU NVIDIA, Git Bash):

```bash
git pull
bash docker/bootstrap.sh            # Ollama trong container; --host-ollama nếu dùng Ollama đã cài trên máy
```

`bootstrap.sh`: kiểm checksum -> tạo `.env` (mật khẩu DB, mã admin ngẫu nhiên) -> nạp Postgres -> nạp Qdrant ->
tạo model `cv2job-core` trong container Ollama -> build image nếu chưa có (cần `docker/wheels`, xem mục trên) ->
khởi động -> chờ app sẵn sàng. GPU < 6 GB: tự đặt `CV2JOB_RERANK_DEVICE=cpu` (cross-encoder chạy CPU, chừa VRAM cho
LLM — tránh Ollama `cudaMalloc failed: out of memory`). Chạy lại an toàn: bước đã xong thì bỏ qua.

**Máy đích đã có Qdrant cũ** (cùng job, chỉ lệch luật metadata): `/admin` → Vector DB → "Cập nhật metadata", hoặc
`cd src && python -m embeddings.qdrant_jobs refresh-meta` (không nhúng lại; 66k job ~30–55 phút).

**Kiểm sau khi chuyển:** `/admin` báo `Qdrant: 66.088 job, metadata đúng luật <META_VERSION>`; tải một CV ở trang chủ,
kết quả có giải thích (không phải "Câu mẫu dựng từ dữ kiện (LLM lỗi)").

## Ba cách chạy trên máy khác

Cả 3 cách dùng cùng `bundle/` (dump Postgres, snapshot Qdrant, model). Image Docker chỉ chạy được trong Docker;
chạy ngoài Docker thì dùng code từ git.

| Cách | Máy cần | Hợp khi |
|---|---|---|
| 1. Tất cả trong Docker | Docker Desktop (GPU) | Chạy demo, không sửa code |
| 2. Kết hợp | Docker cho Postgres / Qdrant / Redis / Ollama; app chạy Python trên máy | Đang phát triển: sửa code thấy ngay, không build lại image |
| 3. Không Docker | Python 3.10, Postgres + pgvector, Qdrant, Ollama tự cài | Máy không cài được Docker |

**Cách 1:** `bash docker/bootstrap.sh` (mục trên).

**Cách 2 — kết hợp, KHÔNG cần cài Ollama** (Ollama chạy trong container, cổng 11435 trên máy):

```bash
bash docker/bootstrap.sh                 # dựng Postgres, Qdrant, Redis, Ollama (container) + tạo model cv2job-core
docker stop ai_recruitment_agent         # tắt app trong Docker
pip install -r requirements.txt          # Python 3.10, một lần
```

Thêm vào `.env` (app chạy ngoài đọc `OLLAMA_URL`; app trong Docker đọc `DOCKER_OLLAMA_URL` riêng, không xung đột):

```
DB_HOST=127.0.0.1
QDRANT_URL=http://localhost:6333
REDIS_URL=redis://localhost:6379/0
OLLAMA_URL=http://localhost:11435/api/generate
```

Rồi `cd src && python main.py` -> http://localhost:8000. Đã cài Ollama trên máy: bỏ dòng `OLLAMA_URL` (mặc định
`localhost:11434`) và chạy `ollama create cv2job-core -f bundle/models/Modelfile.cv2job-core` sau khi sửa dòng `FROM`
tới đường dẫn file `.gguf` trên máy.

**Cách 3 — không Docker:** cài Postgres 16 + extension pgvector, tạo DB `cv_matching`, `pg_restore -d cv_matching
--no-owner bundle/cv_matching.dump`; chạy Qdrant (binary chính thức) rồi `curl -X POST
"localhost:6333/collections/jobs/snapshots/upload?priority=snapshot" -F "snapshot=@bundle/jobs.snapshot"`; Ollama +
`ollama create` như trên; `.env` như cách 2 (bỏ `REDIS_URL` nếu không có Redis — app chạy không cache).

**Không có LLM nào** (không Ollama / vLLM): app vẫn chạy nhưng kém hơn — đọc CV rơi về luật, trích yêu cầu job và
giải thích rơi về câu mẫu; tìm việc + xếp hạng vẫn hoạt động. Không có GPU / không muốn Ollama: vLLM qua
`LLM_BACKEND=openai` + `LLM_BASE_URL` (cần Linux GPU >= 8 GB, profile `vllm`).

## Sự cố thường gặp

- **`localhost:8000` treo, `127.0.0.1:8000` chạy:** trên Windows, tiến trình `wslrelay.exe` (chuyển cổng của WSL) đôi khi
  giữ cổng IPv6 `[::1]:8000` mà không nối tới đâu. Mở http://127.0.0.1:8000, hoặc `wsl --shutdown` rồi bật lại Docker.
- **App báo không nạp được bge-m3 (`couldn't connect to huggingface.co ... cached files`):** thư mục `HF_CACHE` trống
  và container không tải được. Compose đặt `HF_HUB_OFFLINE=0` cho container; kiểm tra mạng, hoặc chép
  `~/.cache/huggingface/hub/models--BAAI--bge-m3` + `models--BAAI--bge-reranker-v2-m3` từ máy khác.
- **Giải thích là "Câu mẫu dựng từ dữ kiện (LLM lỗi)":** Ollama hết VRAM. GPU < 6 GB: `CV2JOB_RERANK_DEVICE=cpu`
  trong `.env` (bootstrap tự đặt).

## Thu hồi dung lượng ổ C: (Windows)

Docker Desktop lưu mọi image / volume / cache trong MỘT file `%LOCALAPPDATA%\Docker\wsl\disk\docker_data.vhdx`; file
này KHÔNG tự co lại khi xoá image (`docker builder prune -af`, `docker image prune -a`). Sau khi dọn, tắt Docker
Desktop rồi nén file (PowerShell **Administrator**):

```powershell
wsl --shutdown
diskpart
#   select vdisk file="C:\Users\<user>\AppData\Local\Docker\wsl\disk\docker_data.vhdx"
#   attach vdisk readonly
#   compact vdisk
#   detach vdisk
#   exit
```
