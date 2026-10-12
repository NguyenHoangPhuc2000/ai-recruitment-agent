# Docker

```
docker compose up -d --build        # web: http://localhost:8000
docker compose logs -f app
docker compose --profile qdrant up -d vector-db   # (tuỳ chọn) Qdrant cho chiều JD -> CV
```

Cần trên máy host:
- Docker Desktop (WSL2) có GPU NVIDIA: `docker run --rm --gpus all pgvector/pgvector:pg16 nvidia-smi` thấy GPU.
- Ollama đang chạy, có `qwen2.5:3b`. Container gọi Ollama qua `host.docker.internal`.
- File `.env` ở thư mục gốc repo: `DB_USER`, `DB_PASSWORD`, `EMBEDDING_DEVICE=cpu`, ...
- Volume Docker `pgdata` chứa DB `cv_matching` (94.440 job, embedding, FTS, job_skills). Máy mới thì tạo volume
  rỗng (`docker volume create pgdata`) rồi nạp lại dữ liệu bằng pipeline ingest (`src/embeddings/ingestion.py`).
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
```

`docker/requirements.lock` ghim toàn bộ cây phụ thuộc của `requirements.txt` theo phiên bản trong môi trường
dev (Python 3.10). Mạng nhanh thì có thể bỏ thư mục wheels: sửa 2 lệnh `pip install` trong Dockerfile thành cài
từ index (`--index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple`).

`docker/nltk_data`: stopwords tiếng Anh cho nhánh keyword của search, chép vào image để không phải tải lúc chạy.
