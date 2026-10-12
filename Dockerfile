# syntax=docker/dockerfile:1
# Web app + Agent CV -> Job (src/main.py). Torch bản CUDA 12.4 để cross-encoder chạy GPU
# (CPU: 29–41 s/lượt, GPU: 0,3–1,5 s). Ollama (qwen2.5:3b) chạy trên máy host, Postgres + pgvector ở service db.
#
# Gói Python cài OFFLINE từ docker/wheels (bind mount, không nằm trong image): pip trong lúc build tải PyPI chỉ
# ~150 kB/s trên máy nhóm (host 18 MB/s) -> build mất hàng giờ. Phiên bản ghim trong docker/requirements.lock
# (cùng phiên bản với môi trường dev). Tạo lại thư mục wheels: xem docker/README.md.
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    NLTK_DATA=/usr/share/nltk_data

# libgl1 + libglib2.0-0: opencv (RapidOCR đọc CV dạng ảnh); curl: healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Torch + CUDA (~3 GB) tách layer riêng: ít đổi, build lại nhanh khi chỉ sửa code / requirements
RUN --mount=type=bind,source=docker/wheels,target=/wheels \
    pip install --no-index --find-links /wheels torch==2.6.0

COPY docker/requirements.lock /app/requirements.lock
# --no-deps: lock đã là trọn cây phụ thuộc đang chạy ở môi trường dev (extra không dùng như httpx[http2] của
# qdrant-client không có trong lock). pip check chỉ in cảnh báo, không chặn build.
RUN --mount=type=bind,source=docker/wheels,target=/wheels \
    pip install --no-index --no-deps --find-links /wheels -r /app/requirements.lock \
    && (pip check || true)

# Stopwords cho nhánh keyword của search (sparse_search.py); thiếu thì code rơi về danh sách rút gọn -> kết quả lệch
COPY docker/nltk_data /usr/share/nltk_data

COPY src ./src

WORKDIR /app/src
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s CMD curl -fs http://localhost:8000/api/health || exit 1
CMD ["python", "main.py"]
