# syntax=docker/dockerfile:1
# Service API Gateway / Frontend: web app + Agent CV -> Job (src/main.py), cổng 8000. KHÔNG cài torch: bge-m3 + Qdrant ở
# service retrieval (Dockerfile.retrieval, RETRIEVAL_URL), crawl ở service ingestion (Dockerfile.ingestion), LLM ở
# service llm (Dockerfile.llm hoặc Ollama trên host), Postgres + pgvector ở service db.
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

COPY docker/requirements.lock /app/requirements.lock
# Bỏ nhóm torch (chỉ service retrieval cần). --no-deps: lock đã là trọn cây phụ thuộc của môi trường dev (extra không
# dùng như httpx[http2] của qdrant-client không có trong lock). pip check chỉ in cảnh báo, không chặn build.
RUN --mount=type=bind,source=docker/wheels,target=/wheels \
    grep -vE '^(torch|sentence-transformers|transformers|accelerate|tokenizers|safetensors)==' /app/requirements.lock \
        > /app/requirements.slim \
    && pip install --no-index --no-deps --find-links /wheels -r /app/requirements.slim \
    && (pip check || true)

# Stopwords cho nhánh keyword của search (sparse_search.py); thiếu thì code rơi về danh sách rút gọn -> kết quả lệch
COPY docker/nltk_data /usr/share/nltk_data

COPY src ./src

WORKDIR /app/src
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s CMD curl -fs http://localhost:8000/api/health || exit 1
CMD ["python", "main.py"]
