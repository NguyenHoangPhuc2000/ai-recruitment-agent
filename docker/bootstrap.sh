#!/usr/bin/env bash
# Dựng trọn hệ thống trên máy mới từ bundle/ (tạo bằng docker/export_bundle.sh trên máy có dữ liệu):
#   bash docker/bootstrap.sh                 # Ollama chạy trong container (profile ollama)
#   bash docker/bootstrap.sh --host-ollama   # dùng Ollama đã cài trên máy (cần tự `ollama create cv2job-core ...`)
#   CV2JOB_IMAGE=ghcr.io/nguyenhoangphuc2000/ai-recruitment-agent bash docker/bootstrap.sh
#                                            # kéo 4 image CI đã build (cần `docker login ghcr.io` trước), không build
# Cần: Docker Desktop có GPU NVIDIA (WSL2) hoặc Docker + nvidia-container-toolkit; Git Bash trên Windows; mạng lần đầu
# (service retrieval tự tải bge-m3 ~2,2 GB vào HF_CACHE). Không có CV2JOB_IMAGE thì build 4 image tại chỗ, cần
# docker/wheels (xem docker/README.md).
# Chạy lại an toàn: bước nào đã xong (DB có dữ liệu, collection đã có, model đã tạo, image đã có) thì bỏ qua.
set -euo pipefail
export MSYS_NO_PATHCONV=1   # Git Bash: giữ nguyên /tmp/... (đường dẫn TRONG container)
cd "$(dirname "$0")/.."
B=bundle
HOST_OLLAMA=0; [ "${1:-}" = "--host-ollama" ] && HOST_OLLAMA=1
die() { echo "LỖI: $*" >&2; exit 1; }
rand() { od -An -N16 -tx1 /dev/urandom | tr -d ' \n'; }
wait_for() {  # wait_for <mô tả> <số giây> <lệnh...>
  local what=$1 secs=$2; shift 2
  for ((i = 0; i < secs; i += 3)); do "$@" > /dev/null 2>&1 && return 0; sleep 3; done
  die "$what chưa sẵn sàng sau ${secs}s"
}

for f in cv_matching.dump jobs.snapshot models/Modelfile.cv2job-core env.example SHA256SUMS; do
  [ -e "$B/$f" ] || die "thiếu $B/$f — chép thư mục bundle/ từ máy nhóm (docker/export_bundle.sh)"
done
echo "[1/7] Kiểm tra checksum bundle"
(cd "$B" && sha256sum -c --quiet SHA256SUMS) || die "bundle hỏng / chép thiếu"

echo "[2/7] .env"
[ -f .env ] || { cp "$B/env.example" .env; echo "  tạo .env từ bundle/env.example"; }
[ -z "$(tail -c1 .env)" ] || echo >> .env   # .env không kết thúc bằng xuống dòng -> dòng ghi thêm dính vào dòng cuối
grep -q '^DB_PASSWORD=.' .env || echo "DB_PASSWORD=$(rand)" >> .env
grep -q '^ADMIN_TOKEN=.' .env || { T=$(rand); echo "ADMIN_TOKEN=$T" >> .env; echo "  mã trang /admin: $T (lưu trong .env)"; }
PROFILES=(--profile qdrant)
if [ $HOST_OLLAMA = 0 ]; then
  PROFILES+=(--profile ollama)
  grep -q '^DOCKER_OLLAMA_URL=' .env || echo "DOCKER_OLLAMA_URL=http://ollama:11434/api/generate" >> .env
fi
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
if [ "${VRAM:-0}" -lt 6000 ] && ! grep -q '^CV2JOB_RERANK_DEVICE=' .env; then
  # GPU < 6 GB: cross-encoder trên GPU + LLM 3B làm Ollama "cudaMalloc failed: out of memory" -> rerank chạy CPU
  echo "CV2JOB_RERANK_DEVICE=cpu" >> .env; echo "  GPU ${VRAM} MiB < 6 GB -> rerank trên CPU (chừa VRAM cho LLM)"
fi
DB_USER=$(grep -E '^DB_USER=' .env | cut -d= -f2-); DB_USER=${DB_USER:-postgres}
# ghi vào .env: các lệnh docker compose sau này (tay hoặc job deploy) dùng cùng image GHCR
if [ -n "${CV2JOB_IMAGE:-}" ] && ! grep -q '^CV2JOB_IMAGE=' .env; then echo "CV2JOB_IMAGE=$CV2JOB_IMAGE" >> .env; fi
IMG=$(grep -E '^CV2JOB_IMAGE=' .env | cut -d= -f2- || true)

echo "[3/7] Postgres"
docker volume inspect pgdata > /dev/null 2>&1 || docker volume create pgdata > /dev/null
docker compose up -d db
wait_for "Postgres" 120 docker exec cvmatching_db pg_isready -U "$DB_USER" -d cv_matching
N=$(docker exec cvmatching_db psql -U "$DB_USER" -d cv_matching -tAc "SELECT count(*) FROM job_postings" 2>/dev/null || echo 0)
if [ "${N:-0}" -gt 0 ]; then
  echo "  đã có $N job — bỏ qua nạp dump"
else
  docker cp "$B/cv_matching.dump" cvmatching_db:/tmp/cv_matching.dump
  # cảnh báo "extension already exists" là bình thường; kiểm bằng số dòng bên dưới
  docker exec cvmatching_db pg_restore -U "$DB_USER" -d cv_matching --no-owner --no-privileges /tmp/cv_matching.dump || true
  docker exec cvmatching_db rm -f /tmp/cv_matching.dump
  N=$(docker exec cvmatching_db psql -U "$DB_USER" -d cv_matching -tAc "SELECT count(*) FROM job_postings")
  [ "$N" -gt 0 ] || die "nạp dump xong nhưng job_postings rỗng"
  echo "  nạp $N job"
fi

echo "[4/7] Qdrant"
docker compose --profile qdrant up -d vector-db
wait_for "Qdrant" 120 curl -sf 127.0.0.1:6333/readyz
if curl -sf 127.0.0.1:6333/collections/jobs > /dev/null; then
  echo "  collection jobs đã có — bỏ qua (job lệch luật metadata: nút 'Cập nhật metadata' ở /admin)"
else
  curl -sf -X POST "127.0.0.1:6333/collections/jobs/snapshots/upload?priority=snapshot&wait=true" \
    -F "snapshot=@$B/jobs.snapshot" > /dev/null || die "nạp snapshot Qdrant lỗi"
fi
echo "  Qdrant: $(curl -s -X POST 127.0.0.1:6333/collections/jobs/points/count -H 'Content-Type: application/json' \
  -d '{"exact":true}' | grep -o '"count":[0-9]*' | cut -d: -f2) job"

echo "[5/7] LLM (Ollama)"
if [ $HOST_OLLAMA = 1 ]; then
  echo "  dùng Ollama trên máy: cần 'ollama create cv2job-core -f bundle/models/Modelfile.cv2job-core' (sửa FROM tới file .gguf)"
else
  docker compose --profile ollama up -d ollama
  wait_for "Ollama" 120 docker exec cv2job_ollama ollama list
  if docker exec cv2job_ollama ollama list | grep -q '^cv2job-core'; then
    echo "  model cv2job-core đã có"
  else
    # đọc GGUF 1,9 GB qua bind mount Windows -> WSL2 bị "cannot allocate memory" -> docker cp vào container trước
    GGUF=$(grep -m1 '^FROM ' "$B/models/Modelfile.cv2job-core" | sed 's#^FROM /models/##')
    docker exec cv2job_ollama mkdir -p /root/.ollama/import
    docker cp "$B/models/$GGUF" "cv2job_ollama:/root/.ollama/import/$GGUF"
    sed "s#^FROM .*#FROM /root/.ollama/import/$GGUF#" "$B/models/Modelfile.cv2job-core" > "$B/models/Modelfile.container"
    docker cp "$B/models/Modelfile.container" cv2job_ollama:/root/.ollama/import/Modelfile
    docker exec cv2job_ollama ollama create cv2job-core -f /root/.ollama/import/Modelfile 2>&1 | tail -1
    docker exec cv2job_ollama rm -rf /root/.ollama/import   # model đã thành blob của Ollama
    docker exec cv2job_ollama ollama list | grep -q '^cv2job-core' || die "tạo model cv2job-core trong container lỗi"
  fi
fi

echo "[6/7] Image 4 service (app, retrieval, ingestion, llm)"
SVCS=(app retrieval ingestion); [ $HOST_OLLAMA = 0 ] && SVCS+=(ollama)
if [ -n "$IMG" ]; then
  docker compose "${PROFILES[@]}" pull "${SVCS[@]}" || die "kéo image $IMG lỗi — đã 'docker login ghcr.io' bằng PAT read:packages chưa?"
else
  ls docker/wheels/torch-2.6.0* > /dev/null 2>&1 || die "chưa có docker/wheels — tải theo docker/README.md, hoặc đặt CV2JOB_IMAGE để kéo từ GHCR"
  docker compose "${PROFILES[@]}" build "${SVCS[@]}"
fi

echo "[7/7] Khởi động"
docker compose "${PROFILES[@]}" up -d
echo "  chờ các service sẵn sàng (lần đầu retrieval tải bge-m3 ~2,2 GB)..."
wait_for "App" 1800 curl -sf 127.0.0.1:8000/api/health
echo
echo "XONG: http://127.0.0.1:8000   (admin: http://127.0.0.1:8000/admin, mã trong .env ADMIN_TOKEN)"
docker compose "${PROFILES[@]}" ps --format "table {{.Name}}\t{{.Status}}"
