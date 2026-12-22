#!/usr/bin/env bash
# Xuất dữ liệu để máy khác chạy bằng docker/bootstrap.sh (chạy trên máy đã có dữ liệu, từ thư mục gốc repo, Git Bash):
#   bash docker/export_bundle.sh            -> bundle/ (~3 GB): cv_matching.dump, jobs.snapshot, models/, env.example
# Chép cả thư mục bundle/ sang thư mục gốc repo ở máy kia. KHÔNG chứa secret: env.example bỏ mọi khoá *PASSWORD*,
# *TOKEN*, *KEY*, *SECRET* của .env.
set -euo pipefail
export MSYS_NO_PATHCONV=1   # Git Bash: giữ nguyên /tmp/... (đường dẫn TRONG container)
cd "$(dirname "$0")/.."
B=bundle
GGUF=data/models/qwen2.5-3b-core_v2-q4_k_m.gguf
DB_USER=$(grep -E '^DB_USER=' .env | cut -d= -f2- || true); DB_USER=${DB_USER:-postgres}
QDRANT=${QDRANT:-http://localhost:6333}
mkdir -p "$B/models"

echo "[1/4] Postgres -> $B/cv_matching.dump"
docker exec cvmatching_db pg_dump -U "$DB_USER" -Fc -f /tmp/cv_matching.dump cv_matching
docker cp cvmatching_db:/tmp/cv_matching.dump "$B/cv_matching.dump"
docker exec cvmatching_db rm -f /tmp/cv_matching.dump

echo "[2/4] Qdrant collection jobs -> $B/jobs.snapshot"
STALE=$(curl -s -X POST "$QDRANT/collections/jobs/points/count" -H 'Content-Type: application/json' \
  -d "{\"exact\":true,\"filter\":{\"must_not\":[{\"key\":\"meta_version\",\"match\":{\"value\":\"$(grep -oP '^META_VERSION = "\K[^"]+' src/embeddings/job_sections.py)\"}}]}}" \
  | python -c "import json,sys;print(json.load(sys.stdin)['result']['count'])")
[ "$STALE" = "0" ] || echo "  CẢNH BÁO: $STALE job metadata theo luật cũ — chạy refresh-meta (hoặc nút /admin) trước khi xuất"
SNAP=$(curl -s -X POST "$QDRANT/collections/jobs/snapshots?wait=true" | python -c "import json,sys;print(json.load(sys.stdin)['result']['name'])")
curl -sf -o "$B/jobs.snapshot" "$QDRANT/collections/jobs/snapshots/$SNAP"
curl -s -X DELETE "$QDRANT/collections/jobs/snapshots/$SNAP" > /dev/null   # bản trong volume không cần nữa

echo "[3/4] Model LLM lõi -> $B/models/"
# hard link: không tốn thêm dung lượng nếu cùng ổ đĩa (ổ khác thì ln lỗi -> chép)
ln -f "$GGUF" "$B/models/" 2>/dev/null || cp "$GGUF" "$B/models/"
sed "s#^FROM .*#FROM /models/$(basename "$GGUF")#" src/finetune/Modelfile.cv2job-core-v2 > "$B/models/Modelfile.cv2job-core-v2"

echo "[4/4] env.example (không có secret) + SHA256SUMS"
grep -vE '^[A-Za-z_]*(PASSWORD|TOKEN|KEY|SECRET)[A-Za-z_]*=' .env > "$B/env.example"
(cd "$B" && sha256sum cv_matching.dump jobs.snapshot "models/$(basename "$GGUF")" > SHA256SUMS)
du -sh "$B"/* "$B"/models/*
echo "Xong. Chép thư mục $B/ sang thư mục gốc repo ở máy kia rồi chạy: bash docker/bootstrap.sh"
