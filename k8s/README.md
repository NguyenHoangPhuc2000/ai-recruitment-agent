# Kubernetes (bản tối thiểu)

Cùng thành phần với `docker-compose.yml`: app (FastAPI + agent) · Postgres pgvector · Qdrant · Redis · Ollama. Mỗi thành phần 1 replica. App giữ lượt chạy agent trong bộ nhớ tiến trình (`web/runs.py`), nên chưa scale ngang được.

```bash
kubectl apply -f k8s/namespace.yaml
kubectl -n cv2job create secret generic cv2job-secrets --from-literal=DB_PASSWORD=<mật khẩu> --from-literal=ADMIN_TOKEN=<mã admin>
kubectl apply -k k8s/
kubectl -n cv2job port-forward svc/app 8000:8000
```

Nạp dữ liệu lần đầu (PVC trống):
- Postgres: `pg_dump -Fc cv_matching > cv.dump` trên máy dev → `kubectl -n cv2job cp cv.dump postgres-0:/tmp/` → `kubectl -n cv2job exec postgres-0 -- pg_restore -U postgres -d cv_matching /tmp/cv.dump`
- Qdrant: snapshot collection `jobs` (`POST /collections/jobs/snapshots`) → upload vào pod `qdrant-0`, hoặc chạy lại `python -m embeddings.retrieval.qdrant_jobs` trỏ `QDRANT_URL` vào service qua port-forward.
- Ollama: `kubectl -n cv2job cp` file GGUF + Modelfile vào pod → `ollama create cv2job-core -f Modelfile`.

Cần node có GPU NVIDIA và NVIDIA device plugin cho `ollama` (`nvidia.com/gpu: 1`). App chạy được trên CPU (cross-encoder chậm hơn, 29–41 s/lượt). Prometheus của cụm đọc annotation `prometheus.io/*` của pod app; dashboard Grafana nằm ở `docker/monitoring/grafana/dashboards/cv2job.json`.

Đã kiểm: `kubectl kustomize k8s` dựng đủ 14 object. **Chưa** chạy thử trên cụm thật.
