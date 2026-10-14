"""
qdrant_jobs.py
---------------
Pipeline nạp job vào Qdrant (đề bài: Qdrant Vector Database) + tìm job cho CV:

  job (Postgres job_postings / crawler)
    -> job_sections: tách mục + trích metadata trong CÙNG một lượt đọc JD
    -> M3Encoder: bge-m3 MỘT lượt forward cho cả vector dense (CLS) lẫn sparse (lexical weights, sparse_linear.pt)
    -> Qdrant collection (mặc định "job_chunks"): mỗi đoạn = 1 point, named vectors "dense" (1024, cosine) + "sparse",
       payload = job_id, section, text + metadata của job (lọc được: market, lang, level, employment_type, ...)

Tìm kiếm (search_jobs): CV -> dense + sparse -> Qdrant Query API, hợp nhất dense/sparse theo trọng số (như hybrid
0,9/0,1 của Postgres: min-max mỗi nhánh rồi cộng có trọng số), gom theo job_id (điểm đoạn cao nhất) -> top-K job.
Nhánh sparse thay cho Postgres FTS (từ khoá có trọng số do bge-m3 học, không cần stopword / tsvector).

CHẠY nạp (từ src/, cần Postgres + Qdrant: docker compose --profile qdrant up -d vector-db):
  python -m embeddings.qdrant_jobs ingest --job-ids-file <json> --collection job_chunks_eval
  python -m embeddings.qdrant_jobs ingest --limit 1000                     # job đầu bảng
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from typing import Dict, Iterable, List, Optional

import numpy as np

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_JOB_COLLECTION", "job_chunks")
DENSE_DIM = 1024
_NS = uuid.UUID("6f1f1b2e-6c43-4b8e-9a51-7f2a1a9e0c11")  # id point ổn định theo (job_id, số thứ tự đoạn)


class M3Encoder:
    """bge-m3 dense + sparse trong 1 lượt forward (giống BGEM3FlagModel của FlagEmbedding, không cần cài thêm)."""

    def __init__(self, device: Optional[str] = None, max_length: int = 512, fp16: bool = True):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        name = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if (fp16 and self.device == "cuda") else torch.float32
        self.model = AutoModel.from_pretrained(name, torch_dtype=dtype).to(self.device).eval()
        self.sparse = torch.nn.Linear(DENSE_DIM, 1)
        self.sparse.load_state_dict(torch.load(hf_hub_download(name, "sparse_linear.pt"), map_location="cpu",
                                               weights_only=True))
        self.sparse = self.sparse.to(self.device, dtype=dtype).eval()
        self.max_length = max_length
        self.skip = {self.tok.cls_token_id, self.tok.eos_token_id, self.tok.pad_token_id, self.tok.unk_token_id}

    def encode(self, texts: List[str], batch_size: int = 16) -> tuple:
        """(dense [n, 1024] chuẩn hoá, sparse [ {token_id: weight} ]). Văn bản dài sắp theo độ dài để ít đệm."""
        import torch

        order = np.argsort([-len(t) for t in texts])
        dense = np.zeros((len(texts), DENSE_DIM), dtype=np.float32)
        sparse: List[Dict[int, float]] = [None] * len(texts)
        with torch.inference_mode():
            for s in range(0, len(texts), batch_size):
                idx = order[s:s + batch_size]
                enc = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state
                d = torch.nn.functional.normalize(h[:, 0].float(), dim=-1)
                w = torch.relu(self.sparse(h)).squeeze(-1).float() * enc["attention_mask"]
                dense[idx] = d.cpu().numpy()
                ids, ws = enc["input_ids"].cpu().numpy(), w.cpu().numpy()
                for r, i in enumerate(idx):
                    out: Dict[int, float] = {}
                    for t, v in zip(ids[r], ws[r]):
                        if v > 0 and t not in self.skip and v > out.get(int(t), 0.0):
                            out[int(t)] = float(v)
                    sparse[i] = out
        return dense, sparse


def client():
    from qdrant_client import QdrantClient

    return QdrantClient(url=QDRANT_URL, timeout=60)


def ensure_collection(qc, name: str, recreate: bool = False) -> None:
    from qdrant_client import models as m

    if recreate and qc.collection_exists(name):
        qc.delete_collection(name)
    if qc.collection_exists(name):
        return
    qc.create_collection(
        name,
        vectors_config={"dense": m.VectorParams(size=DENSE_DIM, distance=m.Distance.COSINE,
                                                 hnsw_config=m.HnswConfigDiff(m=16, ef_construct=128))},
        sparse_vectors_config={"sparse": m.SparseVectorParams(modifier=None)},
    )
    for field, kind in (("job_id", m.PayloadSchemaType.KEYWORD), ("section", m.PayloadSchemaType.KEYWORD),
                        ("market", m.PayloadSchemaType.KEYWORD), ("lang", m.PayloadSchemaType.KEYWORD),
                        ("experience", m.PayloadSchemaType.KEYWORD), ("employment_type", m.PayloadSchemaType.KEYWORD),
                        ("work_mode", m.PayloadSchemaType.KEYWORD), ("date_posted", m.PayloadSchemaType.DATETIME)):
        qc.create_payload_index(name, field, kind)


def job_points(job: Dict, chunk_mode: str = "section"):
    """(texts, payloads) cho các đoạn của 1 job — tách mục + metadata trong một lượt."""
    from job_sections import chunk_job, extract_metadata, parse_salary_column, split_sections

    secs = split_sections(job.get("description") or "")
    meta = extract_metadata(job.get("title") or "", job.get("description") or "", secs)
    base = {"job_id": str(job["job_id"]), "title": job.get("title"), "company": job.get("company"),
            "experience": job.get("experience"), "location": job.get("location"), "source": job.get("source"),
            "market": "vn" if job.get("source") in ("itviec", "vietnamworks") else "intl", "lang": job.get("lang"),
            "date_posted": job.get("date_posted") or None, **{k: v for k, v in meta.items() if k != "salary"}}
    sal = parse_salary_column(job.get("salary")) if base["market"] == "vn" else meta.get("salary")
    if sal:
        base.update({f"salary_{k}": v for k, v in sal.items()})
    chunks = chunk_job(job.get("title") or "", job.get("description") or "", chunk_mode)
    return [c["text"] for c in chunks], [{**base, "section": c["section"], "chunk": i, "text": c["text"]}
                                        for i, c in enumerate(chunks)]


def ingest(jobs: Iterable[Dict], collection: str = COLLECTION, chunk_mode: str = "section", recreate: bool = False,
           encoder: Optional[M3Encoder] = None, batch_jobs: int = 64) -> Dict:
    """Tách + metadata + nhúng + upsert. Trả số job / đoạn / thời gian từng phần."""
    from qdrant_client import models as m

    qc = client()
    ensure_collection(qc, collection, recreate)
    enc = encoder or M3Encoder()
    stats = {"jobs": 0, "chunks": 0, "prep_s": 0.0, "encode_s": 0.0, "upsert_s": 0.0}
    buf: List[Dict] = []

    def flush():
        t = time.perf_counter()
        texts, payloads = [], []
        for j in buf:
            tx, pl = job_points(j, chunk_mode)
            texts += tx
            payloads += pl
        stats["prep_s"] += time.perf_counter() - t
        t = time.perf_counter()
        dense, sparse = enc.encode(texts)
        stats["encode_s"] += time.perf_counter() - t
        t = time.perf_counter()
        pts = [m.PointStruct(id=str(uuid.uuid5(_NS, f"{p['job_id']}|{chunk_mode}|{p['chunk']}")),
                             vector={"dense": d.tolist(),
                                     "sparse": m.SparseVector(indices=list(s), values=list(s.values()))},
                             payload=p) for d, s, p in zip(dense, sparse, payloads)]
        qc.upsert(collection, pts, wait=True)
        stats["upsert_s"] += time.perf_counter() - t
        stats["jobs"] += len(buf)
        stats["chunks"] += len(pts)
        buf.clear()

    for j in jobs:
        buf.append(j)
        if len(buf) >= batch_jobs:
            flush()
            print(f"[qdrant] {stats['jobs']} job, {stats['chunks']} đoạn", flush=True)
    if buf:
        flush()
    return stats


def _minmax(x: Dict[str, float]) -> Dict[str, float]:
    if not x:
        return {}
    lo, hi = min(x.values()), max(x.values())
    return {k: (v - lo) / (hi - lo + 1e-4) for k, v in x.items()}


def search_jobs(dense_q: np.ndarray, sparse_q: Dict[int, float], k: int = 10, pool: int = 200,
                dense_w: float = 0.9, collection: str = COLLECTION, qfilter=None, qc=None) -> List[Dict]:
    """Top-k job: mỗi nhánh lấy `pool` đoạn, gộp theo job (điểm đoạn cao nhất), min-max trong nhánh, cộng có trọng số
    (như weighted hybrid của search.py). Trả [{job_id, score, dense, sparse, section}]."""
    from qdrant_client import models as m

    qc = qc or client()
    res_d = qc.query_points(collection, query=dense_q.tolist(), using="dense", limit=pool, query_filter=qfilter,
                            with_payload=["job_id", "section"]).points
    best_d, sec = {}, {}
    for p in res_d:
        j = p.payload["job_id"]
        if p.score > best_d.get(j, -1):
            best_d[j], sec[j] = p.score, p.payload["section"]
    best_s = {}
    if dense_w < 1 and sparse_q:
        res_s = qc.query_points(collection, query=m.SparseVector(indices=list(sparse_q), values=list(sparse_q.values())),
                                using="sparse", limit=pool, query_filter=qfilter, with_payload=["job_id"]).points
        for p in res_s:
            j = p.payload["job_id"]
            best_s[j] = max(best_s.get(j, 0.0), p.score)
    nd, ns = _minmax(best_d), _minmax(best_s)
    score = {j: dense_w * nd.get(j, 0.0) + (1 - dense_w) * ns.get(j, 0.0) for j in set(nd) | set(ns)}
    top = sorted(score, key=lambda j: -score[j])[:k]
    return [{"job_id": j, "score": score[j], "dense": best_d.get(j), "sparse": best_s.get(j), "section": sec.get(j)}
            for j in top]


def _jobs_from_db(ids: Optional[List[str]] = None, limit: Optional[int] = None) -> List[Dict]:
    import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
    from db import get_db_connection

    cols = "job_id, title, company, experience, description, location, salary, source, lang, date_posted"
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            if ids is not None:
                cur.execute(f"SELECT {cols} FROM job_postings WHERE job_id = ANY(%s);", (ids,))
            else:
                cur.execute(f"SELECT {cols} FROM job_postings ORDER BY id LIMIT %s;", (limit,))
            names = [c.strip() for c in cols.split(",")]
            return [dict(zip(names, r)) for r in cur.fetchall()]
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("ingest")
    g.add_argument("--job-ids-file", help="json: danh sách job_id (vd tập con 10k của eval)")
    g.add_argument("--limit", type=int, default=1000)
    g.add_argument("--collection", default=COLLECTION)
    g.add_argument("--chunk-mode", choices=("section", "window", "whole"), default="section")
    g.add_argument("--recreate", action="store_true")
    a = ap.parse_args()
    ids = json.load(open(a.job_ids_file, encoding="utf-8")) if a.job_ids_file else None
    jobs = _jobs_from_db(ids, a.limit)
    t = time.perf_counter()
    st = ingest(jobs, a.collection, a.chunk_mode, a.recreate)
    print(json.dumps({**st, "total_s": round(time.perf_counter() - t, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
