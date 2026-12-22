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

Agent dùng collection "jobs" = 1 vector / job (--chunk-mode whole, 1024 token): eval_chunking cho thấy chia đoạn
không hơn nhúng nguyên bài (whole+sparse c_nDCG@10 0,668 = whole). hybrid_search() = điểm vào cho agent/graph/job_nodes.

CHẠY nạp (từ src/, cần Postgres + Qdrant: docker compose --profile qdrant up -d vector-db):
  python -m embeddings.retrieval.qdrant_jobs ingest --limit 200000 --chunk-mode whole --collection jobs --recreate  # agent
  python -m embeddings.retrieval.qdrant_jobs ingest --job-ids-file <json> --collection job_chunks_eval
  python -m embeddings.retrieval.qdrant_jobs refresh-meta [--all]      # metadata theo luật hiện tại (job_sections.META_VERSION)
                                                             # cho point đã nạp, KHÔNG nhúng lại; mặc định chỉ point cũ
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from functools import lru_cache
from typing import Dict, Iterable, List, Optional

import numpy as np

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_JOB_COLLECTION", "jobs")
DENSE_DIM = 1024
_NS = uuid.UUID("6f1f1b2e-6c43-4b8e-9a51-7f2a1a9e0c11")  # id point ổn định theo (job_id, số thứ tự đoạn)


class M3Encoder:
    """bge-m3 dense + sparse trong 1 lượt forward (giống BGEM3FlagModel của FlagEmbedding, không cần cài thêm)."""

    def __init__(self, device: Optional[str] = None, max_length: int = 512, fp16: bool = True, st_model=None):
        """st_model: SentenceTransformer bge-m3 đã nạp (embedding.get_model) -> dùng chung trọng số, không nạp lần 2."""
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        name = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
        if st_model is not None:
            self.device = str(st_model.device)
            self.tok, self.model = st_model[0].tokenizer, st_model[0].auto_model.eval()
            dtype = next(self.model.parameters()).dtype
        else:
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
        # máy 8 GB RAM chạy chung Ollama + agent: vector gốc trên đĩa, int8 trong RAM (Qdrant 808 -> 294 MB; điểm
        # cosine lệch ~0,002, top-5 cùng tập — đo 2026-10-14). Bỏ on_disk/quantization nếu RAM dư.
        vectors_config={"dense": m.VectorParams(size=DENSE_DIM, distance=m.Distance.COSINE, on_disk=True,
                                                 hnsw_config=m.HnswConfigDiff(m=16, ef_construct=128))},
        sparse_vectors_config={"sparse": m.SparseVectorParams(modifier=None, index=m.SparseIndexParams(on_disk=True))},
        quantization_config=m.ScalarQuantization(scalar=m.ScalarQuantizationConfig(
            type=m.ScalarType.INT8, quantile=0.99, always_ram=True)),
    )
    for field, kind in (("job_id", m.PayloadSchemaType.KEYWORD), ("section", m.PayloadSchemaType.KEYWORD),
                        ("market", m.PayloadSchemaType.KEYWORD), ("lang", m.PayloadSchemaType.KEYWORD),
                        ("experience", m.PayloadSchemaType.KEYWORD), ("employment_type", m.PayloadSchemaType.KEYWORD),
                        ("work_mode", m.PayloadSchemaType.KEYWORD), ("date_posted", m.PayloadSchemaType.DATETIME),
                        ("meta_version", m.PayloadSchemaType.KEYWORD), ("education", m.PayloadSchemaType.KEYWORD),
                        ("salary_currency", m.PayloadSchemaType.KEYWORD)):
        qc.create_payload_index(name, field, kind)


def job_points(job: Dict, chunk_mode: str = "section"):
    """(texts, payloads) cho các đoạn của 1 job — tách mục + metadata trong một lượt."""
    from job_sections import META_VERSION, chunk_job, extract_metadata, parse_salary_column, split_sections

    secs = split_sections(job.get("description") or "")
    meta = extract_metadata(job.get("title") or "", job.get("description") or "", secs)
    # duplicates: tin trùng đã gộp trước khi nạp (main -> agent/dedupe.py), chỉ đại diện có point
    base = {"job_id": str(job["job_id"]), "duplicates": job.get("duplicates") or [], "title": job.get("title"), "company": job.get("company"),
            "experience": job.get("experience"), "location": job.get("location"), "source": job.get("source"),
            "market": "vn" if job.get("source") in ("itviec", "vietnamworks") else "intl", "lang": job.get("lang"),
            "date_posted": job.get("date_posted") or None, **{k: v for k, v in meta.items() if k != "salary"},
            "meta_version": META_VERSION}
    # VN: cột lương của trang trước; cột "Thương lượng" / "You'll love it" -> lương ghi trong mô tả (vd "17-25 triệu")
    sal = (parse_salary_column(job.get("salary")) or meta.get("salary")) if base["market"] == "vn" else meta.get("salary")
    if sal:
        base.update({f"salary_{k}": v for k, v in sal.items()})
    chunks = chunk_job(job.get("title") or "", job.get("description") or "", chunk_mode)
    return [c["text"] for c in chunks], [{**base, "section": c["section"], "chunk": i, "text": c["text"]}
                                        for i, c in enumerate(chunks)]


def existing_job_ids(qc, collection: str) -> set:
    """job_id đã nạp (checkpoint). Lô upsert có wait=True nên job đã có point = đã nạp đủ các đoạn."""
    ids, offset = set(), None
    while True:
        pts, offset = qc.scroll(collection, limit=10000, offset=offset, with_payload=["job_id"], with_vectors=False)
        ids.update(p.payload["job_id"] for p in pts)
        if offset is None:
            return ids


def ingest(jobs: Iterable[Dict], collection: str = COLLECTION, chunk_mode: str = "section", recreate: bool = False,
           encoder: Optional[M3Encoder] = None, batch_jobs: int = 64, skip_existing: bool = True) -> Dict:
    """Tách + metadata + nhúng + upsert. Trả số job / đoạn / thời gian từng phần.
    Checkpoint: không --recreate thì bỏ qua job_id đã có trong collection (chạy lại sau khi bị ngắt = nạp tiếp).
    skip_existing=False: ghi đè (job vừa sửa — sync_jobs). Tin trùng gộp trước khi gọi (main)."""
    from qdrant_client import models as m

    qc = client()
    ensure_collection(qc, collection, recreate)
    done = existing_job_ids(qc, collection) if skip_existing and not recreate else set()
    jobs = [j for j in jobs if str(j["job_id"]) not in done]
    if not jobs:
        return {"jobs": 0, "chunks": 0, "skipped_existing": len(done)}
    # whole: 1024 token như vector pgvector (cos = 1,0 đo trong eval_chunking); batch nhỏ cho VRAM 4 GB
    enc = encoder or M3Encoder(max_length=1024 if chunk_mode == "whole" else 512)
    bs = 8 if chunk_mode == "whole" else 16
    stats = {"jobs": 0, "chunks": 0, "skipped_existing": len(done), "prep_s": 0.0, "encode_s": 0.0, "upsert_s": 0.0}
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
        dense, sparse = enc.encode(texts, batch_size=bs)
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


# Khoá payload do luật job_sections sinh ra (job_points); refresh_metadata chỉ đụng các khoá này
META_KEYS = ("employment_type", "work_mode", "years_required", "education", "sections", "salary_min", "salary_max",
             "salary_currency", "salary_period", "meta_version")


def _stale_filter():
    from job_sections import META_VERSION
    from qdrant_client import models as m

    return m.Filter(must_not=[m.FieldCondition(key="meta_version", match=m.MatchValue(value=META_VERSION))])


def stale_meta_count(collection: str = COLLECTION) -> int:
    """Số point có metadata theo luật cũ (meta_version khác hoặc chưa có)."""
    return client().count(collection, count_filter=_stale_filter(), exact=True).count


def _retry(fn, tries: int = 4):
    """Qdrant bận (đang tối ưu segment sau nhiều lần ghi) có thể timeout 60 s: thử lại, chờ tăng dần."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"[qdrant] {type(e).__name__}: {e} — thử lại sau {10 * (i + 1)} s", flush=True)
            time.sleep(10 * (i + 1))


def refresh_metadata(collection: str = COLLECTION, only_stale: bool = True, batch: int = 500,
                     progress=None) -> Dict[str, int]:
    """Tính lại metadata (job_sections) từ Postgres cho point đã nạp, ghi đè bằng set_payload — không nhúng lại.
    Khoá luật mới không còn trả (vd "contract" bắt nhầm trước đây) bị delete_payload, không để sót giá trị cũ.
    Point có job_id không còn trong Postgres: giữ nguyên, đếm vào missing_in_pg. progress(n_done) sau mỗi lô."""
    from qdrant_client import models as m

    qc = client()
    for field in ("meta_version", "education", "salary_currency"):  # collection nạp trước khi có các index này
        try:
            qc.create_payload_index(collection, field, m.PayloadSchemaType.KEYWORD)
        except Exception:
            pass
    flt = _stale_filter() if only_stale else None
    stats = {"points": 0, "jobs": 0, "missing_in_pg": 0, "keys_deleted": 0}
    offset = None
    while True:
        # lọc stale + phân trang theo id: point vừa cập nhật rời bộ lọc, offset (id kế tiếp) vẫn đúng
        pts, offset = _retry(lambda: qc.scroll(collection, scroll_filter=flt, limit=batch, offset=offset,
                                               with_payload=["job_id"], with_vectors=False))
        by: Dict[str, List] = {}
        for p in pts:
            by.setdefault(str(p.payload["job_id"]), []).append(p.id)
        jobs = {str(j["job_id"]): j for j in _jobs_from_db(list(by))} if by else {}
        ops = []
        for jid, pids in by.items():
            if jid not in jobs:
                stats["missing_in_pg"] += len(pids)
                continue
            meta = {k: v for k, v in job_points(jobs[jid], "whole")[1][0].items() if k in META_KEYS}
            keep = {k: v for k, v in meta.items() if v is not None}
            drop = [k for k in META_KEYS if k not in keep]
            ops.append(m.SetPayloadOperation(set_payload=m.SetPayload(payload=keep, points=pids)))
            if drop:
                ops.append(m.DeletePayloadOperation(delete_payload=m.DeletePayload(keys=drop, points=pids)))
                stats["keys_deleted"] += len(drop) * len(pids)
            stats["jobs"] += 1
            stats["points"] += len(pids)
        if ops:
            _retry(lambda: qc.batch_update_points(collection, ops, wait=True))  # ghi lại cùng giá trị: an toàn
        if progress:
            progress(stats["points"] + stats["missing_in_pg"])
        if offset is None:
            return stats


def _minmax(x: Dict[str, float]) -> Dict[str, float]:
    if not x:
        return {}
    lo, hi = min(x.values()), max(x.values())
    return {k: (v - lo) / (hi - lo + 1e-4) for k, v in x.items()}


def search_jobs(dense_q: np.ndarray, sparse_q: Dict[int, float], k: int = 10, pool: int = 200,
                dense_w: float = 0.9, collection: str = COLLECTION, qfilter=None, qc=None,
                group_by: str = "job_id") -> List[Dict]:
    """Top-k: mỗi nhánh lấy `pool` job (Qdrant group_by job_id: đoạn cao nhất đại diện job), min-max trong nhánh,
    cộng có trọng số (như weighted hybrid của search.py). Trả [{job_id, score, dense, sparse, section, duplicates}]."""
    from qdrant_client import models as m

    qc = qc or client()

    def branch(query, using):
        res = qc.query_points_groups(collection, query=query, using=using, group_by=group_by, limit=pool,
                                     group_size=1, query_filter=qfilter, with_payload=["job_id", "section", "duplicates"]).groups
        return {g.id: g.hits[0] for g in res}

    hit_d = branch(dense_q.tolist(), "dense")
    hit_s = (branch(m.SparseVector(indices=list(sparse_q), values=list(sparse_q.values())), "sparse")
             if dense_w < 1 and sparse_q else {})
    nd = _minmax({g: p.score for g, p in hit_d.items()})
    ns = _minmax({g: p.score for g, p in hit_s.items()})
    score = {g: dense_w * nd.get(g, 0.0) + (1 - dense_w) * ns.get(g, 0.0) for g in set(nd) | set(ns)}
    top = sorted(score, key=lambda g: -score[g])[:k]
    return [{"job_id": (hit_d.get(g) or hit_s[g]).payload["job_id"], "score": score[g],
             "dense": hit_d[g].score if g in hit_d else None, "sparse": hit_s[g].score if g in hit_s else None,
             "section": (hit_d.get(g) or hit_s[g]).payload.get("section"),
             "duplicates": (hit_d.get(g) or hit_s[g]).payload.get("duplicates") or []} for g in top]


def qdrant_filter(filters: Optional[Dict]):
    """Bộ lọc người dùng (như search._filter_sql: market, lang, level, max_age_days; thêm metadata job_sections:
    employment_type, work_mode, education = bằng cao nhất của ứng viên, has_salary) -> Filter của Qdrant.
    Cùng nghĩa với job_sections.meta_matches (dùng cho pgvector dự phòng)."""
    from datetime import date, timedelta

    from qdrant_client import models as m

    f = filters or {}
    must, should = [], []
    if f.get("market") in ("vn", "intl"):
        must.append(m.FieldCondition(key="market", match=m.MatchValue(value=f["market"])))
    if f.get("lang") == "vi":
        must.append(m.FieldCondition(key="lang", match=m.MatchValue(value="vi")))
    elif f.get("lang") == "en":  # LinkedIn không có cột lang -> coi là tiếng Anh
        should = [m.FieldCondition(key="lang", match=m.MatchValue(value="en")),
                  m.FieldCondition(key="market", match=m.MatchValue(value="intl"))]
    if f.get("level"):
        must.append(m.FieldCondition(key="experience", match=m.MatchValue(value=f["level"])))
    if f.get("max_age_days"):
        since = (date.today() - timedelta(days=int(f["max_age_days"]))).isoformat()
        must.append(m.FieldCondition(key="date_posted", range=m.DatetimeRange(gte=since)))
    for key in ("employment_type", "work_mode"):  # chỉ tin ghi rõ
        if f.get(key):
            must.append(m.FieldCondition(key=key, match=m.MatchValue(value=f[key])))
    if f.get("education"):  # job không ghi bằng, hoặc ghi bằng <= bằng của ứng viên
        from job_sections import edu_allowed

        must.append(m.Filter(should=[m.FieldCondition(key="education", match=m.MatchAny(any=list(edu_allowed(f["education"])))),
                                     m.IsEmptyCondition(is_empty=m.PayloadField(key="education"))]))
    if f.get("has_salary"):
        must.append(m.Filter(must_not=[m.IsEmptyCondition(is_empty=m.PayloadField(key="salary_currency"))]))
    return m.Filter(must=must or None, should=should or None) if (must or should) else None


_enc: Optional[M3Encoder] = None


def _encoder() -> M3Encoder:
    """M3Encoder dùng chung trọng số bge-m3 với embedding.get_model (không nạp model lần 2)."""
    global _enc
    import agent.graph.nodes  # noqa: F401  (sys.path cho embeddings/)
    from config import settings
    from embedding import get_model

    if _enc is None:
        _enc = M3Encoder(max_length=settings.max_seq_length, st_model=get_model())
    return _enc


@lru_cache(maxsize=32)
def encode_query(query: str) -> tuple:
    """(dense, sparse) từ MỘT lượt nhúng text có instruction: eval_chunking "whole+sparse 1pass" nDCG@10 0,670 vs
    0,658 khi sparse lấy từ text trơn (lượt thứ 2), CPU 4,9 -> 2,5 s/query (đo 2026-10-14). Cache: chạy lại cùng CV /
    web warm-up không nhúng lại."""
    from config import settings

    dense, sparse = _encoder().encode([settings.embedding_instruction + query], batch_size=1)
    return dense[0], sparse[0]


def sync_jobs(job_ids: List[str], collection: str = COLLECTION) -> int:
    """Job vừa thêm / sửa trong Postgres (admin, crawler, nút "cập nhật Vector DB") -> upsert vào Qdrant, cùng
    job_points + encoder như lúc nạp (whole). Id point ổn định theo job_id nên nạp lại = ghi đè."""
    if not job_ids:
        return 0
    from retrieval_client import post, url

    if url():
        return post("/jobs/sync", {"job_ids": [str(i) for i in job_ids], "collection": collection})["n"]
    jobs = _jobs_from_db(list(job_ids))
    for j, dups in zip(jobs, _archived_duplicates([str(j["job_id"]) for j in jobs])):
        j["duplicates"] = dups  # ghi đè point không làm mất số "tin tương tự"
    # shortcut: không gộp tin trùng với job đã có trong Qdrant (dedupe chỉ chạy khi nạp lại cả collection)
    n = ingest(jobs, collection, "whole", encoder=_encoder(), batch_jobs=8, skip_existing=False)["jobs"]
    from redis_cache import clear

    clear("search")  # kết quả tìm kiếm đã cache có thể thiếu job vừa thêm / sửa
    return n


def delete_jobs(job_ids: List[str], collection: str = COLLECTION) -> None:
    from retrieval_client import post, url

    if url():
        post("/jobs/delete", {"job_ids": [str(i) for i in job_ids], "collection": collection})
        return
    from qdrant_client import models as m

    client().delete(collection, m.FilterSelector(filter=m.Filter(must=[
        m.FieldCondition(key="job_id", match=m.MatchAny(any=[str(i) for i in job_ids]))])), wait=True)
    from redis_cache import clear

    clear("search")


def hybrid_search(query: str, k: int = 10, filters: Optional[Dict] = None, collection: str = COLLECTION) -> List[Dict]:
    """Thay search.weighted_hybrid_search_top_k cho agent: cùng khoá trả về (title, company, experience, description,
    hybrid_score, in_semantic, in_keyword, semantic_sim); nhánh keyword = sparse bge-m3. Tin trùng đã gộp lúc nạp
    (chỉ đại diện có trong Qdrant, bản sao ở "duplicates"). Chi tiết job đọc từ Postgres. Cache Redis khi có REDIS_URL.
    Có RETRIEVAL_URL -> gọi service retrieval (cache nằm ở service)."""
    from retrieval_client import post, url

    if url():
        return post("/search", {"query": query, "k": k, "filters": filters, "collection": collection})
    from redis_cache import cached

    return cached("search", [query, k, filters, collection], lambda: _hybrid_search(query, k, filters, collection))


def search_and_embed(query: str, k: int = 10, filters: Optional[Dict] = None, texts: List[str] = (),
                     collection: str = COLLECTION) -> tuple:
    """(hybrid_search, vector dense của `texts` như embedding.encode_documents) trong CÙNG một lời gọi service: máy thiếu
    RAM nạp lại trọng số bge-m3 từ swap ~12–18 s MỖI lời gọi, dù chỉ vài cụm (đo 2026-10-27). vectors = None khi không
    có RETRIEVAL_URL hoặc service cũ chưa biết trường "embed" -> người gọi tự encode như cũ."""
    from retrieval_client import post, url

    if not (texts and url()):
        return hybrid_search(query, k, filters, collection), None
    out = post("/search", {"query": query, "k": k, "filters": filters, "collection": collection, "embed": list(texts)})
    if isinstance(out, list):
        return out, None
    return out["jobs"], np.asarray(out["vectors"], dtype=np.float32)


def _hybrid_search(query: str, k: int, filters: Optional[Dict], collection: str) -> List[Dict]:
    from config import settings

    dense, sparse = encode_query(query)
    hits = search_jobs(dense, sparse, k=k, pool=max(100, k), dense_w=settings.semantic_weight,
                       collection=collection, qfilter=qdrant_filter(filters))
    rows = {j["job_id"]: j for j in _jobs_from_db([h["job_id"] for h in hits])}
    return [{**{c: rows[h["job_id"]][c] for c in ("job_id", "title", "company", "experience", "description")},
             "hybrid_score": h["score"], "in_semantic": h["dense"] is not None, "in_keyword": h["sparse"] is not None,
             "semantic_sim": h["dense"], "duplicates": h["duplicates"]} for h in hits if h["job_id"] in rows]


def _jobs_from_db(ids: Optional[List[str]] = None, limit: Optional[int] = None) -> List[Dict]:
    import agent.graph.nodes  # noqa: F401  (sys.path cho embeddings/)
    from db import get_db_connection

    cols = "job_id, title, company, experience, description, location, salary, source, lang, date_posted"
    conn = get_db_connection()
    if not conn:
        raise ConnectionError("Postgres không kết nối được (get_db_connection trả None)")
    try:
        with conn.cursor() as cur:
            if ids is not None:
                cur.execute(f"SELECT {cols} FROM job_postings WHERE job_id = ANY(%s) ORDER BY id;", (ids,))
            else:
                cur.execute(f"SELECT {cols} FROM job_postings ORDER BY id LIMIT %s;", (limit,))
            names = [c.strip() for c in cols.split(",")]
            return [dict(zip(names, r)) for r in cur.fetchall()]
    finally:
        conn.close()


def _archived_duplicates(ids: List[str]) -> List[List[Dict]]:
    """Bản sao của từng job trong job_postings_dup (gộp trùng 2026-10-14); bảng chưa có -> danh sách rỗng."""
    import agent.graph.nodes  # noqa: F401  (sys.path cho embeddings/)
    from db import get_db_connection

    conn = get_db_connection()
    if not conn:
        raise ConnectionError("Postgres không kết nối được (get_db_connection trả None)")
    by: Dict[str, List[Dict]] = {}
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('job_postings_dup') IS NOT NULL;")
            if cur.fetchone()[0]:
                cur.execute("SELECT rep_job_id, job_id, title, company FROM job_postings_dup "
                            "WHERE rep_job_id = ANY(%s) ORDER BY id;", (ids,))
                for rep, jid, title, company in cur.fetchall():
                    by.setdefault(rep, []).append({"job_id": jid, "title": title, "company": company})
    finally:
        conn.close()
    return [by.get(i, []) for i in ids]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("ingest")
    g.add_argument("--job-ids-file", help="json: danh sách job_id (vd tập con 10k của eval)")
    g.add_argument("--limit", type=int, default=1000)
    g.add_argument("--collection", default=COLLECTION)
    g.add_argument("--chunk-mode", choices=("section", "window", "whole"), default="whole")
    g.add_argument("--recreate", action="store_true")
    g.add_argument("--keep-duplicates", action="store_true", help="nạp cả tin trùng (mặc định gộp trước khi nạp)")
    r = sub.add_parser("refresh-meta", help="metadata theo luật hiện tại cho point đã nạp (không nhúng lại)")
    r.add_argument("--collection", default=COLLECTION)
    r.add_argument("--all", action="store_true", help="mọi point (mặc định chỉ point có meta_version cũ)")
    a = ap.parse_args()
    import agent.graph.nodes  # noqa: F401  (sys.path cho embeddings/: job_sections, db — chạy bằng python -m)

    if a.cmd == "refresh-meta":
        t = time.perf_counter()
        before = stale_meta_count(a.collection)
        st = refresh_metadata(a.collection, only_stale=not a.all,
                              progress=lambda n: print(f"[qdrant] refresh-meta {n} point", flush=True))
        print(json.dumps({**st, "stale_before": before, "stale_after": stale_meta_count(a.collection),
                          "total_s": round(time.perf_counter() - t, 1)}, ensure_ascii=False))
        return
    ids = json.load(open(a.job_ids_file, encoding="utf-8")) if a.job_ids_file else None
    jobs = _jobs_from_db(ids, a.limit)
    for j, dups in zip(jobs, _archived_duplicates([j["job_id"] for j in jobs])):
        j["duplicates"] = dups  # bản sao đã chuyển sang job_postings_dup -> vẫn vào payload khi nạp lại
    if not a.keep_duplicates:  # chống trùng trước khi nạp: 1 đại diện / nhóm (cùng luật agent/dedupe.py), bản sao vào payload
        from agent.dedupe import dedupe_jobs

        n = len(jobs)
        jobs = dedupe_jobs(jobs)
        print(f"[qdrant] gộp tin trùng {n} -> {len(jobs)} job", flush=True)
    t = time.perf_counter()
    st = ingest(jobs, a.collection, a.chunk_mode, a.recreate)
    print(json.dumps({**st, "total_s": round(time.perf_counter() - t, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
