"""
retrieval_service.py — service Retrieval: nơi DUY NHẤT nạp bge-m3 và đọc / ghi Qdrant.

  POST /search       {query, k, filters, collection?}  -> qdrant_jobs.hybrid_search (danh sách job, cache Redis)
  POST /embed        {texts, query?, batch_size?}      -> {"vectors"}: bge-m3 dense chuẩn hoá; query=true thêm
                                                         instruction (embedding.encode_query), chỉ 1 text
  POST /jobs/sync    {job_ids, collection?}            -> upsert job từ Postgres vào Qdrant {"n"}
  POST /jobs/delete  {job_ids, collection?}            -> xoá job khỏi Qdrant
  GET  /health

App (main.py) và crawler gọi qua embeddings/retrieval_client.py khi có RETRIEVAL_URL. Service này KHÔNG đặt
RETRIEVAL_URL (nếu có sẽ tự gọi lại chính nó).

CHẠY (từ src/):  python retrieval_service.py   -> http://localhost:8001
"""

import os
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# torch 2.6 ném RuntimeError ở current_accelerator() khi máy không có GPU; transformers 5.x gọi hàm này ngay lúc
# import -> máy chỉ có CPU không nạp được bge-m3. Trả None như torch bản mới hơn (transformers khi đó dùng CPU).
try:
    import torch

    _current_accelerator = torch.accelerator.current_accelerator

    def _accelerator_or_none(*args, **kwargs):
        try:
            return _current_accelerator(*args, **kwargs)
        except RuntimeError:
            return None

    torch.accelerator.current_accelerator = _accelerator_or_none
except ImportError:
    pass

_SRC = Path(__file__).resolve().parent
sys.path[:0] = [str(_SRC), str(_SRC / "embeddings")]

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_SRC.parent / ".env")
os.environ.pop("RETRIEVAL_URL", None)  # .env dùng chung với app: service phải chạy bge-m3 tại chỗ

import embedding  # noqa: E402
import qdrant_jobs  # noqa: E402

app = FastAPI(title="CV2Job retrieval", description="bge-m3 + Qdrant cho agent, admin và crawler")
_lock = threading.Lock()  # 1 lượt dùng GPU mỗi lúc (4 GB: song song dễ OOM)


class SearchReq(BaseModel):
    query: str
    k: int = 10
    filters: Optional[Dict] = None
    collection: str = qdrant_jobs.COLLECTION
    embed: List[str] = []  # encode thêm (như /embed) trong cùng lượt, lúc bge-m3 đã nằm trong RAM


class EmbedReq(BaseModel):
    texts: List[str]
    query: bool = False
    batch_size: Optional[int] = None


class JobsReq(BaseModel):
    job_ids: List[str]
    collection: str = qdrant_jobs.COLLECTION


@app.on_event("startup")
def _warm_up():
    def run():
        try:
            embedding.encode_query("warm up")
            qdrant_jobs.encode_query("warm up")
            print("[retrieval] nạp bge-m3 xong", flush=True)
        except Exception as e:
            print(f"[retrieval] nạp sẵn lỗi ({type(e).__name__}: {e}) — lượt đầu sẽ tự nạp", flush=True)
    threading.Thread(target=run, daemon=True).start()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": embedding._model is not None, "device": embedding._device}


@app.post("/search")
def search(req: SearchReq):
    with _lock:
        jobs = qdrant_jobs.hybrid_search(req.query, k=req.k, filters=req.filters, collection=req.collection)
        if not req.embed:
            return jobs
        return {"jobs": jobs, "vectors": embedding.encode_documents(req.embed).tolist()}


@app.post("/embed")
def embed(req: EmbedReq):
    if req.query and len(req.texts) != 1:
        raise HTTPException(422, "query=true nhận đúng 1 text")
    with _lock:
        if req.query:
            return {"vectors": [embedding.encode_query(req.texts[0])]}
        return {"vectors": embedding.encode_documents(req.texts, batch_size=req.batch_size).tolist()}


@app.post("/jobs/sync")
def sync(req: JobsReq):
    with _lock:
        return {"n": qdrant_jobs.sync_jobs(req.job_ids, req.collection)}


@app.post("/jobs/delete")
def delete(req: JobsReq):
    qdrant_jobs.delete_jobs(req.job_ids, req.collection)
    return {"n": len(req.job_ids)}


if __name__ == "__main__":
    uvicorn.run("retrieval_service:app", host="0.0.0.0", port=int(os.getenv("RETRIEVAL_PORT", "8001")))
