"""
ingestion_service.py — service Data Ingestion: crawl job (ITviec, VietnamWorks) -> làm sạch / metadata -> nhúng (qua
service retrieval) -> ghi Postgres + Qdrant -> trích sẵn kỹ năng (LLM). Không nạp bge-m3 (RETRIEVAL_URL).

  POST /crawl            {limit}  -> việc nền crawl + nạp (web.admin.start_crawl), 409 khi đang có việc cùng loại
  POST /extract-skills   {limit}  -> trích sẵn kỹ năng job chưa có (web.admin.start_extract_skills)
  GET  /tasks                     -> tiến độ các việc
  GET  /health

Trang admin của app (main.py) gọi qua INGESTION_URL. Chạy tay không qua HTTP: python -m crawler.run ... (xem crawler/run.py).

CHẠY (từ src/):  python ingestion_service.py   -> http://localhost:8002
"""

import os
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_SRC.parent / ".env")
os.environ.pop("INGESTION_URL", None)  # .env dùng chung với app: service chạy việc tại chỗ, không gọi lại chính nó

from web import admin  # noqa: E402

app = FastAPI(title="CV2Job ingestion", description="Crawl + làm sạch + nạp job vào Postgres / Qdrant")


class LimitReq(BaseModel):
    limit: int = Field(50, ge=1, le=5000)


def _start(fn, limit: int):
    try:
        return fn(limit)
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.get("/health")
def health():
    return {"status": "ok", "running": [t["kind"] for t in admin.list_tasks() if t["status"] == "running"]}


@app.post("/crawl", status_code=202)
def crawl(req: LimitReq):
    return _start(admin.start_crawl, req.limit)


@app.post("/extract-skills", status_code=202)
def extract_skills(req: LimitReq):
    return _start(admin.start_extract_skills, req.limit)


@app.get("/tasks")
def tasks():
    return admin.list_tasks()


if __name__ == "__main__":
    uvicorn.run("ingestion_service:app", host="0.0.0.0", port=int(os.getenv("INGESTION_PORT", "8002")))
