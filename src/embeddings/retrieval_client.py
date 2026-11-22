"""Gọi service retrieval (src/retrieval_service.py: bge-m3 + Qdrant) qua HTTP khi có biến RETRIEVAL_URL.

Không đặt RETRIEVAL_URL -> url() trả None và embedding.py / qdrant_jobs.py nạp bge-m3 ngay trong process như
trước (dev, eval, test). Đặt (docker compose: http://retrieval:8001) -> app / crawler không nạp bge-m3, chỉ service
retrieval giữ một bản trên GPU.
"""
import os
from typing import Dict, Optional

import requests

TIMEOUT = float(os.getenv("RETRIEVAL_TIMEOUT", "300"))  # lượt đầu: service còn đang nạp bge-m3
# giữ kết nối: Windows phân giải "localhost" sang ::1 trước, mỗi kết nối mới tới uvicorn (IPv4) chờ ~2 s (đo 2026-10-17)
_session = requests.Session()


def url() -> Optional[str]:
    return os.getenv("RETRIEVAL_URL", "").rstrip("/") or None


def post(path: str, payload: Dict):
    r = _session.post(url() + path, json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()
