"""
redis_cache.py
---------------
Cache Redis cho kết quả tìm job (qdrant_jobs.hybrid_search): cùng CV gửi lại, tìm "vị trí cấp tiếp theo" lặp truy vấn
-> bỏ qua bước nhúng query (~2,5 s CPU) + Qdrant. Bật bằng REDIS_URL (vd redis://localhost:6379/0); TTL REDIS_TTL
giây (mặc định 600). Không đặt REDIS_URL, chưa cài gói redis hoặc Redis lỗi -> gọi thẳng hàm, không bao giờ làm hỏng
tìm kiếm. Job thêm / xoá (admin, crawler) -> clear("search") xoá cả namespace để không trả job cũ.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable, Optional

_client = None
_disabled = False


def _redis():
    global _client, _disabled
    if _disabled or not os.getenv("REDIS_URL"):
        return None
    if _client is None:
        try:
            import redis

            _client = redis.Redis.from_url(os.environ["REDIS_URL"], socket_timeout=1, socket_connect_timeout=1)
            _client.ping()
        except Exception as e:  # Redis là tăng tốc, không phải phụ thuộc bắt buộc
            print(f"[redis_cache] tắt cache ({type(e).__name__}: {e})", flush=True)
            _client, _disabled = None, True
    return _client


def _key(ns: str, parts: Any) -> str:
    return f"cv2job:{ns}:" + hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:32]


def cached(ns: str, parts: Any, fn: Callable[[], Any], ttl: Optional[int] = None) -> Any:
    """Trả giá trị cache của (ns, parts) nếu có, không thì fn() rồi lưu (JSON). fn() lỗi -> lỗi như bình thường."""
    r = _redis()
    if r is None:
        return fn()
    k = _key(ns, parts)
    try:
        hit = r.get(k)
        if hit is not None:
            return json.loads(hit)
    except Exception as e:
        print(f"[redis_cache] get lỗi ({type(e).__name__}) — bỏ qua cache", flush=True)
        return fn()
    val = fn()
    try:
        r.set(k, json.dumps(val, default=float), ex=ttl or int(os.getenv("REDIS_TTL", "600")))
    except Exception as e:
        print(f"[redis_cache] set lỗi ({type(e).__name__})", flush=True)
    return val


def clear(ns: str) -> int:
    r = _redis()
    if r is None:
        return 0
    try:
        keys = list(r.scan_iter(f"cv2job:{ns}:*", count=500))
        return r.delete(*keys) if keys else 0
    except Exception:
        return 0
