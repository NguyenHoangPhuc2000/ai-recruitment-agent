"""
sessions.py
------------
Phiên tuyển dụng: một vị trí đang tuyển (tên + JD tuỳ chọn) gom các lượt chạy CV (đơn lẻ hoặc lô) nộp cho vị trí đó,
để HR xem lại lịch sử upload theo từng đợt thay vì một danh sách lượt rời rạc. Lưu logs/web_runs/session_<id>.json
(cùng thư mục với lượt và lô, nên sống qua khởi động lại server).

Giới hạn: JD chỉ được LƯU và hiển thị cùng phiên, chưa dùng để xếp hạng CV (agent hiện chạy CV -> job trong cơ sở dữ
liệu, không phải JD -> CV); một lượt thuộc nhiều nhất một phiên; chưa có xoá / sửa phiên.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from web import runs

_lock = threading.Lock()


def _path(sid: str):
    return runs.RUN_DIR / f"session_{sid}.json"


def _load(sid: str) -> Optional[Dict[str, Any]]:
    p = _path(sid)
    return json.loads(p.read_text(encoding="utf-8")) if sid.isalnum() and p.exists() else None


def create(name: str, jd_title: str = "", jd_text: str = "") -> str:
    sid = uuid.uuid4().hex[:12]
    runs.RUN_DIR.mkdir(parents=True, exist_ok=True)
    _path(sid).write_text(json.dumps({"id": sid, "name": name.strip(), "jd_title": jd_title.strip(), "jd_text": jd_text.strip(),
                                      "created_at": time.time(), "runs": []}, ensure_ascii=False), encoding="utf-8")
    return sid


def exists(sid: str) -> bool:
    return _load(sid) is not None


def add_runs(sid: str, run_ids: List[str]) -> None:
    """Gắn lượt vào phiên (ghi cả vào bản ghi lượt đang chạy để file lượt có trường 'session')."""
    with _lock:
        s = _load(sid)
        if s is None:
            return
        s["runs"] += [r for r in run_ids if r not in s["runs"]]
        _path(sid).write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    for rid in run_ids:
        if rid in runs._runs:
            runs._runs[rid]["session"] = sid


def add_batch(sid: str, batch_id: str) -> None:
    b = json.loads((runs.RUN_DIR / f"batch_{batch_id}.json").read_text(encoding="utf-8"))
    add_runs(sid, b["runs"])


def get(sid: str) -> Optional[Dict[str, Any]]:
    s = _load(sid)
    if s is None:
        return None
    rows = []
    for rid in s["runs"]:
        run = runs.get(rid) or {"id": rid, "status": "error", "error": "Không còn dữ liệu lượt này"}
        res = run.get("result") or {}
        jobs = res.get("jobs") or []
        rows.append({"id": rid, "filename": run.get("filename"), "status": run["status"], "error": run.get("error"),
                     "batch": run.get("batch"), "created_at": run.get("created_at"), "cv": res.get("cv") or {},
                     "top_job": (jobs[0].get("name") if jobs else None),
                     "integrity_level": (res.get("integrity") or {}).get("level")})
    return {**s, "runs": rows}


def list_all() -> List[Dict[str, Any]]:
    out = []
    for p in runs.RUN_DIR.glob("session_*.json") if runs.RUN_DIR.exists() else []:
        s = json.loads(p.read_text(encoding="utf-8"))
        out.append({"id": s["id"], "name": s["name"], "jd_title": s["jd_title"], "created_at": s["created_at"],
                    "n_runs": len(s["runs"])})
    return sorted(out, key=lambda s: -s["created_at"])
