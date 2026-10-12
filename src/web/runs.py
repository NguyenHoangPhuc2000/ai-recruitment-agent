"""
runs.py
--------
Chạy Agent CV -> Job cho web app ở thread nền, ghi tiến độ THẬT từng node (LangGraph stream) để giao diện hiển thị
trong lúc chờ (1–5 phút trên máy 4 GB VRAM). Mỗi lượt xong được lưu logs/web_runs/<id>.json -> xem lại bằng id,
kể cả sau khi khởi động lại server. Chỉ chạy MỘT lượt mỗi lúc (máy không đủ RAM/VRAM cho 2 lượt song song).
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = _ROOT / "logs" / "web_runs"
UPLOAD_DIR = _ROOT / "logs" / "web_uploads"

# Bước hiển thị cho người dùng (tên node LangGraph -> nhãn tiếng Việt)
STEPS = [("parse_cv", "Đọc CV"), ("retrieve_jobs", "Tìm việc phù hợp"), ("rank_jobs", "Xếp hạng lại"),
         ("explain_jobs", "Giải thích kết quả"), ("career_advice", "Gợi ý phát triển"), ("log_to_db", "Lưu kết quả")]

_runs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()
_busy = threading.Lock()
_warming = threading.Event()  # đang nạp sẵn model: lượt tải lên lúc này xếp hàng (status queued) thay vì bị từ chối


def _public(run: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in run.items() if not k.startswith("_")}


def _save(run: Dict[str, Any]) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / f"{run['id']}.json").write_text(json.dumps(_public(run), ensure_ascii=False, default=str), encoding="utf-8")


def _result(state: Dict[str, Any]) -> Dict[str, Any]:
    cv = state.get("parsed_cv") or {}
    integ = (state.get("cv_integrity") or {}).get("input_cv") or {}
    jobs = []
    for r in state.get("final_ranking_report") or []:
        jobs.append({k: r.get(k) for k in ("id", "name", "company", "experience_level", "rerank_score", "score",
                                           "matched_skills", "match_evidence", "missing_skills", "reason")})
    return {"cv": {k: cv.get(k) for k in ("name", "title", "years_experience", "education", "skills")},
            "cv_meta": state.get("cv_meta") or {},
            "integrity": {"level": integ.get("level"), "risk_score": integ.get("risk_score"),
                          "findings": [f.get("type") for f in integ.get("findings") or []]},
            "jobs": jobs, "career": state.get("career_advice") or {}, "token_usage": state.get("token_usage") or {}, "logs": state.get("execution_logs") or []}


def _worker(run_id: str, cv_path: Path, top_k: int) -> None:
    run = _runs[run_id]
    with _busy:
        run["status"], run["started_at"] = "running", time.time()
        try:
            from agent.workflow import build_job_recommendation_agent  # nạp nặng (model) -> chỉ khi chạy lượt đầu

            app = build_job_recommendation_agent()
            state: Dict[str, Any] = {"mode": "cv_to_job", "cv_file": str(cv_path), "top_k": top_k, "persist": True}
            t = time.perf_counter()
            for upd in app.stream(state, stream_mode="updates"):
                for node, out in upd.items():
                    state.update(out or {})
                    with _lock:
                        for s in run["steps"]:
                            if s["node"] == node:
                                s.update(status="done", seconds=round(time.perf_counter() - t, 1))
                            elif s["status"] == "pending":
                                s["status"] = "running"
                                break
                t = time.perf_counter()
            run["result"] = _result(state)
            run["status"] = "done"
        except Exception as e:  # lỗi hiển thị cho người dùng, không làm sập server
            run["status"], run["error"] = "error", f"{type(e).__name__}: {e}"
            for s in run["steps"]:
                if s["status"] == "running":
                    s["status"] = "error"
        finally:
            run["seconds"] = round(time.time() - run["started_at"], 1)
            _save(run)
            try:
                cv_path.unlink()  # không giữ file CV của người dùng
            except OSError:
                pass


def start(filename: str, data: bytes, top_k: int = 5) -> Optional[str]:
    """Tạo lượt chạy; None nếu đang có lượt khác chạy."""
    if _busy.locked() and not _warming.is_set():
        return None
    run_id = uuid.uuid4().hex[:12]
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    cv_path = UPLOAD_DIR / f"{run_id}{Path(filename).suffix.lower()}"
    cv_path.write_bytes(data)
    steps = [{"node": n, "label": lab, "status": "running" if i == 0 else "pending", "seconds": None}
             for i, (n, lab) in enumerate(STEPS)]
    _runs[run_id] = {"id": run_id, "filename": filename, "status": "queued", "steps": steps, "result": None,
                     "error": None, "created_at": time.time(), "started_at": None, "seconds": None}
    threading.Thread(target=_worker, args=(run_id, cv_path, top_k), daemon=True).start()
    return run_id


def get(run_id: str) -> Optional[Dict[str, Any]]:
    if run_id in _runs:
        with _lock:
            return json.loads(json.dumps(_public(_runs[run_id]), default=str))
    path = RUN_DIR / f"{run_id}.json"
    if path.exists() and path.parent == RUN_DIR and run_id.isalnum():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def busy() -> bool:
    return _busy.locked() and not _warming.is_set()


def warm_up() -> None:
    """Nạp trước các model nặng (giữ _busy để lượt đầu chờ thay vì nạp song song): đo trên cv_007 lượt đầu mất
    ~40 s chỉ để import torch, nạp bge-m3 + encode khởi động, nạp cross-encoder và RapidOCR."""
    def _run():
        with _busy:
            _warming.set()
            t = time.perf_counter()
            try:
                import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
                from agent.rerank import _cross_encoder
                from agent.workflow import build_job_recommendation_agent
                from embedding import encode_query
                from parsers.cv_parser import _ocr_engine

                build_job_recommendation_agent()
                encode_query("warm up")
                _cross_encoder()
                _ocr_engine()
                print(f"[web] nạp sẵn model xong ({time.perf_counter() - t:.0f}s)")
            except Exception as e:
                print(f"[web] nạp sẵn model lỗi ({type(e).__name__}: {e}) — lượt đầu sẽ tự nạp")
            finally:
                _warming.clear()
    threading.Thread(target=_run, daemon=True).start()
