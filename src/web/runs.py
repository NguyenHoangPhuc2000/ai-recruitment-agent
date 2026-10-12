"""
runs.py
--------
Chạy Agent CV -> Job cho web app ở thread nền, ghi tiến độ THẬT từng node (LangGraph stream) để giao diện hiển thị
trong lúc chờ (1–5 phút trên máy 4 GB VRAM). Mỗi lượt xong được lưu logs/web_runs/<id>.json -> xem lại bằng id,
kể cả sau khi khởi động lại server. Chỉ chạy MỘT lượt mỗi lúc (máy không đủ RAM/VRAM cho 2 lượt song song).

Human-in-the-loop: đọc CV xong lượt dừng ở status "review" (nhả khoá máy) để người dùng sửa chức danh / số năm /
học vấn / kỹ năng; confirm() chạy tiếp từ retrieve_jobs với hồ sơ đã sửa. Bản máy đọc và bản đã sửa được lưu
("review") -> dùng làm nhãn đo cv_parser. Hồ sơ chờ duyệt chỉ nằm trong bộ nhớ (khởi động lại server thì tải lại CV).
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
STEPS = [("parse_cv", "Đọc CV"), ("review", "Bạn kiểm tra hồ sơ"), ("retrieve_jobs", "Tìm việc phù hợp"), ("rank_jobs", "Xếp hạng lại"),
         ("explain_jobs", "Giải thích kết quả"), ("career_advice", "Gợi ý phát triển"), ("log_to_db", "Lưu kết quả")]

_runs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()
_busy = threading.Lock()
_warming = threading.Event()  # đang nạp sẵn model: lượt tải lên lúc này xếp hàng (status queued) thay vì bị từ chối
EDITABLE = ("title", "years_experience", "education", "skills")
MAX_SKILLS, MAX_FIELD = 40, 200


def _public(run: Dict[str, Any]) -> Dict[str, Any]:  # bỏ khoá "_..." (state chứa text CV, không trả ra API)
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
                                           "matched_skills", "match_evidence", "missing_skills", "reason", "n_similar")})
    return {"cv": {k: cv.get(k) for k in ("name", "title", "years_experience", "education", "skills")},
            "cv_meta": state.get("cv_meta") or {},
            "integrity": {"level": integ.get("level"), "risk_score": integ.get("risk_score"),
                          "findings": [f.get("type") for f in integ.get("findings") or []]},
            "jobs": jobs, "career": state.get("career_advice") or {}, "token_usage": state.get("token_usage") or {}, "logs": state.get("execution_logs") or []}


def _mark(run: Dict[str, Any], node: str, seconds: float) -> None:
    """Đánh dấu node xong; bước kế tiếp chuyển sang chạy (hoặc "waiting" nếu là bước người dùng kiểm tra)."""
    with _lock:
        steps = run["steps"]
        for i, s in enumerate(steps):
            if s["node"] == node:
                s.update(status="done", seconds=round(seconds, 1))
                if i + 1 < len(steps) and steps[i + 1]["status"] == "pending":
                    steps[i + 1]["status"] = "waiting" if steps[i + 1]["node"] == "review" else "running"


def _fail(run: Dict[str, Any], e: Exception) -> None:
    run["status"], run["error"] = "error", f"{type(e).__name__}: {e}"
    for s in run["steps"]:
        if s["status"] in ("running", "waiting"):
            s["status"] = "error"
    run["seconds"] = round(time.time() - run["started_at"], 1)
    _save(run)


def _worker(run_id: str, cv_path: Path, top_k: int) -> None:
    """Pha 1: đọc CV rồi dừng ở status "review" (nhả _busy trong lúc người dùng kiểm tra)."""
    run = _runs[run_id]
    with _busy:
        run["status"], run["started_at"] = "running", time.time()
        try:
            from agent.job_nodes import parse_cv_node

            state: Dict[str, Any] = {"mode": "cv_to_job", "cv_file": str(cv_path), "top_k": top_k, "persist": True}
            t = time.perf_counter()
            state.update(parse_cv_node(state))
            _mark(run, "parse_cv", time.perf_counter() - t)
            r = _result(state)
            run["profile"] = {"cv": r["cv"], "cv_meta": r["cv_meta"], "integrity": r["integrity"]}
            run["_state"], run["_review_started"], run["status"] = state, time.time(), "review"
        except Exception as e:  # lỗi hiển thị cho người dùng, không làm sập server
            _fail(run, e)
        finally:
            try:
                cv_path.unlink()  # không giữ file CV của người dùng (text đã đọc nằm trong state, chỉ trong bộ nhớ)
            except OSError:
                pass


def clean_edits(edits: Dict[str, Any]) -> Dict[str, Any]:
    """Chuẩn hoá hồ sơ người dùng gửi: chỉ các trường EDITABLE, cắt độ dài, số năm 0–60 hoặc None.
    ValueError nếu sai kiểu."""
    out: Dict[str, Any] = {}
    for k in ("title", "education"):
        if k in edits:
            out[k] = str(edits[k] or "").strip()[:MAX_FIELD]
    if "years_experience" in edits:
        y = edits["years_experience"]
        if y in (None, ""):
            out["years_experience"] = None
        else:
            try:
                y = max(0.0, min(60.0, float(y)))
            except (TypeError, ValueError):
                raise ValueError("Số năm kinh nghiệm phải là số.")
            out["years_experience"] = int(y) if y.is_integer() else y
    if "skills" in edits:
        if not isinstance(edits["skills"], list):
            raise ValueError("skills phải là danh sách.")
        seen, skills = set(), []
        for s in edits["skills"]:
            s = str(s or "").strip()[:60]
            if s and s.lower() not in seen:
                seen.add(s.lower())
                skills.append(s)
        out["skills"] = skills[:MAX_SKILLS]
    return out


def _continue(run_id: str) -> None:
    """Pha 2: chạy tiếp agent từ retrieve_jobs với hồ sơ người dùng đã xác nhận."""
    run = _runs[run_id]
    with _busy:
        state = run["_state"]
        try:
            from agent.workflow import build_job_recommendation_agent  # nạp nặng (model) -> chỉ khi chạy lượt đầu

            t = time.perf_counter()
            for upd in build_job_recommendation_agent(skip_parse=True).stream(state, stream_mode="updates"):
                for node, out in upd.items():
                    state.update(out or {})
                    _mark(run, node, time.perf_counter() - t)
                t = time.perf_counter()
            run["result"] = _result(state)
            run["status"] = "done"
            # thời gian máy xử lý, không tính lúc người dùng đọc / sửa hồ sơ
            run["seconds"] = round(time.time() - run["started_at"] - run["review"]["seconds"], 1)
            _save(run)
        except Exception as e:
            _fail(run, e)
        finally:
            run.pop("_state", None)


def confirm(run_id: str, edits: Dict[str, Any]) -> str:
    """Nhận hồ sơ đã sửa ({} = giữ nguyên) và chạy tiếp. Trả "ok" | "not_found" | "not_review" | "busy"."""
    run = _runs.get(run_id)
    if run is None:
        return "not_found" if get(run_id) is None else "not_review"  # lượt đã xong (đọc lại từ đĩa)
    if run["status"] != "review":
        return "not_review"
    if "_state" not in run:
        return "not_found"
    if busy():
        return "busy"
    clean = clean_edits(edits)
    state = run["_state"]
    original = {k: (state.get("parsed_cv") or {}).get(k) for k in EDITABLE}
    state["parsed_cv"] = {**(state.get("parsed_cv") or {}), **clean}
    changed = [k for k in clean if clean[k] != original.get(k)]
    if "years_experience" in changed:
        state["cv_meta"] = {**(state.get("cv_meta") or {}), "years_source": "user"}
    review_s = round(time.time() - run.pop("_review_started", time.time()), 1)
    run["review"] = {"original": original, "edited": {k: state["parsed_cv"].get(k) for k in EDITABLE},
                     "changed": changed, "seconds": review_s}
    state["execution_logs"] = list(state.get("execution_logs") or []) + [
        f"Người dùng kiểm tra hồ sơ ({review_s}s): " + (f"sửa {', '.join(changed)}" if changed else "giữ nguyên")]
    with _lock:
        for s in run["steps"]:
            if s["node"] == "review":
                s.update(status="done", seconds=review_s)
            elif s["node"] == "retrieve_jobs":
                s["status"] = "running"
        run["status"] = "running"
    threading.Thread(target=_continue, args=(run_id,), daemon=True).start()
    return "ok"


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
                # Nạp trang bảng / index job_postings vào cache Postgres: container DB vừa khởi động thì lượt tìm
                # đầu tiên đọc đĩa lạnh và vượt statement_timeout 30 s (đo trong Docker 2026-10-13)
                from search import weighted_hybrid_search_top_k

                weighted_hybrid_search_top_k("customer service manager with sales experience", k=10)
                print(f"[web] nạp sẵn model xong ({time.perf_counter() - t:.0f}s)")
            except Exception as e:
                print(f"[web] nạp sẵn model lỗi ({type(e).__name__}: {e}) — lượt đầu sẽ tự nạp")
            finally:
                _warming.clear()
    threading.Thread(target=_run, daemon=True).start()
