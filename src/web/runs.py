from __future__ import annotations
import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from prometheus_client import Counter, Histogram

_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = _ROOT / "logs" / "web_runs"
UPLOAD_DIR = _ROOT / "logs" / "web_uploads"

# Lớp phiên (web/sessions.py) gắn hàm này khi được import; runs không import ngược lên sessions.
score_session: Callable[[Dict[str, Any], str], None] = lambda run, text: None  # (lượt, toàn văn CV): chấm với các JD của phiên
stopping = threading.Event()  # server đang tắt: lượt của lô dở dang không bị ghi là lỗi, lần khởi động sau chạy lại

# Bước hiển thị cho người dùng (tên node LangGraph -> nhãn tiếng Việt)
STEPS = [("parse_cv", "Đọc CV"), ("review_profile", "Bạn kiểm tra hồ sơ"), ("retrieve_jobs", "Tìm việc phù hợp"),
         ("rank_jobs", "Xếp hạng lại"), ("explain_jobs", "Giải thích kết quả"), ("verify_explanations", "Tự kiểm giải thích"),
         ("career_advice", "Gợi ý phát triển"), ("log_to_db", "Lưu kết quả")]
_app = None
_app_lock = threading.Lock()


def _agent():
    """1 graph dùng chung cho mọi lượt, checkpoint trong bộ nhớ (thread_id = run_id)."""
    global _app
    with _app_lock:
        if _app is None:
            from langgraph.checkpoint.memory import InMemorySaver

            from agent.graph.workflow import build_job_recommendation_agent

            _app = build_job_recommendation_agent(checkpointer=InMemorySaver())
        return _app

_runs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()
_busy = threading.Lock()
_warming = threading.Event()  # đang nạp sẵn model: lượt tải lên lúc này xếp hàng (status queued) thay vì bị từ chối
EDITABLE = ("title", "years_experience", "education", "skills")
MAX_SKILLS, MAX_FIELD = 40, 200


def _public(run: Dict[str, Any]) -> Dict[str, Any]:  # bỏ khoá "_..." (state chứa text CV, không trả ra API)
    return {k: v for k, v in run.items() if not k.startswith("_")}


# Prometheus (GET /metrics): thời gian từng bước agent + số lượt / thời gian trọn lượt theo kết quả
_BUCKETS = (0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300)
STEP_SECONDS = Histogram("agent_step_seconds", "Thời gian một bước của graph CV -> Job", ["node"], buckets=_BUCKETS)
RUNS = Counter("agent_runs_total", "Lượt CV -> Job đã kết thúc", ["status"])
RUN_SECONDS = Histogram("agent_run_seconds", "Thời gian máy xử lý trọn lượt (không tính lúc người dùng sửa hồ sơ)",
                        buckets=_BUCKETS)
JOB_VOTES = Counter("agent_job_feedback_total", "Người dùng bấm hợp / không hợp cho một việc được gợi ý", ["vote"])


def _finished(run: Dict[str, Any]) -> None:
    RUNS.labels(run["status"]).inc()
    if run.get("seconds") is not None:
        RUN_SECONDS.observe(run["seconds"])
    _save(run)


def write_json(path: Path, obj: Any) -> None:
    """Ghi qua file tạm rồi đổi tên: server bị tắt giữa chừng cũng không để lại file JSON cụt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        os.replace(tmp, path)
    except PermissionError:  # Windows: file đích đang được luồng khác đọc
        path.write_text(tmp.read_text(encoding="utf-8"), encoding="utf-8")
        tmp.unlink()


def _save(run: Dict[str, Any]) -> None:
    write_json(RUN_DIR / f"{run['id']}.json", _public(run))


def _result(state: Dict[str, Any]) -> Dict[str, Any]:
    cv = state.get("parsed_cv") or {}
    integ = (state.get("cv_integrity") or {}).get("input_cv") or {}
    jobs = []
    for r in state.get("final_ranking_report") or []:
        jobs.append({k: r.get(k) for k in ("id", "name", "company", "experience_level", "rerank_score", "score",
                                           "matched_skills", "match_evidence", "similar_skills", "missing_skills", "reason", "n_similar",
                                           "hr_facts", "job_skills")})
    return {"cv": {k: cv.get(k) for k in ("name", "title", "years_experience", "education", "skills")},
            "cv_meta": state.get("cv_meta") or {},
            "integrity": {"level": integ.get("level"), "risk_score": integ.get("risk_score"),
                          "findings": [f.get("type") for f in integ.get("findings") or []],
                          "inconsistencies": [f for f in integ.get("findings") or [] if f.get("type") == "inconsistency"],
                          "cv_issues": integ.get("cv_issues") or []},
            "jobs": jobs, "career": state.get("career_advice") or {}, "decisions": state.get("agent_decisions") or [],
            "token_usage": state.get("token_usage") or {}, "logs": state.get("execution_logs") or []}


def _session_fit(run: Dict[str, Any], state: Dict[str, Any]) -> None:
    """Lượt thuộc phiên tuyển dụng: chấm CV với các JD của phiên (run["result"] đã có)."""
    if not run.get("session"):
        return
    try:
        score_session(run, state.get("cv_clean_text") or "")
    except Exception as e:  # LLM / retrieval lỗi: lượt vẫn xong, sessions.rank() cho chấm lại phần còn thiếu
        print(f"[web] so với JD của phiên lỗi ({type(e).__name__}: {e})")


def _mark(run: Dict[str, Any], node: str, seconds: float) -> None:
    """Đánh dấu node xong; bước kế tiếp chuyển sang chạy (hoặc "waiting" nếu là bước người dùng kiểm tra)."""
    with _lock:
        steps = run["steps"]
        for i, s in enumerate(steps):
            if s["node"] == node:
                if not (node == "review_profile" and s["status"] == "done"):  # giữ thời gian người dùng sửa (confirm)
                    s.update(status="done", seconds=round(seconds, 1))
                if i + 1 < len(steps) and steps[i + 1]["status"] == "pending":
                    steps[i + 1]["status"] = "waiting" if steps[i + 1]["node"] == "review_profile" else "running"


def _fail(run: Dict[str, Any], e: Exception) -> None:
    run["status"], run["error"] = "error", f"{type(e).__name__}: {e}"
    if hasattr(e, "code"):  # CVRejected: mã lỗi + thông báo tiếng Việt cho HR
        run["error"], run["error_code"] = e.message, e.code
    for s in run["steps"]:
        if s["status"] in ("running", "waiting"):
            s["status"] = "error"
    run["seconds"] = round(time.time() - run["started_at"], 1)
    _finished(run)


def _stream(run: Dict[str, Any], payload) -> Optional[Dict[str, Any]]:
    """Chạy graph tới khi xong hoặc gặp interrupt; trả payload của interrupt (None nếu chạy hết)."""
    config = {"configurable": {"thread_id": run["id"]}}
    t = time.perf_counter()
    for upd in _agent().stream(payload, config, stream_mode="updates"):
        for node, out in upd.items():
            if node == "__interrupt__":
                return out[0].value
            _mark(run, node, time.perf_counter() - t)
            STEP_SECONDS.labels(node).observe(time.perf_counter() - t)
            if node == "verify_explanations":  # danh sách việc đã xong -> web hiện ngay, tư vấn nghề hiện sau
                run["partial"] = _result(_state(run["id"]))
                pre = run.pop("_prefetch", None)
                if pre:
                    pre.join()  # career_advice chạy sau khi phần chạy trước đã trích xong kỹ năng hướng cấp tiếp theo
        t = time.perf_counter()
    return None


def _state(run_id: str) -> Dict[str, Any]:
    return _agent().get_state({"configurable": {"thread_id": run_id}}).values


def _worker(run_id: str, cv_path: Path, top_k: int = 5, filters: Optional[Dict[str, Any]] = None,
            parse_only: bool = False) -> None:
    """Chạy graph tới interrupt ở review_profile (status "review", nhả _busy trong lúc người dùng kiểm tra).
    parse_only=True (lô của phiên tuyển dụng): dừng ở review_profile và kết thúc lượt luôn — HR chỉ cần hồ sơ + so với JD,
    không tìm việc cho ứng viên (bỏ retrieve / rank / giải thích, phần tốn thời gian nhất của một lượt)."""
    run = _runs[run_id]
    with _busy:
        with _lock:
            if stopping.is_set() or run["status"] != "queued":  # server đang tắt, hoặc phiên đã bị xoá (cancel)
                return
            run["status"], run["started_at"] = "running", time.time()
        try:
            state = {"mode": "cv_to_job", "cv_file": str(cv_path), "top_k": top_k, "persist": True, "human_review": True,
                     "filters": filters or {}}
            pause = _stream(run, state)
            if pause is None or parse_only:
                if parse_only:
                    run["steps"] = [s for s in run["steps"] if s["status"] == "done"]
                state = _state(run_id)
                run["result"] = _result(state)
                _session_fit(run, state)
                run["status"] = "done"
                run["seconds"] = round(time.time() - run["started_at"], 1)
                _finished(run)
                return
            r = _result(_state(run_id))
            run["profile"] = {"cv": pause["cv"], "cv_meta": pause.get("cv_meta") or {}, "integrity": r["integrity"],
                              "decisions": pause.get("decisions") or []}
            run["_jobs_ready"] = threading.Event()
            run["_prefetch"] = threading.Thread(target=_prefetch, args=(run_id, run["_jobs_ready"]), daemon=True)
            run["_prefetch"].start()
            run["_review_started"], run["status"] = time.time(), "review"  # sau khi có _jobs_ready: confirm() đọc nó
        except Exception as e:  # lỗi hiển thị cho người dùng, không làm sập server
            if not (stopping.is_set() and run["batch"]):
                _fail(run, e)
        finally:
            if run["status"] != "running":  # lô bị ngắt vì server tắt: giữ file để lần khởi động sau chạy lại
                _drop_upload(cv_path)


def _prefetch(run_id: str, jobs_ready: threading.Event) -> None:
    """Tìm job + trích kỹ năng sẵn trong lúc người dùng đọc hồ sơ (agent/graph/job_nodes.prefetch); lỗi thì bỏ qua."""
    try:
        from agent.graph.job_nodes import prefetch

        t = time.perf_counter()
        prefetch(_state(run_id), jobs_ready)
        print(f"[web] chạy trước tìm việc xong ({time.perf_counter() - t:.1f}s)")
    except Exception as e:
        print(f"[web] chạy trước lỗi ({type(e).__name__}: {e}) — lượt chạy tự làm lại")
    finally:
        jobs_ready.set()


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
    out["allow_training"] = bool(edits.get("allow_training"))
    return out


def _continue(run_id: str, edits: Dict[str, Any]) -> None:
    """Resume graph sau interrupt với hồ sơ người dùng đã xác nhận."""
    from langgraph.types import Command

    run = _runs[run_id]
    ready = run.pop("_jobs_ready", None)
    if ready:
        ready.wait()  # cùng việc với retrieve/rank -> chờ xong rồi đọc cache, không chạy trùng trên GPU
    with _busy:
        try:
            _stream(run, Command(resume=edits))
            state = _state(run_id)
            run["result"] = _result(state)
            for j, p in zip(run["result"]["jobs"], (run.pop("partial", None) or {}).get("jobs") or []):
                if p.get("llm_explain"):  # giải thích người dùng mở trong lúc tư vấn nghề còn chạy
                    j["llm_explain"] = p["llm_explain"]
            run["review"] = state.get("review")
            _session_fit(run, state)
            run["status"] = "done"
            # thời gian máy xử lý, không tính lúc người dùng đọc / sửa hồ sơ
            run["seconds"] = round(time.time() - run["started_at"] - float(edits.get("_seconds") or 0), 1)
            _finished(run)
        except Exception as e:
            _fail(run, e)


def confirm(run_id: str, edits: Dict[str, Any]) -> str:
    """Nhận hồ sơ đã sửa ({} = giữ nguyên) và chạy tiếp graph. Trả "ok" | "not_found" | "not_review" | "busy"."""
    run = _runs.get(run_id)
    if run is None:
        return "not_found" if get(run_id) is None else "not_review"  # lượt đã xong (đọc lại từ đĩa)
    if run["status"] != "review":
        return "not_review"
    if busy():
        return "busy"
    clean = clean_edits(edits)
    clean["_seconds"] = round(time.time() - run.pop("_review_started", time.time()), 1)
    with _lock:
        for s in run["steps"]:
            if s["node"] == "review_profile":
                s.update(status="done", seconds=clean["_seconds"])
            elif s["node"] == "retrieve_jobs":
                s["status"] = "running"
        run["status"] = "running"
    threading.Thread(target=_continue, args=(run_id, clean), daemon=True).start()
    return "ok"


def _drop_upload(cv_path: Path) -> None:
    """Không giữ file CV của người dùng khi lượt đã kết thúc."""
    try:
        cv_path.unlink()
    except OSError:
        pass


def _upload_path(run_id: str, filename: str) -> Path:
    return UPLOAD_DIR / f"{run_id}{Path(filename).suffix.lower()}"


def _new_steps() -> List[Dict[str, Any]]:
    return [{"node": n, "label": lab, "status": "running" if i == 0 else "pending", "seconds": None}
            for i, (n, lab) in enumerate(STEPS)]


def _new_run(filename: str, data: bytes, filters: Optional[Dict[str, Any]], batch: Optional[str] = None, session: str = ""):
    run_id = uuid.uuid4().hex[:12]
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    cv_path = _upload_path(run_id, filename)
    cv_path.write_bytes(data)
    _runs[run_id] = {"id": run_id, "filename": filename, "status": "queued", "steps": _new_steps(), "result": None,
                     "error": None, "created_at": time.time(), "started_at": None, "seconds": None, "filters": filters or {},
                     "batch": batch, "sha256": hashlib.sha256(data).hexdigest()}
    if session:  # có ngay từ đầu: lượt xong là so được với JD của phiên (_session_fit)
        _runs[run_id]["session"] = session
    if batch:  # hàng đợi của lô nằm trên đĩa: server khởi động lại thì load_pending() đọc lại
        _save(_runs[run_id])
    return run_id, cv_path


def start(filename: str, data: bytes, top_k: int = 5, filters: Optional[Dict[str, Any]] = None, session: str = "") -> Optional[str]:
    """Tạo lượt chạy; None nếu đang có lượt khác chạy."""
    if _busy.locked() and not _warming.is_set():
        return None
    run_id, cv_path = _new_run(filename, data, filters, session=session)
    threading.Thread(target=_worker, args=(run_id, cv_path, top_k, filters), daemon=True).start()
    return run_id


# --------------------------------------------------------------------------
# Lô CV của phiên tuyển dụng: mỗi CV là một lượt (xem lại được qua ?run=<id>), chỉ đọc hồ sơ + chấm với JD của phiên
# (parse_only), chạy lần lượt trên một luồng (máy 1 GPU — chạy song song chỉ tranh nhau VRAM).
# Danh sách lượt của lô lưu logs/web_runs/batch_<id>.json; lượt còn chờ nằm trên đĩa nên chạy tiếp được sau khi khởi động lại.
# --------------------------------------------------------------------------
MAX_BATCH = 100
MAX_BATCH_BYTES = 200 * 1024 * 1024  # tổng dung lượng một lô (máy 7,4 GB RAM giữ cả lô trong bộ nhớ khi nhận)


def _run_queue(ids: List[str]) -> None:
    for run_id in ids:
        _worker(run_id, _upload_path(run_id, _runs[run_id]["filename"]), parse_only=True)  # tự chờ _busy


def start_batch(files: list, session: str) -> str:
    """files = [(tên file, bytes)]. Trả batch_id; các CV xếp hàng chạy nối tiếp (chờ cả lượt lẻ đang chạy)."""
    batch_id = uuid.uuid4().hex[:12]
    ids = [_new_run(name, data, None, batch_id, session)[0] for name, data in files]
    write_json(RUN_DIR / f"batch_{batch_id}.json", {"id": batch_id, "created_at": time.time(), "runs": ids})
    threading.Thread(target=_run_queue, args=(ids,), daemon=True).start()
    return batch_id


def load_pending() -> List[Dict[str, Any]]:
    """Khi server khởi động: lượt của lô còn dở trên đĩa, theo thứ tự nộp, đưa về trạng thái chờ (chạy lại từ đầu)."""
    out = []
    for p in RUN_DIR.glob("*.json"):
        if p.name.startswith(("session_", "batch_")):
            continue
        try:
            run = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            print(f"[web] bỏ qua file lượt hỏng: {p.name}")
            continue
        if run.get("batch") and run.get("session") and run["status"] in ("queued", "running"):
            run.update(status="queued", steps=_new_steps())
            _runs[run["id"]] = run
            out.append(run)
    return sorted(out, key=lambda r: r["created_at"])


def resume(pending: List[Dict[str, Any]]) -> None:
    """Chạy tiếp các lượt từ load_pending(); mất file CV thì báo nộp lại."""
    ids = []
    for run in pending:
        if _upload_path(run["id"], run["filename"]).exists():
            ids.append(run["id"])
        else:
            cancel(run["id"], "Máy chủ khởi động lại và không còn file CV này. Hãy nộp lại CV.")
    if ids:
        print(f"[web] chạy tiếp {len(ids)} CV còn chờ từ lần chạy trước")
        threading.Thread(target=_run_queue, args=(ids,), daemon=True).start()


def cancel(run_id: str, reason: str) -> None:
    """Bỏ một lượt còn chờ trong hàng đợi (lượt đang chạy hoặc đã xong thì giữ nguyên)."""
    run = _runs.get(run_id)
    with _lock:
        if run is None or run["status"] != "queued":
            return
        run["status"], run["error"] = "error", reason
    _save(run)
    _drop_upload(_upload_path(run_id, run["filename"]))


def get_batch(batch_id: str) -> Optional[Dict[str, Any]]:
    """Tóm tắt lô: mỗi CV một dòng (tên, chức danh đọc được, việc phù hợp nhất, trạng thái, thời gian)."""
    path = RUN_DIR / f"batch_{batch_id}.json"
    if not (batch_id.isalnum() and path.exists()):
        return None
    rows = []
    for rid in json.loads(path.read_text(encoding="utf-8"))["runs"]:
        run = get(rid) or {"id": rid, "status": "error", "error": "Không còn dữ liệu lượt này"}
        res = run.get("result") or {}
        rows.append({"id": rid, "filename": run.get("filename"), "status": run["status"], "error": run.get("error"),
                     "error_code": run.get("error_code"), "seconds": run.get("seconds"), "cv": res.get("cv") or {},
                     "jobs": [{"name": j["name"], "company": j.get("company"), "matched": len(j.get("matched_skills") or []) - len(j.get("similar_skills") or []),
                               "total": len(j.get("matched_skills") or []) + len(j.get("missing_skills") or [])}
                              for j in res.get("jobs") or []]})
    done = sum(r["status"] in ("done", "error") for r in rows)
    return {"id": batch_id, "total": len(rows), "finished": done, "runs": rows}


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
    ~40 s chỉ để import torch, nạp bge-m3 + encode khởi động và RapidOCR."""
    def _run():
        with _busy:
            _warming.set()
            t = time.perf_counter()
            try:
                import agent.graph.nodes  # noqa: F401  (sys.path cho embeddings/)
                from embedding import encode_query
                from parsers.cv_parser import _ocr_engine

                _agent()
                encode_query("warm up")
                _ocr_engine()
                # Nạp trang bảng / index job_postings vào cache Postgres: container DB vừa khởi động thì lượt tìm
                # đầu tiên đọc đĩa lạnh và vượt statement_timeout 30 s (đo trong Docker 2026-10-13)
                if os.getenv("SEARCH_BACKEND", "qdrant") == "qdrant":  # cùng backend với retrieve_jobs_node
                    from retrieval.qdrant_jobs import hybrid_search as warm_search
                else:
                    from retrieval.search import weighted_hybrid_search_top_k as warm_search
                warm_search("customer service manager with sales experience", k=10)
                from web.suggest import vocab

                vocab("skill")  # từ điển gợi ý khi người dùng sửa hồ sơ (~4 s)
                print(f"[web] nạp sẵn model xong ({time.perf_counter() - t:.0f}s)")
            except Exception as e:
                print(f"[web] nạp sẵn model lỗi ({type(e).__name__}: {e}) — lượt đầu sẽ tự nạp")
            finally:
                _warming.clear()
    threading.Thread(target=_run, daemon=True).start()


# --------------------------------------------------------------------------
# Giải thích (câu mẫu từ code, không gọi LLM) / tư vấn viết bằng LLM THEO YÊU CẦU (agent/hr_reasoning.py): không làm chậm lượt chạy agent.
#   - giải thích 1 job: khi người dùng mở "Xem bằng chứng"
#   - tư vấn nghề: web gọi ngay khi danh sách việc đã hiện
# Kết quả cache trong lượt (bộ nhớ + logs/web_runs/<id>.json).
# --------------------------------------------------------------------------
_gen_lock = threading.Lock()


def _load_for_update(run_id: str) -> Optional[Dict[str, Any]]:
    if run_id in _runs:
        return _runs[run_id]
    run = get(run_id)
    if run is not None:
        _runs[run_id] = run  # nạp lại từ đĩa để cập nhật cache
    return run


def _extra_vocab(result: Dict[str, Any]) -> list:
    out = list((result.get("cv") or {}).get("skills") or [])
    for j in result.get("jobs") or []:
        out += list(j.get("job_skills") or [])
    return out


def _usable(gen: Optional[Dict[str, Any]]) -> bool:
    # Ollama lỗi tạm thời không được dính vào lượt: lần mở sau gọi lại. Câu bị check() loại vẫn giữ (temperature 0, gọi lại vẫn thế)
    return bool(gen) and not str(gen.get("note") or "").startswith("LLM lỗi")


def explain_job_text(run_id: str, idx: int) -> Optional[Dict[str, Any]]:
    """{text, source, note, seconds} cho job thứ idx (0-based) của lượt; None nếu không có."""
    from agent.hr_reasoning import generate

    run = _load_for_update(run_id)
    if not run or run.get("status") not in ("done", "running"):
        return None
    jobs = (run.get("result") or run.get("partial") or {}).get("jobs") or []
    if not 0 <= idx < len(jobs) or not jobs[idx].get("hr_facts"):
        return None
    if _usable(jobs[idx].get("llm_explain")):
        return jobs[idx]["llm_explain"]
    with _gen_lock:  # 1 lời gọi LLM mỗi lúc (GPU 4 GB)
        if not _usable(jobs[idx].get("llm_explain")):
            jobs[idx]["llm_explain"] = generate("explain", jobs[idx]["hr_facts"], _extra_vocab(run["result"]))
            _save(run)
    return jobs[idx]["llm_explain"]


def job_feedback(run_id: str, idx: int, vote: Optional[str]) -> Optional[Dict[str, Any]]:
    """Ghi 'up' / 'down' (None = bỏ chọn) cho job thứ idx của lượt đã xong, lưu trong logs/web_runs/<id>.json."""
    run = _load_for_update(run_id)
    jobs = ((run or {}).get("result") or {}).get("jobs") or []
    if not run or run.get("status") != "done" or not 0 <= idx < len(jobs):
        return None
    if vote:
        jobs[idx]["feedback"] = vote
        JOB_VOTES.labels(vote).inc()
    else:
        jobs[idx].pop("feedback", None)
    _save(run)
    return {"vote": vote}


def _stream_cached(run: Dict[str, Any], holder: Dict[str, Any], facts: Dict[str, Any], out_key: str, task: str):
    """Sự kiện {"text"} rồi {"final"}; đã có bản dùng được trong cache thì chỉ trả {"final"}."""
    from agent.hr_reasoning import generate_stream

    with _gen_lock:  # 1 lời gọi LLM mỗi lúc (GPU 4 GB); khoá giữ suốt lúc stream
        if not _usable(holder.get(out_key)):
            for ev in generate_stream(task, facts, _extra_vocab(run.get("result") or run.get("partial") or {})):
                if "final" in ev:
                    holder[out_key] = ev["final"]
                    _save(run)
                else:
                    yield ev
        yield {"final": holder[out_key]}


def explain_job_stream(run_id: str, idx: int):
    """Như explain_job_text nhưng trả generator sự kiện; None nếu không có job này."""
    run = _load_for_update(run_id)
    if not run or run.get("status") not in ("done", "running"):
        return None
    jobs = (run.get("result") or run.get("partial") or {}).get("jobs") or []
    if not 0 <= idx < len(jobs) or not jobs[idx].get("hr_facts"):
        return None
    return _stream_cached(run, jobs[idx], jobs[idx]["hr_facts"], "llm_explain", "explain")


def career_stream(run_id: str):
    run = _load_for_update(run_id)
    if not run or run.get("status") != "done":
        return None
    career = (run.get("result") or {}).get("career") or {}
    if not career.get("facts"):
        return None
    return _stream_cached(run, career, career["facts"], "llm_advice", "career")


def career_text(run_id: str) -> Optional[Dict[str, Any]]:
    from agent.hr_reasoning import generate

    run = _load_for_update(run_id)
    if not run or run.get("status") != "done":
        return None
    career = (run.get("result") or {}).get("career") or {}
    if not career.get("facts"):
        return None
    if _usable(career.get("llm_advice")):
        return career["llm_advice"]
    with _gen_lock:
        if not _usable(career.get("llm_advice")):
            career["llm_advice"] = generate("career", career["facts"], _extra_vocab(run["result"]))
            _save(run)
    return career["llm_advice"]


def chat_stream(run_id: str, question: str, history: list):
    """Sự kiện {"text"} / {"final"} trả lời câu hỏi của HR về lượt đã xong; None nếu lượt chưa xong / không có."""
    from agent.chat import answer_stream

    run = get(run_id)
    if not run or run.get("status") != "done" or not run.get("result"):
        return None

    def events():
        with _gen_lock:  # 1 lời gọi LLM mỗi lúc (GPU 4 GB)
            yield from answer_stream(run["result"], question, history)

    return events()
