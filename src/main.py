"""
main.py — Web app + API cho Agent gợi ý việc làm (CV -> Job).

  GET  /                    giao diện (src/web/static)
  POST /api/runs            tải CV (PDF / DOCX / PNG / JPG, <= 10 MB) -> {"run_id"}; agent chạy nền
  POST /api/batches         nhiều CV một lần (files=..., <= 30) -> {"batch_id"}; chạy lần lượt, không dừng kiểm tra hồ sơ
  GET  /api/batches/{id}    tiến độ lô + việc phù hợp nhất của từng CV
  GET  /api/runs/{run_id}   tiến độ từng bước + kết quả khi xong (xem lại được sau khi khởi động lại server);
                            đọc CV xong -> status "review" + "profile" (hồ sơ máy đọc) chờ người dùng kiểm tra
  POST /api/runs/{run_id}/jobs/{idx}/explain   giải thích job thứ idx (LLM viết theo yêu cầu, cache)
  POST /api/runs/{run_id}/career-advice        lời tư vấn nghề (LLM viết khi danh sách việc đã hiện, cache)
  POST /api/runs/{run_id}/confirm   hồ sơ đã sửa {title, years_experience, education, skills} ({} = giữ nguyên)
                            -> agent chạy tiếp từ retrieve_jobs
  GET  /api/suggest?kind=skill|title&q=   gợi ý khi sửa hồ sơ (đúng chính tả / cách gọi của nhà tuyển dụng)
  GET  /api/suggest/check?items=a|b       kỹ năng có trong tin tuyển dụng không, cách viết chuẩn / gợi ý sửa
  GET  /api/suggest/related-skills?title= kỹ năng hay đi kèm chức danh
  GET  /api/health          trạng thái, có lượt nào đang chạy không
  GET  /metrics             số đo cho Prometheus (thời gian từng bước agent, số lượt theo kết quả)
  GET  /admin               trang admin; API /api/admin/* (header X-Admin-Token = biến môi trường ADMIN_TOKEN):
                            overview (giám sát), jobs (tìm / xem / thêm / xoá), tasks (nhúng job thiếu vector,
                            trích sẵn kỹ năng), models/cv-parser (đổi model đọc CV)
  GET  /docs                Swagger (FastAPI tự sinh)

CHẠY (từ src/):  python main.py      -> http://localhost:8000
Cần Postgres cv_matching (job_postings) + Ollama (qwen2.5:3b) như Agent.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from typing import List, Literal, Optional

# Console Windows mặc định cp1252 -> print tiếng Việt trong các node làm hỏng cả lượt chạy
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_SRC.parent / ".env")  # ADMIN_TOKEN, DB_* (Docker truyền qua env_file, không có file thì bỏ qua)

from web import admin, runs, sessions, suggest  # noqa: E402

sys.path.insert(1, str(_SRC / "embeddings"))  # job_sections (chỉ re, không nạp model)
from job_sections import EDU_LEVELS, EMPLOYMENT_TYPES, WORK_MODES  # noqa: E402

ALLOWED = {".pdf", ".docx", ".png", ".jpg", ".jpeg", ".txt"}  # .txt = văn bản dán trực tiếp
MAX_BYTES = 10 * 1024 * 1024
STATIC = _SRC / "web" / "static"
LEVELS = ("Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive")

app = FastAPI(title="AI Recruitment Agent", description="Gợi ý việc làm từ CV (LangGraph + RAG + rerank)")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.on_event("startup")
def _warm_up():
    runs.warm_up()


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/health")
def health():
    return {"status": "running", "busy": runs.busy()}


def _check_signature(ext: str, data: bytes, name: str = "") -> None:
    from parsers.cv_validate import CVRejected, check_signature

    try:
        check_signature(ext, data)
    except CVRejected as e:
        raise HTTPException(415, {"code": e.code, "message": (f"'{name}': " if name else "") + e.message})


def _need_session(session_id: str) -> None:
    if session_id and not sessions.exists(session_id):
        raise HTTPException(404, "Không tìm thấy phiên tuyển dụng này.")


class SessionReq(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    jd_title: str = Field(default="", max_length=120)
    jd_text: str = Field(default="", max_length=6000)


@app.get("/sessions", include_in_schema=False)
def sessions_page():
    return FileResponse(STATIC / "sessions.html")


@app.post("/api/sessions", status_code=201)
def create_session(req: SessionReq):
    """Phiên tuyển dụng: gom các lượt CV nộp cho một vị trí (kèm JD tuỳ chọn). Nộp CV vào phiên bằng form field
    session_id ở /api/runs và /api/batches."""
    return {"session_id": sessions.create(req.name, req.jd_title, req.jd_text)}


@app.get("/api/sessions")
def list_sessions():
    return sessions.list_all()


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    s = sessions.get(session_id)
    if s is None:
        raise HTTPException(404, "Không tìm thấy phiên tuyển dụng này.")
    return s


class SessionEdit(BaseModel):
    """Trường không gửi = giữ nguyên."""
    name: Optional[str] = Field(default=None, min_length=1, max_length=80)
    jd_title: Optional[str] = Field(default=None, max_length=120)
    jd_text: Optional[str] = Field(default=None, max_length=6000)


@app.patch("/api/sessions/{session_id}")
def edit_session(session_id: str, req: SessionEdit):
    """Sửa tên / JD của phiên; đổi JD thì lần xếp hạng sau trích lại kỹ năng."""
    if not sessions.update(session_id, req.model_dump(exclude_none=True)):
        raise HTTPException(404, "Không tìm thấy phiên tuyển dụng này.")
    return {"session_id": session_id}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    """Xoá phiên; các lượt CV đã chạy vẫn xem lại được bằng id của lượt."""
    if not sessions.delete(session_id):
        raise HTTPException(404, "Không tìm thấy phiên tuyển dụng này.")
    return {"deleted": session_id}


@app.get("/api/sessions/{session_id}/ranking")
def session_ranking(session_id: str):
    """Rank completed CVs by JD skill evidence, hard requirements, and lexical JD similarity."""
    try:
        r = sessions.rank(session_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if r is None:
        raise HTTPException(404, "Không tìm thấy phiên tuyển dụng này.")
    return r


@app.post("/api/validate-cv")
async def validate_cv(file: UploadFile = File(...)):
    """Kiểm tra nhanh một file có phải CV đọc được không (không chạy agent): {ok, code, message, chars, source}.
    code: bad_signature | unreadable | no_text | not_cv. Đọc cả OCR nên ảnh / PDF scan có thể mất vài giây."""
    import tempfile
    from parsers.cv_validate import check_cv_file

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(415, f"Chỉ nhận CV dạng PDF, DOCX, PNG, JPG hoặc văn bản TXT (file đang là '{ext or 'không rõ'}').")
    data = await file.read()
    if not data or len(data) > MAX_BYTES:
        raise HTTPException(413 if data else 400, "File rỗng hoặc lớn hơn 10 MB.")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / f"cv{ext}"
        path.write_bytes(data)
        return await run_in_threadpool(check_cv_file, path)


@app.post("/api/runs", status_code=202)
async def create_run(file: UploadFile = File(...), top_k: int = Form(5), market: str = Form("vn"), lang: str = Form(""),
                     level: str = Form(""), max_age_days: int = Form(0), employment_type: str = Form(""),
                     work_mode: str = Form(""), education: str = Form(""), has_salary: bool = Form(False),
                     session_id: str = Form("")):
    """Bộ lọc (tuỳ chọn): market vn (mặc định) = tin mới crawl ITviec / VietnamWorks, intl = LinkedIn, all = cả hai
    (~69k tin, phần lớn chưa trích sẵn kỹ năng -> chậm hơn); lang vi | en;
    level = cấp độ; max_age_days = tin đăng trong N ngày (chỉ job crawl có ngày đăng).
    Metadata trích từ JD (job_sections): employment_type, work_mode (chỉ tin ghi rõ); education = bằng cao nhất của
    ứng viên (ẩn tin đòi bằng cao hơn, giữ tin không ghi bằng); has_salary = chỉ tin có ghi lương."""
    market = "" if market == "all" else market
    if (market not in ("", "vn", "intl") or lang not in ("", "vi", "en") or (level and level not in LEVELS)
            or not 0 <= max_age_days <= 365 or (employment_type and employment_type not in EMPLOYMENT_TYPES)
            or (work_mode and work_mode not in WORK_MODES) or (education and education not in EDU_LEVELS)):
        raise HTTPException(422, "Bộ lọc không hợp lệ.")
    filters = {k: v for k, v in {"market": market, "lang": lang, "level": level, "max_age_days": max_age_days,
                                 "employment_type": employment_type, "work_mode": work_mode, "education": education,
                                 "has_salary": has_salary}.items() if v}
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(415, f"Chỉ nhận CV dạng PDF, DOCX, PNG, JPG hoặc văn bản TXT (file đang là '{ext or 'không rõ'}').")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "CV lớn hơn 10 MB. Hãy xuất lại PDF nhẹ hơn hoặc chụp ảnh trang đầu.")
    if not data:
        raise HTTPException(400, "File rỗng.")
    _check_signature(ext, data)
    _need_session(session_id)
    if session_id and hashlib.sha256(data).hexdigest() in sessions.known_hashes(session_id):
        raise HTTPException(409, "CV này đã có trong phiên.")
    run_id = runs.start(file.filename, data, max(1, min(10, top_k)), filters, session_id)
    if run_id is None:
        raise HTTPException(429, "Đang xử lý một CV khác. Thử lại sau khi lượt đó xong.")
    if session_id:
        sessions.add_runs(session_id, [run_id])
    return {"run_id": run_id}


@app.post("/api/batches", status_code=202)
async def create_batch(files: List[UploadFile] = File(...), top_k: int = Form(5), market: str = Form("vn"),
                       lang: str = Form(""), level: str = Form(""), session_id: str = Form("")):
    """Nhiều CV một lần (HR / thư ký): mỗi CV chạy trọn luồng, không dừng kiểm tra hồ sơ, lần lượt từng CV.
    Theo dõi bằng GET /api/batches/{id}; kết quả chi tiết từng CV mở bằng ?run=<id> như lượt thường."""
    market = "" if market == "all" else market
    if market not in ("", "vn", "intl") or lang not in ("", "vi", "en") or (level and level not in LEVELS):
        raise HTTPException(422, "Bộ lọc không hợp lệ.")
    if not 1 <= len(files) <= runs.MAX_BATCH:
        raise HTTPException(422, f"Mỗi lô từ 1 đến {runs.MAX_BATCH} CV.")
    data = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in ALLOWED:
            raise HTTPException(415, f"'{f.filename}': chỉ nhận PDF, DOCX, PNG, JPG hoặc văn bản TXT.")
        b = await f.read()
        if not b or len(b) > MAX_BYTES:
            raise HTTPException(413, f"'{f.filename}': file rỗng hoặc lớn hơn 10 MB.")
        _check_signature(ext, b, f.filename)
        data.append((f.filename, b))
    filters = {k: v for k, v in {"market": market, "lang": lang, "level": level}.items() if v}
    _need_session(session_id)
    skipped = []
    if session_id:
        seen, fresh = sessions.known_hashes(session_id), []
        for name, b in data:
            h = hashlib.sha256(b).hexdigest()
            if h in seen:
                skipped.append(name)
            else:
                seen.add(h)
                fresh.append((name, b))
        data = fresh
        if not data:
            raise HTTPException(409, "Tất cả CV này đã có trong phiên.")
    batch_id = runs.start_batch(data, max(1, min(10, top_k)), filters, session_id)
    if session_id:
        sessions.add_batch(session_id, batch_id)
    return {"batch_id": batch_id, "skipped_duplicates": skipped}


@app.get("/api/batches/{batch_id}")
def get_batch(batch_id: str):
    b = runs.get_batch(batch_id)
    if b is None:
        raise HTTPException(404, "Không tìm thấy lô này.")
    return b


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    run = runs.get(run_id)
    if run is None:
        raise HTTPException(404, "Không tìm thấy lượt chạy này.")
    return run


@app.post("/api/runs/{run_id}/jobs/{idx}/explain")
def explain_run_job(run_id: str, idx: int):
    """Giải thích độ phù hợp của job thứ idx do LLM lõi viết từ dữ kiện đã kiểm (sinh khi người dùng mở chi tiết,
    cache theo lượt). LLM nhắc kỹ năng ngoài dữ kiện / sai định dạng -> câu mẫu (source = "template")."""
    res = runs.explain_job_text(run_id, idx)
    if res is None:
        raise HTTPException(404, "Không có job này trong lượt đã xong.")
    return res


class JobVote(BaseModel):
    vote: Optional[Literal["up", "down"]] = None


@app.post("/api/runs/{run_id}/jobs/{idx}/feedback")
def vote_run_job(run_id: str, idx: int, body: JobVote):
    """Người dùng đánh giá một việc được gợi ý: up = hợp, down = không hợp, null = bỏ chọn. Lưu theo lượt."""
    res = runs.job_feedback(run_id, idx, body.vote)
    if res is None:
        raise HTTPException(404, "Không có job này trong lượt đã xong.")
    return res


@app.post("/api/runs/{run_id}/career-advice")
def run_career_advice(run_id: str):
    """Lời tư vấn nghề nghiệp do LLM lõi viết từ dữ kiện (kỹ năng nên học, vị trí cấp tiếp theo); web gọi ngay khi
    danh sách việc đã hiện nên không làm chậm lượt chạy."""
    res = runs.career_text(run_id)
    if res is None:
        raise HTTPException(404, "Lượt này chưa có dữ kiện tư vấn.")
    return res


def _no_raw(ev):
    """Câu gốc của mô hình bị bộ lọc chat loại ("raw") chỉ để log / bộ thử, không gửi ra client."""
    return {**ev, "final": {k: v for k, v in ev["final"].items() if k != "raw"}} if "final" in ev else ev


def _sse(events):
    """Mỗi sự kiện {"text"} / {"final"} thành một dòng SSE; web đọc bằng fetch (EventSource không POST được)."""
    return StreamingResponse((f"data: {json.dumps(_no_raw(ev), ensure_ascii=False)}\n\n" for ev in events),
                             media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/runs/{run_id}/jobs/{idx}/explain/stream")
def explain_run_job_stream(run_id: str, idx: int):
    """Như /explain nhưng gửi chữ dần khi LLM đang viết; sự kiện cuối {"final"} là kết quả đã qua kiểm."""
    events = runs.explain_job_stream(run_id, idx)
    if events is None:
        raise HTTPException(404, "Không có job này trong lượt đã xong.")
    return _sse(events)


@app.post("/api/runs/{run_id}/career-advice/stream")
def run_career_advice_stream(run_id: str):
    events = runs.career_stream(run_id)
    if events is None:
        raise HTTPException(404, "Lượt này chưa có dữ kiện tư vấn.")
    return _sse(events)


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    text: str = Field(max_length=2000)


class ChatReq(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: List[ChatTurn] = Field(default_factory=list, max_length=12)


@app.post("/api/runs/{run_id}/chat/stream")
def run_chat_stream(run_id: str, req: ChatReq):
    """HR hỏi về kết quả của một lượt đã xong (CV, việc hợp nhất, cờ bất thường). SSE: {"text"} cộng dồn, rồi {"final"}."""
    events = runs.chat_stream(run_id, req.question.strip(), [t.model_dump() for t in req.history])
    if events is None:
        raise HTTPException(404, "Chỉ hỏi được khi lượt chạy đã xong.")
    return _sse(events)


@app.post("/api/runs/{run_id}/chat")
def run_chat(run_id: str, req: ChatReq):
    """Như /chat/stream nhưng trả một lần: {"text", "source", "note", "seconds"}."""
    events = runs.chat_stream(run_id, req.question.strip(), [t.model_dump() for t in req.history])
    if events is None:
        raise HTTPException(404, "Chỉ hỏi được khi lượt chạy đã xong.")
    return [_no_raw(ev)["final"] for ev in events if "final" in ev][-1]


def _session_chat(session_id: str, req: "ChatReq"):
    if not sessions.exists(session_id):
        raise HTTPException(404, "Không tìm thấy phiên tuyển dụng này.")
    try:
        events = sessions.chat_stream(session_id, req.question.strip(), [t.model_dump() for t in req.history])
    except ValueError as e:  # JD không trích được kỹ năng
        raise HTTPException(400, str(e))
    if events is None:
        raise HTTPException(409, "Phiên chưa có CV nào chạy xong để hỏi.")
    return map(_no_raw, events)


@app.post("/api/sessions/{session_id}/chat/stream")
def session_chat_stream(session_id: str, req: ChatReq):
    """HR hỏi về cả phiên (CV nào hợp JD nhất, ai chưa thấy kỹ năng nào, so sánh CV). SSE: {"text"} cộng dồn, rồi {"final"}."""
    return _sse(_session_chat(session_id, req))


@app.post("/api/sessions/{session_id}/chat")
def session_chat(session_id: str, req: ChatReq):
    """Như /chat/stream nhưng trả một lần: {"text", "source", "note", "seconds"}."""
    return [ev["final"] for ev in _session_chat(session_id, req) if "final" in ev][-1]


class ProfileEdits(BaseModel):
    """Hồ sơ người dùng đã kiểm tra; trường bỏ trống (không gửi) = giữ bản máy đọc."""
    title: Optional[str] = None
    years_experience: Optional[float] = None
    education: Optional[str] = None
    skills: Optional[List[str]] = None
    allow_training: bool = False      # cho phép lưu text CV làm dữ liệu cải thiện mô hình (agent/feedback.py)


@app.post("/api/runs/{run_id}/confirm", status_code=202)
def confirm_run(run_id: str, edits: ProfileEdits):
    try:
        res = runs.confirm(run_id, edits.model_dump(exclude_unset=True))
    except ValueError as e:
        raise HTTPException(422, str(e))
    if res == "not_found":
        raise HTTPException(404, "Không còn hồ sơ chờ kiểm tra (có thể server vừa khởi động lại). Hãy tải CV lại.")
    if res == "not_review":
        raise HTTPException(409, "Lượt này không ở bước kiểm tra hồ sơ.")
    if res == "busy":
        raise HTTPException(429, "Đang xử lý một CV khác. Thử lại sau ít phút.")
    return {"run_id": run_id}


def _split(x: Optional[str]) -> List[str]:
    return [t for t in (x or "").split("|") if t.strip()][:100]


@app.get("/api/suggest")
def suggest_terms(kind: str = "skill", q: str = "", limit: int = 8, exclude: Optional[str] = None):
    if kind not in ("skill", "title"):
        raise HTTPException(422, "kind = skill | title")
    return {"items": suggest.suggest(kind, q[:80], max(1, min(limit, 20)), _split(exclude))}


@app.get("/api/suggest/check")
def check_skills(items: str = ""):
    return {"items": [suggest.check("skill", t[:60]) for t in _split(items)]}


@app.get("/api/suggest/related-skills")
def related_skills(title: str = "", exclude: Optional[str] = None, limit: int = 10):
    return {"items": suggest.related_skills(title, max(1, min(limit, 20)), _split(exclude))}


# --------------------------------------------------------------------------
# Admin (web/admin.py): giám sát, quản lý job, cập nhật Vector DB, quản lý model. Header X-Admin-Token = ADMIN_TOKEN.
# --------------------------------------------------------------------------
def require_admin(x_admin_token: Optional[str] = Header(None)) -> None:
    st = admin.token_status(x_admin_token)
    if st == "disabled":
        raise HTTPException(503, "Trang admin chưa bật: đặt biến môi trường ADMIN_TOKEN rồi khởi động lại server.")
    if st != "ok":
        raise HTTPException(401, "Sai mã admin.")


class NewJob(BaseModel):
    title: str = Field(min_length=2, max_length=300)
    company: str = Field(min_length=1, max_length=300)
    experience: Optional[str] = Field(None, max_length=50)
    description: str = Field(min_length=50, max_length=30000)
    extract_skills: bool = True


class TaskRequest(BaseModel):
    limit: int = Field(50, ge=1, le=5000)  # crawl: số job mới mỗi nguồn


class ModelChoice(BaseModel):
    name: str = Field(min_length=1, max_length=100)


@app.get("/admin", include_in_schema=False)
def admin_page():
    return FileResponse(STATIC / "admin.html")


@app.get("/api/admin/overview", dependencies=[Depends(require_admin)])
def admin_overview():
    return admin.overview()


@app.get("/api/admin/jobs", dependencies=[Depends(require_admin)])
def admin_jobs(q: str = "", limit: int = 20, offset: int = 0):
    return admin.search_jobs(q, limit, offset)


@app.get("/api/admin/jobs/{job_id}", dependencies=[Depends(require_admin)])
def admin_job(job_id: str):
    job = admin.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Không có job này.")
    return job


@app.post("/api/admin/jobs", status_code=201, dependencies=[Depends(require_admin)])
def admin_add_job(job: NewJob):
    if job.experience and job.experience not in LEVELS:
        raise HTTPException(422, f"Cấp độ phải là một trong: {', '.join(LEVELS)}.")
    try:
        return admin.add_job(job.title.strip(), job.company.strip(), job.experience, job.description.strip(), job.extract_skills)
    except RuntimeError as e:
        raise HTTPException(429, str(e))


@app.delete("/api/admin/jobs/{job_id}", dependencies=[Depends(require_admin)])
def admin_delete_job(job_id: str):
    if not admin.delete_job(job_id):
        raise HTTPException(404, "Không có job này.")
    return {"deleted": job_id}


@app.post("/api/admin/tasks/{kind}", status_code=202, dependencies=[Depends(require_admin)])
def admin_start_task(kind: str, req: TaskRequest):
    starters = {"embed-missing": admin.start_embed_missing, "extract-skills": admin.start_extract_skills,
                "crawl": admin.start_crawl, "refresh-meta": admin.start_refresh_meta}
    if kind not in starters:
        raise HTTPException(404, "Việc không tồn tại.")
    try:
        return starters[kind](req.limit)
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.get("/api/admin/tasks", dependencies=[Depends(require_admin)])
def admin_tasks():
    return admin.list_tasks()


@app.put("/api/admin/models/cv-parser", dependencies=[Depends(require_admin)])
def admin_set_cv_parser(choice: ModelChoice):
    try:
        return {"cv_parser": admin.set_cv_parser_model(choice.name.strip())}
    except ValueError as e:
        raise HTTPException(422, str(e))


if __name__ == "__main__":
    # Port 8000 mặc định (Docker map 8000:8000), đổi bằng biến PORT. Không bật reload: agent giữ model trong bộ nhớ.
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
