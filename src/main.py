"""
main.py — Web app + API cho Agent gợi ý việc làm (CV -> Job).

  GET  /                    giao diện (src/web/static)
  POST /api/runs            tải CV (PDF / DOCX / PNG / JPG, <= 10 MB) -> {"run_id"}; agent chạy nền
  GET  /api/runs/{run_id}   tiến độ từng bước + kết quả khi xong (xem lại được sau khi khởi động lại server)
  GET  /api/health          trạng thái, có lượt nào đang chạy không
  GET  /docs                Swagger (FastAPI tự sinh)

CHẠY (từ src/):  python main.py      -> http://localhost:8000
Cần Postgres cv_matching (job_postings) + Ollama (qwen2.5:3b, qwen3:4b) như Agent.
"""

import os
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Console Windows mặc định cp1252 -> print tiếng Việt trong các node làm hỏng cả lượt chạy
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from web import runs  # noqa: E402

ALLOWED = {".pdf", ".docx", ".png", ".jpg", ".jpeg"}
MAX_BYTES = 10 * 1024 * 1024
STATIC = _SRC / "web" / "static"

app = FastAPI(title="AI Recruitment Agent", description="Gợi ý việc làm từ CV (LangGraph + RAG + rerank)")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.on_event("startup")
def _warm_up():
    runs.warm_up()


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "running", "busy": runs.busy()}


@app.post("/api/runs", status_code=202)
async def create_run(file: UploadFile = File(...), top_k: int = Form(5)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(415, f"Chỉ nhận CV dạng PDF, DOCX, PNG hoặc JPG (file đang là '{ext or 'không rõ'}').")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "CV lớn hơn 10 MB. Hãy xuất lại PDF nhẹ hơn hoặc chụp ảnh trang đầu.")
    if not data:
        raise HTTPException(400, "File rỗng.")
    run_id = runs.start(file.filename, data, max(1, min(10, top_k)))
    if run_id is None:
        raise HTTPException(429, "Đang xử lý một CV khác. Thử lại sau khi lượt đó xong.")
    return {"run_id": run_id}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    run = runs.get(run_id)
    if run is None:
        raise HTTPException(404, "Không tìm thấy lượt chạy này.")
    return run


if __name__ == "__main__":
    # Port 8000 mặc định (Docker map 8000:8000), đổi bằng biến PORT. Không bật reload: agent giữ model trong bộ nhớ.
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
