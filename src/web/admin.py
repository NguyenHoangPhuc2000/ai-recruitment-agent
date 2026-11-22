"""
admin.py
---------
Phần admin của web app (đề FA26AI45: quản lý job, giám sát, cập nhật Vector DB, quản lý model).

  - Giám sát   : tổng hợp logs/web_runs/*.json (thời gian từng bước, lỗi, tỉ lệ người dùng sửa hồ sơ) + DB + Ollama.
  - Job        : tìm / xem / thêm / xoá job trong job_postings. Job thêm mới được nhúng bge-m3 ngay (cùng cách với
                 ingestion: nhúng phần mô tả, không kèm tiêu đề); fts_tokens do trigger của DB tự tạo.
  - Vector DB  : việc nền "nhúng job thiếu vector" và "trích sẵn kỹ năng cho N job" (agent.batch_job_skills).
                 Mỗi lô nhỏ giữ khoá máy của web (runs._busy) -> lượt của ứng viên chen vào giữa các lô được.
  - Model      : xem model từng bước; đổi model đọc CV lúc chạy (parsers.cv_parser.CV_PARSER_MODEL).

Bảo vệ bằng biến môi trường ADMIN_TOKEN (header X-Admin-Token). Không đặt ADMIN_TOKEN -> mọi API admin trả 503.
"""

from __future__ import annotations

import hmac
import json
import os
import statistics
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

import requests

from web import runs

_tasks: Dict[str, Dict[str, Any]] = {}
_tasks_lock = threading.Lock()
BATCH = 8  # job mỗi lô của việc nền (ngắn để lượt của ứng viên không phải chờ lâu)


# --------------------------------------------------------------------------
# Xác thực
# --------------------------------------------------------------------------
def token_status(token: Optional[str]) -> str:
    """"ok" | "disabled" (chưa đặt ADMIN_TOKEN) | "denied"."""
    expected = os.getenv("ADMIN_TOKEN", "")
    if not expected:
        return "disabled"
    return "ok" if token and hmac.compare_digest(token.encode(), expected.encode()) else "denied"


def _db():
    import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
    from db import get_db_connection

    conn = get_db_connection()
    if conn is None:
        raise ConnectionError("Không kết nối được Postgres")
    return conn


def _sync_qdrant(job_ids: List[str]) -> Optional[str]:
    """Postgres đã ghi xong; Qdrant tắt không làm hỏng thao tác (nút "cập nhật Vector DB" bù lại sau). Trả lỗi nếu có."""
    try:
        from qdrant_jobs import sync_jobs

        sync_jobs(job_ids)
    except Exception as e:
        print(f"[admin] Qdrant sync lỗi ({type(e).__name__}: {e})")
        return f"Qdrant: {type(e).__name__}: {e}"
    return None


# --------------------------------------------------------------------------
# Giám sát
# --------------------------------------------------------------------------
def _pct(xs: List[float], q: float) -> Optional[float]:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))], 1)


def run_stats(limit: int = 200) -> Dict[str, Any]:
    """Tổng hợp các lượt web gần nhất (logs/web_runs/*.json)."""
    files = sorted(runs.RUN_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    recs = []
    for p in files:
        try:
            recs.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    steps: Dict[str, List[float]] = {}
    for r in recs:
        if r.get("status") != "done":
            continue
        for s in r.get("steps") or []:
            if s.get("seconds") is not None and s["node"] != "review":
                steps.setdefault(s["node"], []).append(float(s["seconds"]))
    done = [r for r in recs if r.get("status") == "done"]
    reviewed = [r for r in done if r.get("review")]
    edited = [r for r in reviewed if r["review"].get("changed")]
    field_counts: Dict[str, int] = {}
    for r in edited:
        for f in r["review"]["changed"]:
            field_counts[f] = field_counts.get(f, 0) + 1
    actions: Dict[str, int] = {}
    n_adjusted = 0
    for r in done:
        ds = (r.get("result") or {}).get("decisions") or []
        n_adjusted += bool(ds)
        for d in ds:
            actions[d["action"]] = actions.get(d["action"], 0) + 1
    labels = dict(runs.STEPS)
    recent = [{"id": r["id"], "filename": r.get("filename"), "status": r.get("status"), "seconds": r.get("seconds"),
               "created_at": r.get("created_at"), "n_jobs": len((r.get("result") or {}).get("jobs") or []),
               "edited": (r.get("review") or {}).get("changed"), "error": r.get("error")} for r in recs[:15]]
    return {
        "n_runs": len(recs), "n_done": len(done), "n_error": sum(r.get("status") == "error" for r in recs),
        "n_empty": sum(not (r.get("result") or {}).get("jobs") for r in done),
        "total_s": {"p50": _pct([r["seconds"] for r in done if r.get("seconds")], .5),
                    "p95": _pct([r["seconds"] for r in done if r.get("seconds")], .95)},
        "steps": [{"node": n, "label": labels.get(n, n), "n": len(v), "p50": _pct(v, .5), "p95": _pct(v, .95),
                   "mean": round(statistics.mean(v), 1)} for n, v in steps.items()],
        "review": {"n": len(reviewed), "n_edited": len(edited), "fields": field_counts},
        "agent": {"n_runs_adjusted": n_adjusted, "actions": actions},
        "recent": recent,
    }


def ollama_status() -> Dict[str, Any]:
    from parsers.jd_parser import LOCAL_LLM_URL

    base = LOCAL_LLM_URL.rsplit("/api/", 1)[0]
    try:
        tags = requests.get(f"{base}/api/tags", timeout=5).json().get("models", [])
        ps = requests.get(f"{base}/api/ps", timeout=5).json().get("models", [])
        return {"ok": True, "models": sorted(m["name"] for m in tags),
                "loaded": [{"name": m["name"], "size_vram_gb": round(m.get("size_vram", 0) / 2**30, 2)} for m in ps]}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "models": [], "loaded": []}


def db_stats() -> Dict[str, Any]:
    from agent.explain import DEFAULT_MODEL, skills_label

    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*), count(embedding), count(*) FILTER (WHERE job_skills_model = %s), "
                        "count(*) FILTER (WHERE job_id LIKE 'admin-%%'), count(*) FILTER (WHERE job_id LIKE 'itviec-%%'), "
                        "count(*) FILTER (WHERE job_id LIKE 'vietnamworks-%%') FROM job_postings;", (skills_label(DEFAULT_MODEL),))
            total, emb, skills, added, itviec, vnw = cur.fetchone()
            cur.execute("SELECT experience, count(*) FROM job_postings GROUP BY 1 ORDER BY 2 DESC;")
            levels = [{"level": r[0] or "(trống)", "n": r[1]} for r in cur.fetchall()]
        out = {"total": total, "with_embedding": emb, "with_skills": skills, "added_by_admin": added,
               "crawled": {"itviec": itviec, "vietnamworks": vnw},
               "skills_label": skills_label(DEFAULT_MODEL), "levels": levels}
    finally:
        conn.close()
    try:  # metadata trong Qdrant theo luật cũ (job_sections.META_VERSION đổi) -> nút "Cập nhật metadata"
        from job_sections import META_VERSION
        from qdrant_jobs import COLLECTION, client, stale_meta_count

        out["qdrant"] = {"points": client().count(COLLECTION, exact=True).count, "stale_meta": stale_meta_count(),
                         "meta_version": META_VERSION}
    except Exception as e:
        out["qdrant"] = {"error": f"Qdrant: {type(e).__name__}: {e}"}
    return out


def models() -> Dict[str, Any]:
    import agent.nodes  # noqa: F401
    import parsers.cv_parser as cvp
    from agent.explain import DEFAULT_MODEL, skills_label
    from agent.rerank import WEIGHTS
    from config import settings
    from embedding import get_device
    from parsers.jd_parser import LOCAL_LLM_MODEL

    return {"cv_parser": cvp.CV_PARSER_MODEL, "job_skills": DEFAULT_MODEL, "job_skills_label": skills_label(DEFAULT_MODEL),
            "jd_parser": LOCAL_LLM_MODEL, "embedding": settings.embedding_model_name, "embedding_device": get_device(),
            "rerank_weights": WEIGHTS, "ivfflat_probes": settings.ivfflat_probes}


def set_cv_parser_model(name: str) -> str:
    """Đổi model đọc CV lúc chạy (lượt sau dùng ngay). Chỉ nhận model đang có trong Ollama."""
    import parsers.cv_parser as cvp

    available = ollama_status()["models"]
    if name not in available and f"{name}:latest" not in available:
        raise ValueError(f"Ollama không có model '{name}'. Hiện có: {', '.join(available) or 'không kết nối được'}")
    cvp.CV_PARSER_MODEL = name
    return name


def overview() -> Dict[str, Any]:
    out: Dict[str, Any] = {"busy": runs.busy(), "runs": run_stats(), "ollama": ollama_status(), "models": models(),
                           "tasks": list_tasks()}
    try:
        from agent.feedback import stats as feedback_stats

        out["feedback"] = feedback_stats()
    except Exception as e:
        out["feedback"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        out["db"] = db_stats()
    except Exception as e:
        out["db"] = {"error": f"{type(e).__name__}: {e}"}
    return out


# --------------------------------------------------------------------------
# Job
# --------------------------------------------------------------------------
_COLS = "job_id, title, company, experience, (embedding IS NOT NULL), job_skills, job_skills_model"


def _row(r) -> Dict[str, Any]:
    return {"job_id": r[0], "title": r[1], "company": r[2], "experience": r[3], "has_embedding": r[4],
            "skills": r[5] or [], "skills_model": r[6]}


def search_jobs(q: str = "", limit: int = 20, offset: int = 0) -> Dict[str, Any]:
    q = (q or "").strip()[:200]
    limit, offset = max(1, min(100, limit)), max(0, offset)
    conn = _db()
    try:
        with conn.cursor() as cur:
            if q:
                like = f"%{q}%"
                cur.execute(f"SELECT {_COLS} FROM job_postings WHERE title ILIKE %s OR company ILIKE %s OR job_id LIKE %s "
                            "ORDER BY id DESC LIMIT %s OFFSET %s;", (like, like, f"{q}%", limit + 1, offset))
            else:
                cur.execute(f"SELECT {_COLS} FROM job_postings ORDER BY id DESC LIMIT %s OFFSET %s;", (limit + 1, offset))
            rows = cur.fetchall()
        return {"items": [_row(r) for r in rows[:limit]], "has_more": len(rows) > limit, "offset": offset}
    finally:
        conn.close()


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT {_COLS}, description FROM job_postings WHERE job_id = %s;", (job_id,))
            r = cur.fetchone()
        return {**_row(r), "description": r[7]} if r else None
    finally:
        conn.close()


def add_job(title: str, company: str, experience: Optional[str], description: str, extract_skills: bool) -> Dict:
    """Thêm 1 job: nhúng bge-m3 phần mô tả (như ingestion), trigger DB tạo fts_tokens; tuỳ chọn trích kỹ năng."""
    from embedding import encode_documents

    job_id = f"admin-{uuid.uuid4().hex[:10]}"
    if not runs._busy.acquire(timeout=5):  # dùng chung CPU/GPU với lượt của ứng viên
        raise RuntimeError("Máy đang xử lý CV của ứng viên. Thử lại sau ít phút.")
    try:
        vec = encode_documents([description], batch_size=1)[0].tolist()
        conn = _db()
        try:
            with conn, conn.cursor() as cur:
                cur.execute("INSERT INTO job_postings (job_id, title, company, experience, description, embedding) "
                            "VALUES (%s, %s, %s, %s, %s, %s::vector);",
                            (job_id, title, company, experience or None, description, vec))
        finally:
            conn.close()
        _sync_qdrant([job_id])
        if extract_skills:
            from agent.explain import cached_job_skills

            cached_job_skills({"job_id": job_id, "title": title, "description": description})
    finally:
        runs._busy.release()
    return get_job(job_id)


def delete_job(job_id: str) -> bool:
    conn = _db()
    try:
        with conn, conn.cursor() as cur:
            cur.execute("DELETE FROM job_postings WHERE job_id = %s;", (job_id,))
            deleted = cur.rowcount > 0
    finally:
        conn.close()
    try:  # hybrid_search đã bỏ job không còn trong Postgres; xoá point để không chiếm chỗ top-K
        from qdrant_jobs import delete_jobs

        delete_jobs([job_id])
    except Exception as e:
        print(f"[admin] Qdrant xoá lỗi ({type(e).__name__}: {e})")
    return deleted


# --------------------------------------------------------------------------
# Việc nền: cập nhật Vector DB
# --------------------------------------------------------------------------
def _ingestion(path: str, limit: Optional[int] = None):
    """Crawl / trích kỹ năng chạy ở service ingestion (ingestion_service.py) khi có INGESTION_URL; None = chạy tại chỗ."""
    url = os.getenv("INGESTION_URL", "").rstrip("/")
    if not url:
        return None
    r = (requests.post(url + path, json={"limit": limit}, timeout=30) if limit is not None
         else requests.get(url + path, timeout=10))
    if r.status_code == 409:
        raise RuntimeError(r.json().get("detail", "Đang có việc cùng loại chạy."))
    r.raise_for_status()
    return r.json()


def list_tasks() -> List[Dict[str, Any]]:
    with _tasks_lock:
        local = [dict(t) for t in _tasks.values()]
    try:
        local += _ingestion("/tasks") or []
    except requests.RequestException as e:  # service ingestion tắt: vẫn hiện việc tại chỗ
        print(f"[admin] ingestion /tasks lỗi ({type(e).__name__}: {e})")
    return sorted(local, key=lambda t: -t["started_at"])[:10]


def _running(kind: str) -> bool:
    with _tasks_lock:
        return any(t["kind"] == kind and t["status"] == "running" for t in _tasks.values())


def _new_task(kind: str, label: str, total: int) -> Dict[str, Any]:
    t = {"id": uuid.uuid4().hex[:8], "kind": kind, "label": label, "status": "running", "done": 0, "failed": 0,
         "total": total, "started_at": time.time(), "finished_at": None, "error": None}
    with _tasks_lock:
        _tasks[t["id"]] = t
    return t


def _finish(t: Dict[str, Any], error: Optional[str] = None) -> None:
    t.update(status="error" if error else "done", error=error, finished_at=time.time())


def start_embed_missing(limit: int) -> Dict[str, Any]:
    """Nhúng các job chưa có vector (vd job thêm bằng SQL / ingest dở) + nạp vào Qdrant các job Postgres có mà
    Qdrant chưa có (job thêm khi Qdrant tắt, hoặc trước khi có sync_jobs)."""
    if _running("embed"):
        raise RuntimeError("Đang có việc nhúng job chạy.")
    from qdrant_jobs import COLLECTION, client, existing_job_ids

    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT job_id, description FROM job_postings WHERE embedding IS NULL ORDER BY id LIMIT %s;", (limit,))
            todo = cur.fetchall()
            cur.execute("SELECT job_id FROM job_postings ORDER BY id;")
            pg_ids = [r[0] for r in cur.fetchall()]
    finally:
        conn.close()
    try:
        in_qdrant = existing_job_ids(client(), COLLECTION)
        to_qdrant = [j for j in pg_ids if j not in in_qdrant][:limit]
    except Exception as e:
        print(f"[admin] Qdrant không đọc được ({type(e).__name__}: {e}) -> chỉ nhúng Postgres")
        to_qdrant = []
    t = _new_task("embed", f"Nhúng job thiếu vector (Postgres {len(todo)}, Qdrant {len(to_qdrant)})",
                  len(todo) + len(to_qdrant))

    def work():
        from embedding import encode_documents

        try:
            for i in range(0, len(todo), BATCH):
                part = todo[i:i + BATCH]
                with runs._busy:
                    vecs = encode_documents([d or "" for _, d in part], batch_size=BATCH)
                    conn = _db()
                    try:
                        with conn, conn.cursor() as cur:
                            for (jid, _), v in zip(part, vecs):
                                cur.execute("UPDATE job_postings SET embedding = %s::vector WHERE job_id = %s;",
                                            (v.tolist(), jid))
                    finally:
                        conn.close()
                t["done"] += len(part)
            for i in range(0, len(to_qdrant), BATCH):
                part = to_qdrant[i:i + BATCH]
                with runs._busy:
                    err = _sync_qdrant(part)
                if err:
                    t["failed"] += len(part)
                    t["error"] = err
                else:
                    t["done"] += len(part)
            _finish(t, t["error"])
        except Exception as e:
            _finish(t, f"{type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True).start()
    return t


def start_refresh_meta(batch: int) -> Dict[str, Any]:
    """Metadata job trong Qdrant theo luật hiện tại (qdrant_jobs.refresh_metadata): chỉ point meta_version cũ,
    set_payload từ Postgres, không nhúng lại (66k job ~ vài phút, không dùng GPU)."""
    if _running("refresh-meta"):
        raise RuntimeError("Đang cập nhật metadata.")
    from job_sections import META_VERSION
    from qdrant_jobs import refresh_metadata, stale_meta_count

    t = _new_task("refresh-meta", f"Cập nhật metadata Qdrant theo luật {META_VERSION}", stale_meta_count())

    def work():
        try:
            st = refresh_metadata(batch=max(50, batch), progress=lambda n: t.update(done=n))
            t["failed"] = st["missing_in_pg"]
            _finish(t, f"{st['missing_in_pg']} point không còn job trong Postgres" if st["missing_in_pg"] else None)
        except Exception as e:
            _finish(t, f"{type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True).start()
    return t


def start_crawl(limit: int) -> Dict[str, Any]:
    """Crawl tối đa `limit` job MỚI mỗi nguồn (ITviec, VietnamWorks — crawler/sources.py) rồi nhúng + ghi DB.
    Phần tải trang không cần khoá máy (chỉ mạng, >= 3 s/request); phần nhúng giữ runs._busy theo lô."""
    # shortcut: crawl ở service ingestion thì từ điển gợi ý (suggest) của app không tự làm mới, cần khởi động lại app
    remote = _ingestion("/crawl", limit)
    if remote is not None:
        return remote
    if _running("crawl"):
        raise RuntimeError("Đang có việc crawl chạy.")
    from crawler.run import OUT_DIR, db_job_ids, ingest, load_jsonl
    from crawler.sources import SOURCES, crawl
    from crawler.http import Blocked, PoliteClient

    t = _new_task("crawl", f"Crawl {', '.join(SOURCES)} (tối đa {limit} job mới/nguồn)", limit * len(SOURCES))

    def work():
        try:
            client, jobs = PoliteClient(), []
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            for name, src in SOURCES.items():
                path = OUT_DIR / f"{name}.jsonl"
                seen = {j["job_id"] for j in load_jsonl(path)} | db_job_ids(name)
                try:
                    with path.open("a", encoding="utf-8") as f:
                        for job in crawl(src, client, limit, seen):
                            f.write(json.dumps(job, ensure_ascii=False) + "\n")
                            jobs.append(job)
                            t["done"] = len(jobs)
                except Exception as e:  # bị chặn / sitemap lỗi ở 1 nguồn: ghi lại, vẫn nạp job đã tải
                    t["failed"] += 1
                    t["error"] = f"{name}: {type(e).__name__}: {e}"
            t["label"] += f" — tải {len(jobs)} job, đang nhúng"
            for i in range(0, len(jobs), BATCH):
                with runs._busy:
                    ingest(jobs[i:i + BATCH], batch=BATCH)
            t["total"] = t["done"] = len(jobs)
            if jobs:
                from web import suggest

                suggest.reset()  # chức danh / kỹ năng mới vào từ điển gợi ý
            t["label"] = t["label"].replace("đang nhúng", "đã nạp DB")
            _finish(t, t["error"] if not jobs and t["error"] else None)
        except Exception as e:
            _finish(t, f"{type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True).start()
    return t


def start_extract_skills(limit: int) -> Dict[str, Any]:
    """Trích sẵn kỹ năng cho `limit` job chưa có (như agent.batch_job_skills) -> rank_jobs không phải gọi LLM."""
    remote = _ingestion("/extract-skills", limit)
    if remote is not None:
        return remote
    if _running("skills"):
        raise RuntimeError("Đang có việc trích kỹ năng chạy.")
    from agent.explain import DEFAULT_MODEL, extract_job_skills, skills_label
    from db import jobs_missing_skills, store_job_skills

    label = skills_label(DEFAULT_MODEL)
    todo = jobs_missing_skills(label, limit)
    t = _new_task("skills", f"Trích kỹ năng ({label})", len(todo))

    def work():
        try:
            for i in range(0, len(todo), BATCH):
                rows = []
                with runs._busy:
                    for job in todo[i:i + BATCH]:
                        try:
                            rows.append((job["job_id"], extract_job_skills(job, DEFAULT_MODEL)[0]))
                        except Exception:
                            t["failed"] += 1
                    store_job_skills(rows, label)
                t["done"] += len(todo[i:i + BATCH])
            _finish(t)
        except Exception as e:
            _finish(t, f"{type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True).start()
    return t
