"""
run.py — crawl job từ các trang tuyển dụng Việt Nam (crawler/sources.py) và nạp vào Vector DB (job_postings).

CHẠY (từ src/):
  python -m crawler.run itviec vietnamworks --limit 20              # chỉ crawl -> data/crawl/<nguồn>.jsonl
  python -m crawler.run itviec vietnamworks --limit 20 --ingest     # crawl + nhúng bge-m3 + ghi Postgres
  python -m crawler.run --ingest-only                               # nạp lại các file jsonl đã crawl
  powershell -ExecutionPolicy Bypass -File crawler/crawl_batches.ps1  # chạy theo lô tới 07:30 (xem file)

Mỗi request cách nhau >= 3 s / host (crawler.http), 20 job/nguồn ~ 1–2 phút. Job đã crawl (jsonl) hoặc đã có trong
DB thì bỏ qua. Nạp DB: cùng cách với ingestion.py (nhúng mô tả + địa điểm/lương, không kèm tiêu đề; fts_tokens do
trigger tạo) rồi upsert vào Qdrant (qdrant_jobs.sync_jobs) và trích sẵn kỹ năng (--no-skills để bỏ). Tin đăng lại
(trùng mô tả / tiêu đề + công ty với job đã có) bị bỏ, không ghi DB; thêm cột source, url, location, salary, date_posted, source_skills, crawled_at nếu chưa có.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

from crawler.http import Blocked, PoliteClient
from crawler.sources import SOURCES, crawl, detect_lang

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "crawl"
_EXTRA_COLS = {"source": "TEXT", "url": "TEXT", "location": "TEXT", "salary": "TEXT", "date_posted": "TEXT",
               "source_skills": "JSONB", "crawled_at": "TIMESTAMPTZ", "lang": "TEXT"}


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8")] if path.exists() else []


def db_job_ids(prefix: str) -> set:
    import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
    from db import get_db_connection

    conn = get_db_connection()
    if conn is None:
        return set()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT job_id FROM job_postings WHERE job_id LIKE %s;", (f"{prefix}-%",))
            return {r[0] for r in cur.fetchall()}
    finally:
        conn.close()


def _norm_company(c: str) -> str:
    return " ".join((c or "").lower().split())


def split_reposts(jobs: List[Dict], cur) -> Tuple[List[Dict], List[Tuple[Dict, str]]]:
    """Tách tin đăng lại -> (job mới, [(tin đăng lại, job_id tin gốc)]). Cùng luật agent/dedupe.py (mô tả giống hệt, hoặc cùng tiêu
    đề gốc + công ty), so với job đã có trong job_postings và với job đứng trước trong cùng lô.
    shortcut: chỉ so với job cùng công ty (1 truy vấn nhỏ), job không ghi công ty không bị gộp; tin đăng lại đổi tên
    công ty sẽ lọt — muốn bắt thì thêm cột hash mô tả có index."""
    from agent.dedupe import desc_key, title_company_key

    def keys(j: Dict) -> List[str]:
        return [f"d:{desc_key(j)}"] + ([f"t:{title_company_key(j)}"] if _norm_company(j.get("company")) else [])

    owner: Dict[str, str] = {}
    companies = sorted({_norm_company(j.get("company")) for j in jobs} - {""})
    if companies:
        cur.execute("SELECT job_id, title, company, description FROM job_postings "
                    "WHERE lower(regexp_replace(btrim(company), '\\s+', ' ', 'g')) = ANY(%s) AND NOT (job_id = ANY(%s));",
                    (companies, [j["job_id"] for j in jobs]))
        for jid, title, company, desc in cur.fetchall():
            for k in keys({"title": title, "company": company, "description": desc}):
                owner.setdefault(k, jid)
    new, dups = [], []
    for j in jobs:
        rep = next((owner[k] for k in keys(j) if k in owner), None)
        if rep:
            dups.append((j, rep))
            continue
        new.append(j)
        for k in keys(j):
            owner.setdefault(k, j["job_id"])
    return new, dups


def embed_text(job: Dict) -> str:
    """Như preprocessing.create_combined_text: mô tả + lương + địa điểm."""
    parts = [job["description"]]
    if job.get("salary"):
        parts.append(f"Mức lương: {job['salary']}")
    if job.get("location"):
        parts.append(f"Địa điểm: {job['location']}")
    return ". ".join(parts)


def ingest(jobs: List[Dict], batch: int = 8, extract_skills: bool = True) -> int:
    """Nạp job mới, bỏ tin đăng lại. extract_skills: trích sẵn kỹ năng (LLM, ~3 s/job) để lượt tìm
    việc đầu tiên gặp job này không phải chờ."""
    import agent.nodes  # noqa: F401
    from psycopg2.extras import Json

    from db import get_db_connection
    from embedding import encode_documents

    if not jobs:
        return 0
    conn = get_db_connection()
    if conn is None:
        raise ConnectionError("Không kết nối được Postgres")
    try:
        with conn, conn.cursor() as cur:
            for col, typ in _EXTRA_COLS.items():
                cur.execute(f"ALTER TABLE job_postings ADD COLUMN IF NOT EXISTS {col} {typ};")
            jobs, dups = split_reposts(jobs, cur)
        if dups:  # bỏ, không ghi DB: jsonl đã giữ job_id nên lần crawl sau không tải lại
            print(f"  bỏ {len(dups)} tin đăng lại: " + ", ".join(f"{j['job_id']}~{rep}" for j, rep in dups[:5]), flush=True)
        if os.getenv("EMBEDDING_DEVICE", "").lower() == "cuda":
            _unload_llm()  # LLM còn giữ VRAM từ lần trước -> bge-m3 thiếu chỗ trên GPU
        n = 0
        for i in range(0, len(jobs), batch):
            part = jobs[i:i + batch]
            vecs = encode_documents([embed_text(j) for j in part], batch_size=batch)
            with conn, conn.cursor() as cur:
                for j, v in zip(part, vecs):
                    cur.execute(
                        "INSERT INTO job_postings (job_id, title, company, experience, description, embedding, source, url, "
                        "location, salary, date_posted, source_skills, crawled_at, lang) "
                        "VALUES (%s,%s,%s,%s,%s,%s::vector,%s,%s,%s,%s,%s,%s,%s,%s) "
                        "ON CONFLICT (job_id) DO UPDATE SET title=EXCLUDED.title, company=EXCLUDED.company, "
                        "experience=EXCLUDED.experience, description=EXCLUDED.description, embedding=EXCLUDED.embedding, "
                        "location=EXCLUDED.location, salary=EXCLUDED.salary, source_skills=EXCLUDED.source_skills, "
                        "crawled_at=EXCLUDED.crawled_at, lang=EXCLUDED.lang, job_skills=NULL, job_skills_model=NULL;",
                        (j["job_id"], j["title"], j["company"] or "(không rõ)", j.get("experience"), j["description"],
                         v.tolist(), j["source"], j["url"], j.get("location"), j.get("salary"), j.get("date_posted"),
                         Json(j.get("skills") or []), j["crawled_at"], j.get("lang") or detect_lang(j["title"] + " " + j["description"])))
            n += len(part)
            print(f"  nạp DB {n}/{len(jobs)}", flush=True)
            try:  # agent tìm trên Qdrant: job mới phải vào cả collection "jobs"
                from qdrant_jobs import sync_jobs

                sync_jobs([j["job_id"] for j in part])
            except Exception as e:  # Qdrant tắt: Postgres đã có, nút "cập nhật Vector DB" của admin nạp bù
                print(f"  Qdrant sync lỗi ({type(e).__name__}: {e})", flush=True)
        if extract_skills and jobs:
            # Nhúng xong hết rồi mới gọi LLM: GPU 4 GB không chứa cùng lúc bge-m3 fp32 (~2,2 GB) và cv2job-core
            # (~2,9 GB) -> tràn sang RAM, trích kỹ năng 17 s/job thay vì ~3 s (đo 2026-10-16)
            _free_embedding_gpu()
            from agent.explain import cached_job_skills

            for k, j in enumerate(jobs, 1):
                try:
                    cached_job_skills(j)
                except Exception as e:  # Ollama tắt: bỏ phần còn lại, agent tự trích khi gặp job (chậm hơn)
                    print(f"  Trích kỹ năng lỗi, bỏ qua ({type(e).__name__}: {e})", flush=True)
                    break
                if k % batch == 0 or k == len(jobs):
                    print(f"  trích kỹ năng {k}/{len(jobs)}", flush=True)
            _unload_llm()
        return n
    finally:
        conn.close()


def _free_embedding_gpu() -> None:
    """Bỏ bge-m3 khỏi GPU (lô sau nạp lại, ~20 s). Chạy trên CPU (web app) thì không làm gì."""
    import embedding

    if embedding._device != "cuda" or embedding._model is None:
        return
    import gc

    import qdrant_jobs
    import torch

    embedding._model, qdrant_jobs._enc = None, None  # qdrant_jobs dùng chung trọng số
    gc.collect()
    torch.cuda.empty_cache()


def _unload_llm() -> None:
    """Ollama nhả model khỏi VRAM ngay (mặc định giữ 5 phút) để lô sau nạp bge-m3 lên GPU không bị thiếu VRAM."""
    import requests

    from agent.explain import DEFAULT_MODEL

    if os.getenv("LLM_BACKEND", "ollama").lower() != "ollama":
        return
    try:
        requests.post(os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate"),
                      json={"model": DEFAULT_MODEL, "keep_alive": 0}, timeout=30)
    except requests.RequestException:
        pass


def ensure_filter_support() -> int:
    """Index theo nguồn (bộ lọc "tin VN mới crawl" tìm chính xác trên tập nhỏ) + bổ sung lang cho job crawl chưa có."""
    import agent.nodes  # noqa: F401
    from db import get_db_connection

    conn = get_db_connection()
    try:
        with conn, conn.cursor() as cur:
            cur.execute("ALTER TABLE job_postings ADD COLUMN IF NOT EXISTS lang TEXT;")
            cur.execute("CREATE INDEX IF NOT EXISTS job_postings_source_idx ON job_postings (source);")
            cur.execute("SELECT job_id, title, description FROM job_postings WHERE source IS NOT NULL AND lang IS NULL;")
            rows = cur.fetchall()
            for jid, title, desc in rows:
                cur.execute("UPDATE job_postings SET lang = %s WHERE job_id = %s;", (detect_lang(f"{title} {desc}"), jid))
        return len(rows)
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser(description="Crawl job Việt Nam (ITviec, VietnamWorks) -> data/crawl + Vector DB")
    ap.add_argument("sources", nargs="*", help=f"nguồn: {', '.join(SOURCES)} (mặc định: tất cả)")
    ap.add_argument("--limit", type=int, default=20, help="số job MỚI tối đa mỗi nguồn")
    ap.add_argument("--ingest", action="store_true", help="nhúng + ghi Postgres các job vừa crawl")
    ap.add_argument("--ingest-only", action="store_true", help="không crawl, nạp lại toàn bộ file jsonl")
    ap.add_argument("--delay", type=float, default=3.0, help="giây tối thiểu giữa 2 request cùng host")
    ap.add_argument("--no-skills", action="store_true", help="không trích sẵn kỹ năng job (LLM) khi nạp")
    ap.add_argument("--fix-filters", action="store_true", help="tạo index nguồn + bổ sung cột lang cho job crawl cũ")
    a = ap.parse_args()
    bad = [x for x in a.sources if x not in SOURCES]  # argparse 3.10 lỗi với choices + nargs="*" khi không truyền
    if bad:
        ap.error(f"nguồn không hỗ trợ: {bad}; chọn trong {list(SOURCES)}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if a.fix_filters:
        print(f"Bổ sung lang cho {ensure_filter_support()} job crawl")
        return
    if a.ingest_only:
        done = set().union(*(db_job_ids(s) for s in SOURCES))
        jobs = [j for s in SOURCES for j in load_jsonl(OUT_DIR / f"{s}.jsonl") if j["job_id"] not in done]
        print(f"Bỏ qua {len(done)} job đã có trong DB; nạp {len(jobs)} job", flush=True)
        print(f"Nạp {ingest(jobs, extract_skills=not a.no_skills)} job từ {OUT_DIR}")
        return

    client, new_jobs, t0 = PoliteClient(a.delay), [], time.perf_counter()
    for name in a.sources or list(SOURCES):
        src, path = SOURCES[name], OUT_DIR / f"{name}.jsonl"
        seen = {j["job_id"] for j in load_jsonl(path)} | (db_job_ids(name) if a.ingest else set())
        print(f"[{name}] đã có {len(seen)} job; crawl tối đa {a.limit} job mới", flush=True)
        got = []
        try:
            with path.open("a", encoding="utf-8") as f:
                for job in crawl(src, client, a.limit, seen):
                    f.write(json.dumps(job, ensure_ascii=False) + "\n")
                    f.flush()
                    got.append(job)
                    print(f"  {len(got)}. {job['title'][:60]} — {job['company'][:30]} [{job['experience']}]", flush=True)
        except Blocked as e:
            print(f"[{name}] DỪNG: {e}")
        except Exception as e:  # lỗi 1 nguồn (vd sitemap 404) không làm mất job đã tải của nguồn khác
            print(f"[{name}] LỖI, bỏ qua nguồn: {type(e).__name__}: {e}")
        new_jobs += got
        print(f"[{name}] +{len(got)} job", flush=True)
    print(f"Crawl xong: {len(new_jobs)} job, {client.n_requests} request, {time.perf_counter() - t0:.0f}s")
    if a.ingest:
        print(f"Đã nạp {ingest(new_jobs, extract_skills=not a.no_skills)} job vào job_postings")
        ensure_filter_support()


if __name__ == "__main__":
    main()
