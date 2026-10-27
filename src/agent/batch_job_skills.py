"""
batch_job_skills.py
--------------------
Trích SẴN kỹ năng cho job trong Postgres (cột job_postings.job_skills), để bước rerank / giải thích của Agent
CV -> Job không phải gọi LLM lúc người dùng chờ (demo 2026-10-12: rank_jobs 150–180 s vì trích 10 job mới).

Chạy được nhiều lần, tiếp tục từ chỗ dừng (chỉ lấy job còn thiếu, theo id tăng dần). Toàn bộ 94k job với
qwen2.5:3b (mặc định) trên RTX 3050 4 GB ~3 s/job (~80 giờ; qwen3:4b ~10 s/job) -> chạy dần, hoặc trên GPU mạnh hơn.

CHẠY (từ src/):
  python -m agent.batch_job_skills --init                 # thêm cột + nhập cache cũ data/cache/job_skills.jsonl
  python -m agent.batch_job_skills --limit 500            # trích thêm 500 job còn thiếu
  python -m agent.batch_job_skills --limit 5000 --vn      # chỉ tin Việt Nam (phạm vi mặc định của web)
  python -m agent.batch_job_skills --vectors --vn         # encode sẵn cụm kỹ năng job (bge-m3) vào skill_phrase_emb
  python -m agent.batch_job_skills --status
"""

from __future__ import annotations

import argparse
import json
import time

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.explain import DEFAULT_MODEL, JOB_SKILLS_CACHE, extract_job_skills, skills_label


def import_cache(model: str) -> int:
    """Đưa kết quả đã trích trong data/cache/job_skills.jsonl (trước khi có cột DB) vào Postgres."""
    from db import store_job_skills

    if not JOB_SKILLS_CACHE.exists():
        return 0
    rows = {}
    for line in JOB_SKILLS_CACHE.open(encoding="utf-8"):
        d = json.loads(line)
        m, _, jid = d["key"].partition("|")
        if m == skills_label(model):
            rows[jid] = d["skills"]
    return store_job_skills(list(rows.items()), skills_label(model))


def warm_vectors(model: str, vn_only: bool, chunk: int = 256) -> int:
    """Encode sẵn cụm kỹ năng của job đã trích vào skill_phrase_emb (SkillMatcher.warm). Thiếu bước này thì lượt chạy
    không gọi LLM vẫn chậm: đo 2026-10-27, cụm mới encode trên CPU ~3 cụm/s -> rank_jobs 40–75 s.
    Nhanh nhất khi chạy trên GPU (EMBEDDING_DEVICE=cuda, không đặt RETRIEVAL_URL) — gỡ LLM khỏi VRAM trước."""
    from agent.explain import EMB_LABEL, SkillMatcher, normalize_skills
    from crawler.run import _unload_llm
    from db import fetch_phrase_vectors, get_db_connection

    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT job_skills FROM job_postings WHERE job_skills_model = %s"
                        + (" AND source IN ('itviec', 'vietnamworks')" if vn_only else "") + ";", (skills_label(model),))
            rows = cur.fetchall()
    finally:
        conn.close()
    phrases = list(dict.fromkeys(p for (sk,) in rows for p in normalize_skills(json.loads(sk) if isinstance(sk, str) else sk)))
    have = fetch_phrase_vectors(phrases, EMB_LABEL)
    miss = [p for p in phrases if p not in have]
    print(f"{len(phrases)} cụm kỹ năng, thiếu vector {len(miss)}")
    _unload_llm()
    matcher, t0 = SkillMatcher(), time.perf_counter()
    for i in range(0, len(miss), chunk):
        matcher.warm(miss[i:i + chunk])  # encode + lưu Postgres
        print(f"  {min(i + chunk, len(miss))}/{len(miss)} — {time.perf_counter() - t0:.0f}s", flush=True)
    return len(miss)


def main():
    ap = argparse.ArgumentParser(description="Trích sẵn kỹ năng job vào Postgres")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--init", action="store_true", help="Thêm cột job_skills + nhập cache jsonl cũ")
    ap.add_argument("--limit", type=int, default=0, help="Số job còn thiếu cần trích lần này")
    ap.add_argument("--batch", type=int, default=20, help="Ghi DB sau mỗi N job")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--vectors", action="store_true", help="Encode sẵn cụm kỹ năng job vào skill_phrase_emb")
    ap.add_argument("--vn", action="store_true", help="Chỉ tin Việt Nam (phạm vi mặc định của web, ~4,3k job)")
    a = ap.parse_args()

    from db import count_job_skills, ensure_job_skills_columns, jobs_missing_skills, store_job_skills

    if a.init:
        ensure_job_skills_columns()
        print(f"Đã thêm cột; nhập {import_cache(a.model)} job từ cache jsonl.")
    if a.limit:
        jobs = jobs_missing_skills(skills_label(a.model), a.limit, vn_only=a.vn)
        buf, done, failed, t0 = [], 0, 0, time.perf_counter()
        for i, job in enumerate(jobs, 1):
            try:
                skills, _, _ = extract_job_skills(job, a.model)
                buf.append((job["job_id"], skills))
            except Exception as e:
                failed += 1
                print(f"  lỗi job {job['job_id']}: {type(e).__name__}: {e}")
            if len(buf) >= a.batch or i == len(jobs):
                done += store_job_skills(buf, skills_label(a.model))
                buf = []
                rate = (time.perf_counter() - t0) / i
                print(f"  {i}/{len(jobs)} ({done} ghi, {failed} lỗi) — {rate:.1f} s/job", flush=True)
    if a.vectors:
        warm_vectors(a.model, a.vn)
    have, total = count_job_skills(skills_label(a.model))
    print(f"Trạng thái {skills_label(a.model)}: {have}/{total} job đã có kỹ năng ({have / max(total, 1):.2%}).")


if __name__ == "__main__":
    main()
