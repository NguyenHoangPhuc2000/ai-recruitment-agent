from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

import agent.graph.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.dedupe import desc_key
from agent.explain import MAX_JOB_CHARS, _JOB_SKILLS_PROMPT, _JOB_SKILLS_PROMPT_V2

OUT = Path(__file__).resolve().parents[2] / "data" / "sft" / "job_skills_jobs.jsonl"


def eval_jobs() -> tuple:
    """(job_id, desc_key) của mọi job trong bộ eval CV -> Job."""
    from agent.Eval.eval_rerank import load_candidates
    from agent.Eval.eval_search_speed import LABEL_FILES, read_labels

    ids, keys = set(), set()
    for pool in ("rawtext", "p1-idf-semantic", "p10-idf-semantic"):
        try:
            for c in load_candidates(pool).values():
                for j in c["jobs"]:
                    ids.add(str(j["job_id"]))
                    keys.add(desc_key(j))
        except FileNotFoundError:
            pass
    for p in LABEL_FILES:
        for pair in read_labels(p):
            ids.update(str(x) for x in pair)
    return ids, keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    from db import get_db_connection

    bad_ids, bad_keys = eval_jobs()
    print(f"Loại {len(bad_ids)} job_id / {len(bad_keys)} mô tả của bộ eval")
    conn = get_db_connection()
    with conn.cursor() as cur:
        cur.execute("SELECT setseed(%s);", (a.seed / 100,))
        cur.execute("SELECT job_id, title, description FROM job_postings WHERE length(description) > 300 "
                    "ORDER BY random() LIMIT %s;", (a.n * 3,))
        rows = cur.fetchall()
    conn.close()
    out, seen = [], set(bad_keys)
    for jid, title, desc in rows:
        job = {"job_id": str(jid), "title": title, "description": desc}
        k = desc_key(job)
        if str(jid) in bad_ids or k in seen:
            continue
        seen.add(k)
        d = (desc or "")[:MAX_JOB_CHARS]
        out.append({"job_id": str(jid), "title": title,
                    "teacher_prompt": _JOB_SKILLS_PROMPT.format(title=title, description=d),
                    "student_prompt": _JOB_SKILLS_PROMPT_V2.format(title=title, description=d),
                    "job_text": f"{title} {desc}"})
        if len(out) == a.n:
            break
    random.Random(a.seed).shuffle(out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Đã ghi {len(out)} job -> {OUT}")


if __name__ == "__main__":
    main()
