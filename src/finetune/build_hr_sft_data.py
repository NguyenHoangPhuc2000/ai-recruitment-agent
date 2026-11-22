"""
build_hr_sft_data.py
---------------------
Dựng dữ kiện cho 2 nhiệm vụ "suy luận HR" của LLM lõi (agent/hr_reasoning.py) để thầy qwen3:4b viết câu trả lời trên
Colab (colab_multitask_qlora.ipynb). Dữ kiện tính bằng CHÍNH code của agent -> định dạng khớp lúc chạy thật:

  - Job: 1.600 job đã xuất (export_job_skills_jobs.py, đã loại job của bộ eval) + nhãn kỹ năng của thầy
    (data/sft/job_skills_teacher.jsonl, lọc như notebook: bỏ đuôi, có căn cứ trong JD, >= 3 mục).
  - CV: hồ sơ CV tổng hợp của cv_parse_train.jsonl (nhãn chính xác) + text CV trong prompt.
  - Ghép: bge-m3 nhúng "chức danh + kỹ năng" của CV và job; mỗi CV lấy job gần nhất (ca hợp) + 1 job ngẫu nhiên
    (ca không hợp) -> explain_job() tính khớp / thiếu; top-5 gần nhất -> career.skill_gaps(); vị trí cấp tiếp theo
    gần nhất trong tập job (career.current_level / next_level) -> đã có / cần bổ sung.

CHẠY (từ src/, cần Postgres để lấy cấp độ + mô tả job):  python -m finetune.build_hr_sft_data
ĐẦU RA: data/sft/hr_tasks.jsonl  {task, id, prompt, facts}  +  data/sft/hr_vocab.json (từ vựng kỹ năng để kiểm bịa)
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.career import _base_title, current_level, next_level, skill_gaps
from agent.Eval.eval_explain import grounded
from agent.explain import SkillMatcher, cv_phrases, explain_job, normalize_skills
from agent.hr_reasoning import career_facts, explain_facts, render_career, render_explain

SFT = Path(__file__).resolve().parents[2] / "data" / "sft"


def load_jobs() -> list:
    from db import get_db_connection

    jobs = {d["job_id"]: d for d in map(json.loads, (SFT / "job_skills_jobs.jsonl").open(encoding="utf-8"))}
    for t in map(json.loads, (SFT / "job_skills_teacher.jsonl").open(encoding="utf-8")):
        m = re.search(r"\{.*\}", t.get("raw") or "", re.S)
        try:
            raw = json.loads(m.group()).get("required_skills") if m else None
        except json.JSONDecodeError:
            raw = None
        j = jobs.get(t["job_id"])
        if j and raw:
            skills = [s for s in normalize_skills([str(x).strip(" .;:-") for x in raw if str(x).strip()])[:12]
                      if len(s) <= 60 and grounded(s, j["job_text"])]
            if len(skills) >= 3:
                j["skills"] = skills
    jobs = {k: v for k, v in jobs.items() if v.get("skills")}
    conn = get_db_connection()
    with conn.cursor() as cur:
        cur.execute("SELECT job_id, experience, description, company FROM job_postings WHERE job_id = ANY(%s);", (list(jobs),))
        for jid, exp, desc, comp in cur.fetchall():
            jobs[str(jid)].update(experience=exp, description=desc, company=comp)
    conn.close()
    return [j for j in jobs.values() if j.get("description")]


def load_cvs() -> list:
    out = []
    for d in map(json.loads, (SFT / "cv_parse_train.jsonl").open(encoding="utf-8")):
        prof = json.loads(d["messages"][-1]["content"])
        m = re.search(r"<cv_data>\n(.*)\n</cv_data>", d["messages"][1]["content"], re.S)
        out.append({"profile": prof, "text": m.group(1) if m else ""})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-explain-cv", type=int, default=420, help="số CV cho nhiệm vụ explain (3 cặp/CV)")
    ap.add_argument("--n-career-cv", type=int, default=650)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    jobs, cvs = load_jobs(), load_cvs()
    print(f"{len(jobs)} job có nhãn thầy + mô tả; {len(cvs)} CV", flush=True)
    m = SkillMatcher()
    jv = m.encode([f"{j['title']}. {', '.join(j['skills'])}" for j in jobs])
    rng.shuffle(cvs)
    pick = cvs[:max(a.n_explain_cv, a.n_career_cv)]
    cvv = m.encode([f"{c['profile']['title']}. {', '.join(c['profile']['skills'])}" for c in pick])
    sims = cvv @ jv.T
    out, vocab = [], set()
    for j in jobs:
        vocab.update(j["skills"])
    for c in pick:
        vocab.update(c["profile"]["skills"])

    # Nhúng MỘT lần mọi cụm (kỹ năng job + cụm hồ sơ CV) rồi dùng lại cho mọi cặp — gọi explain_job từng cặp tự
    # nhúng lại ~25 cụm/lần trên CPU (~2 giờ cho 650 CV).
    phrases = list(dict.fromkeys([s for j in jobs for s in normalize_skills(j["skills"])] +
                                 [p for c in pick for p in cv_phrases(c["profile"])]))
    print(f"Nhúng {len(phrases)} cụm...", flush=True)
    emb = dict(zip(phrases, m.encode(phrases)))

    def explain_one(cv, job):
        r = explain_job(job, cv["profile"], cv["text"], m, job_skills=job["skills"], emb=emb)
        return r, explain_facts(cv["profile"], job, r["match_evidence"], r["missing_skills"])

    for ci, c in enumerate(pick):
        order = np.argsort(-sims[ci])
        if ci < a.n_explain_cv:
            chosen = [int(order[0]), int(order[1]), rng.randrange(len(jobs))]
            for k, ji in enumerate(chosen):
                _, f = explain_one(c, jobs[ji])
                out.append({"task": "explain", "id": f"e{ci}-{k}", "kind": "near" if k < 2 else "random",
                            "prompt": render_explain(f), "facts": f})
        if ci < a.n_career_cv:
            top = [jobs[int(i)] for i in order[:5]]
            report = [{"name": j["title"], "missing_skills": explain_one(c, j)[0]["missing_skills"]} for j in top]
            cur = current_level(c["profile"].get("years_experience"), [])
            nxt = next_level(cur)
            seen = {_base_title(j["title"]) for j in top}
            paths = []
            for i in order[5:]:
                j = jobs[int(i)]
                b = _base_title(j["title"])
                if j.get("experience") == nxt and b not in seen:
                    seen.add(b)
                    r, _ = explain_one(c, j)
                    paths.append({"title": j["title"], "matched_skills": r["matched_skills"], "missing_skills": r["missing_skills"]})
                if len(paths) == 3:
                    break
            advice = {"skill_gaps": skill_gaps(report, m), "current_level": cur, "next_level": nxt, "paths": paths}
            f = career_facts(c["profile"], advice, [{"title": j["title"]} for j in top])
            out.append({"task": "career", "id": f"c{ci}", "prompt": render_career(f), "facts": f})
        if (ci + 1) % 50 == 0:
            print(f"  {ci + 1}/{len(pick)} CV", flush=True)
    rng.shuffle(out)
    with (SFT / "hr_tasks.jsonl").open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (SFT / "hr_vocab.json").write_text(json.dumps(sorted(vocab), ensure_ascii=False), encoding="utf-8")
    n = {t: sum(r["task"] == t for r in out) for t in ("explain", "career")}
    print(f"Đã ghi {len(out)} mẫu {n} -> {SFT / 'hr_tasks.jsonl'}; từ vựng kỹ năng {len(vocab)} mục")


if __name__ == "__main__":
    main()
