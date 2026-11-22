"""
eval_core_llm.py
-----------------
So LLM lõi (model gốc qwen2.5:3b vs cv2job-core = QLoRA 4 nhiệm vụ) trên CHÍNH code agent chạy thật, bộ cặp ngoài
dữ liệu train: 24 CV thật (Resume.csv, 1/ngành) x top-5 job của eval CV -> Job (fixture của eval_explain.py).

Mỗi model, mỗi cặp (CV, job):
  1. trích kỹ năng job (explain.extract_job_skills, không cache) -> so khớp với CV (SkillMatcher)
       grounded   : tỉ lệ kỹ năng trích được có từ nội dung xuất hiện trong JD (đo bịa)
       contradict : kỹ năng "thiếu" thật ra có trong CV (eval_explain.score)
  2. giải thích (hr_reasoning.generate "explain") trên dữ kiện của bước 1
Mỗi CV: tư vấn nghề (hr_reasoning.generate "career") từ skill_gaps của top-5 + cấp hiện tại / tiếp theo.
  (Không gồm "vị trí cấp tiếp theo" vì cần Postgres -> tư vấn ở đây chỉ dựa trên kỹ năng nên học.)
Chỉ số giải thích / tư vấn: llm_ok = qua bộ kiểm của agent (đúng JSON, tiếng Việt, không quá dài, không nhắc kỹ năng
ngoài dữ kiện) -> không phải rơi về câu mẫu; lý do hỏng; số từ; thời gian.
Khoảng tin cậy 95%: bootstrap theo CV.

CHẠY (từ src/, cần Ollama):  python -m agent.Eval.eval_core_llm [--models qwen2.5:3b cv2job-core] [--limit 5]
ĐẦU RA: src/agent/Eval/results/core_llm/{rows_<model>.jsonl, core_llm.md, core_llm.json}
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent import hr_reasoning as hr
from agent.career import current_level, next_level, skill_gaps
from agent.Eval.eval_explain import load_pairs, score
from agent.explain import SkillMatcher, explain_job

OUT = Path(__file__).resolve().parent / "results" / "core_llm"


def run_model(model: str, pairs: List[Dict], matcher: SkillMatcher, out: Path) -> List[Dict]:
    done = {(r["cv_id"], r.get("job_id")) for r in map(json.loads, out.open(encoding="utf-8"))} if out.exists() else set()
    with out.open("a", encoding="utf-8") as f:
        for p in pairs:
            cv, text, cid = p["cv"]["parsed"], p["cv"]["text"], p["cv"]["cv_id"]
            if (cid, None) in done:  # CV đã chạy đủ (tư vấn ghi sau cùng)
                continue
            report, results = [], []
            for job in p["jobs"]:
                t0 = time.perf_counter()
                res = explain_job(job, cv, text, matcher, model=model, use_cache=False)
                results.append((job, res, time.perf_counter() - t0))
                report.append({"missing_skills": res["missing_skills"], "title": job.get("title")})
            # như web/runs._extra_vocab: kỹ năng CV + kỹ năng mọi job của lượt -> bắt nhắc kỹ năng của job khác
            extra = list(cv.get("skills") or []) + [s for _, r, _ in results for s in r["job_skills"]]
            for job, res, t_skill in results:
                if (cid, job["job_id"]) in done:
                    continue
                facts = hr.explain_facts(cv, job, res["match_evidence"], res["missing_skills"])
                ex = hr.generate("explain", facts, extra, model=model)
                row = {"cv_id": cid, "job_id": job["job_id"], "task": "explain", "skill_s": round(t_skill, 2),
                       **score(res, job, cv, text, matcher), "job_skills": res["job_skills"],
                       "missing_skills": res["missing_skills"],
                       "ok": ex["source"] == "llm", "note": ex["note"], "text": ex["text"],
                       "words": len(ex["text"].split()), "gen_s": ex["seconds"]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            if (cid, None) not in done:
                level = current_level(cv.get("years_experience"), report, cv.get("title"))
                advice = {"skill_gaps": skill_gaps(report, matcher), "current_level": level,
                          "next_level": next_level(level), "paths": []}
                ca = hr.generate("career", hr.career_facts(cv, advice, p["jobs"]), extra, model=model)
                f.write(json.dumps({"cv_id": cid, "job_id": None, "task": "career", "ok": ca["source"] == "llm",
                                    "current_level": level, "next_level": advice["next_level"],
                                    "note": ca["note"], "text": ca["text"], "words": len(ca["text"].split()),
                                    "gen_s": ca["seconds"]}, ensure_ascii=False) + "\n")
                f.flush()
            print(f"  [{model}] CV {cid} xong", flush=True)
    return list(map(json.loads, out.open(encoding="utf-8")))


def ci(rows: List[Dict], fn, n_boot: int = 2000, seed: int = 0):
    """Giá trị + khoảng tin cậy 95% bootstrap theo CV; fn(rows) -> số."""
    by = {}
    for r in rows:
        by.setdefault(r["cv_id"], []).append(r)
    ids, rng = list(by), np.random.default_rng(seed)
    boots = [fn([r for i in rng.choice(len(ids), len(ids)) for r in by[ids[i]]]) for _ in range(n_boot)]
    return round(fn(rows), 3), round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)


def summarize(rows: List[Dict]) -> Dict:
    ex = [r for r in rows if r["task"] == "explain"]
    ca = [r for r in rows if r["task"] == "career"]
    mean = lambda key: (lambda rs: float(np.mean([r[key] for r in rs])) if rs else float("nan"))  # noqa: E731
    return {
        "n_pairs": len(ex), "n_cv": len(ca),
        "job_skills_per_job": ci(ex, mean("n_job_skills")),
        "grounded": ci(ex, lambda rs: sum(r["grounded"] for r in rs) / max(1, sum(r["n_job_skills"] for r in rs))),
        "contradict": ci(ex, lambda rs: sum(r["contradict"] for r in rs) / max(1, sum(r["n_missing"] for r in rs))),
        "skill_s": ci(ex, mean("skill_s")),
        "explain_llm_ok": ci(ex, mean("ok")), "explain_words": ci([r for r in ex if r["ok"]], mean("words")),
        "explain_s": ci(ex, mean("gen_s")),
        "career_llm_ok": ci(ca, mean("ok")), "career_words": ci([r for r in ca if r["ok"]], mean("words")),
        "career_s": ci(ca, mean("gen_s")),
        "explain_fail": dict(Counter(r["note"].split(":")[0] for r in ex if not r["ok"])),
        "career_fail": dict(Counter(r["note"].split(":")[0] for r in ca if not r["ok"])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2.5:3b", "cv2job-core"])
    ap.add_argument("--limit", type=int, default=None, help="số CV")
    ap.add_argument("--tag", default="", help="hậu tố file rows (vd _v2) để giữ bộ cũ")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs()[:a.limit]
    matcher = SkillMatcher()
    res = {}
    for m in a.models:
        rows = run_model(m, pairs, matcher, OUT / f"rows_{m.replace(':', '_')}{a.tag}.jsonl")
        keep = {p["cv"]["cv_id"] for p in pairs}
        res[m] = summarize([r for r in rows if r["cv_id"] in keep])
    (OUT / f"core_llm{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    from eval_tracking import log_eval

    log_eval("eval_core_llm", res, vars(a), [OUT / f"core_llm{a.tag}.json"])
    keys = [k for k in next(iter(res.values())) if isinstance(next(iter(res.values()))[k], tuple)]
    lines = ["# LLM lõi: model gốc vs fine-tune 4 nhiệm vụ (code agent thật, cặp ngoài dữ liệu train)", "",
             f"{res[a.models[0]]['n_cv']} CV x top-5 job = {res[a.models[0]]['n_pairs']} cặp. Giá trị [KTC 95% bootstrap theo CV].", "",
             "| Chỉ số | " + " | ".join(a.models) + " |", "|---|" + "---|" * len(a.models)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(f"{v[0]} [{v[1]}; {v[2]}]" for v in (res[m][k] for m in a.models)) + " |")
    for k in ("explain_fail", "career_fail"):
        lines.append(f"| {k} | " + " | ".join(json.dumps(res[m][k], ensure_ascii=False) for m in a.models) + " |")
    (OUT / f"core_llm{a.tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
