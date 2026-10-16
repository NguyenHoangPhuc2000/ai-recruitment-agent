"""
eval_explain_errors.py
-----------------------
Chỉ số TỰ ĐỘNG (không cần người / LLM chấm) cho 4 lỗi giám khảo LLM nêu ở giải thích + tư vấn nghề
(results/human_rating/ratings_llm_*.csv), đo trên file rows của eval_core_llm:

  false_missing   : tỉ lệ kỹ năng báo "còn thiếu" (hiển thị) mà toàn văn CV có — nguyên văn hoặc cùng từ gốc trong
                    khoảng 5 từ ("Lesson planning" ~ "planned lessons"), bằng cấp >= mức yêu cầu ("Bachelor" ~ "B.S.").
                    Cùng luật explain.text_evidence mà agent đã dùng để sửa -> "sau" thấp một phần do chính luật này;
                    contradict_cos (cosine bge-m3 >= 0,80 với cụm của CV, eval_explain.score) là phép đo độc lập.
  years_wrong     : tỉ lệ câu giải thích nêu "N năm" khác số năm tính bằng code (parsers/experience.py)
  score_leak      : tỉ lệ câu lộ điểm kỹ thuật (0,83 / 0.92)
  career_false_gap: tỉ lệ kỹ năng "nên học" (skill_gaps) mà CV đã có (cùng luật false_missing)
  career_overreach: tỉ lệ tư vấn nêu cấp Director / Executive / giám đốc khác cấp tiếp theo code tính

Row cũ (chưa lưu missing_skills) -> tính lại "còn thiếu" từ job_skills đã lưu; --old-matcher = so khớp như trước bản
sửa (không kiểm toàn văn CV) để có số "trước" cùng luật đo.

CHẠY (từ src/, không cần Ollama):  python -m agent.Eval.eval_explain_errors --rows <rows.jsonl> [--tag before]
ĐẦU RA: results/core_llm/explain_errors_<tag>.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.career import current_level, next_level, skill_gaps
from agent.Eval.eval_explain import load_pairs
import agent.explain as E
from agent.explain import SkillMatcher, explain_job, text_evidence

OUT = Path(__file__).resolve().parent / "results" / "core_llm"
YEARS_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*\+?\s*năm")
SCORE_RE = re.compile(r"(?<![\d.,])0[.,]\d{2}(?!\d)")
HIGH_LEVEL_RE = re.compile(r"\b(Director|Executive)\b|giám đốc", re.IGNORECASE)


def audit(rows, pairs, matcher=None, old_matcher=False):
    matcher = matcher or SkillMatcher()
    by_cv = {p["cv"]["cv_id"]: p for p in pairs}
    ex = {"n": 0, "n_missing": 0, "false_missing": 0, "items_false_missing": 0, "years_wrong": 0, "score_leak": 0}
    ca = {"n": 0, "n_gaps": 0, "false_gap": 0, "overreach": 0}
    reports = {}
    examples = []
    for r in rows:
        p = by_cv.get(r["cv_id"])
        if p is None:
            continue
        cv, text = p["cv"]["parsed"], p["cv"]["text"]
        years = cv.get("years_experience")  # load_pairs đã tính bằng parsers/experience.py
        if r["task"] == "explain":
            miss = r.get("missing_skills")
            if miss is None:
                job = next(j for j in p["jobs"] if j["job_id"] == r["job_id"])
                if old_matcher:  # so khớp như trước bản sửa: không kiểm toàn văn CV
                    E.text_evidence = lambda *_a, **_k: None
                try:
                    miss = explain_job(job, cv, text, matcher, job_skills=r["job_skills"])["missing_skills"]
                finally:
                    E.text_evidence = text_evidence
                r["missing_skills"] = miss
            reports.setdefault(r["cv_id"], []).append({"missing_skills": miss})
            bad = [s for s in miss if text_evidence(s, text)]
            examples += [(r["cv_id"], s, text_evidence(s, text)) for s in bad[:1]]
            nums = {float(n.replace(",", ".")) for n in YEARS_RE.findall(r["text"])}
            ex["n"] += 1
            ex["n_missing"] += len(miss)
            ex["false_missing"] += len(bad)
            ex["items_false_missing"] += bool(bad)
            ex["years_wrong"] += bool(nums and (years is None or nums != {float(years)}))
            ex["score_leak"] += bool(SCORE_RE.search(r["text"]))
        else:
            ca["n"] += 1
            nxt = r.get("next_level") or next_level(current_level(years, [], cv.get("title")))
            ca["overreach"] += any(m.group(0).lower() not in (nxt or "").lower()
                                   and not (m.group(0).lower() == "giám đốc" and nxt == "Director")
                                   for m in HIGH_LEVEL_RE.finditer(r["text"]))
    for cid, rep in reports.items():
        gaps = [g["skill"] for g in skill_gaps(rep, matcher)]
        ca["n_gaps"] += len(gaps)
        ca["false_gap"] += sum(bool(text_evidence(s, by_cv[cid]["cv"]["text"])) for s in gaps)
    rate = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    return {"explain": {**ex, "false_missing_rate": rate(ex["false_missing"], ex["n_missing"]),
                        "items_false_missing_rate": rate(ex["items_false_missing"], ex["n"]),
                        "years_wrong_rate": rate(ex["years_wrong"], ex["n"]),
                        "score_leak_rate": rate(ex["score_leak"], ex["n"])},
            "career": {**ca, "false_gap_rate": rate(ca["false_gap"], ca["n_gaps"]),
                       "overreach_rate": rate(ca["overreach"], ca["n"])},
            "examples": examples[:25]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=OUT / "rows_cv2job-core.jsonl")
    ap.add_argument("--tag", default="after")
    ap.add_argument("--old-matcher", action="store_true", help="row cũ: tính 'còn thiếu' như trước bản sửa")
    ap.add_argument("--cv-ids", type=Path, default=None, help="items.json: chỉ chấm các CV trong bộ chấm")
    a = ap.parse_args()
    rows = list(map(json.loads, a.rows.open(encoding="utf-8")))
    if a.cv_ids:
        keep = {g["cv_id"] for g in json.loads(a.cv_ids.read_text(encoding="utf-8"))}
        rows = [r for r in rows if r["cv_id"] in keep]
    res = audit(rows, load_pairs(), old_matcher=a.old_matcher)
    res["rows"] = str(a.rows.name)
    (OUT / f"explain_errors_{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("explain", "career")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
