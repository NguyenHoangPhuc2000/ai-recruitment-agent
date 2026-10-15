"""
eval_job_metadata.py
---------------------
Đo độ đúng metadata job (job_sections.extract_metadata / parse_salary_column) — đúng payload qdrant_jobs.job_points
nạp vào Qdrant — trên ~100 JD gán tay: employment_type, work_mode, years_required, education, salary.

Mẫu: 60 LinkedIn + 20 itviec + 20 vietnamworks (seed cố định). Nhãn = điều JD THẬT SỰ ghi (không suy đoán): không
ghi -> để trống. years = số năm tối thiểu; education = bằng tối thiểu được yêu cầu (preferred không tính);
salary = khoảng lương ghi trong tin (VN: cột lương của trang + mô tả).

  precision = đúng / số job hệ thống trả giá trị;  recall = đúng / số job có nhãn.
  salary đúng khi cùng currency + period và min/max lệch <= 1% (thiếu một đầu thì đầu đó phải cùng thiếu).

CHẠY (từ src/):
  python -m embeddings.Eval.eval_job_metadata --sample   # chọn mẫu -> jds.jsonl + labels.csv trống
  python -m embeddings.Eval.eval_job_metadata            # chấm labels.csv -> metadata_accuracy.md / .json
  --holdout: 30 JD MỚI (15 LinkedIn + 8 itviec + 7 vietnamworks, không trùng 100 JD trên) gán nhãn TRƯỚC khi sửa luật
  theo lỗi đo trên 100 JD -> số sau sửa trên holdout không lạc quan. File *_holdout.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "job_metadata"
FIELDS = ("employment_type", "work_mode", "years_required", "education", "salary")
LABEL_COLS = ["job_id", "source", "employment_type", "work_mode", "years_required", "education",
              "salary_min", "salary_max", "salary_currency", "salary_period", "note"]
QUOTA = {"linkedin": 60, "itviec": 20, "vietnamworks": 20}
SEED = 20261014
HOLDOUT_QUOTA = {"linkedin": 15, "itviec": 8, "vietnamworks": 7}
TAG = ""  # "_holdout" khi --holdout


def _db():
    import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
    from db import get_db_connection

    return get_db_connection()


def sample() -> None:
    holdout = TAG == "_holdout"
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("SELECT job_id, coalesce(source, 'linkedin') FROM job_postings ORDER BY id;")
        by = {}
        for jid, src in cur.fetchall():
            by.setdefault(src, []).append(jid)
    conn.close()
    rng = random.Random(SEED)
    ids = [j for src, n in QUOTA.items() for j in rng.sample(by[src], n)]
    if holdout:  # cùng cách lấy mẫu, seed khác, bỏ 100 JD đã dùng để sửa luật
        used, rng = set(ids), random.Random(SEED + 1)
        ids = [j for src, n in HOLDOUT_QUOTA.items() for j in rng.sample([x for x in by[src] if x not in used], n)]
    from qdrant_jobs import _jobs_from_db

    jobs = {j["job_id"]: j for j in _jobs_from_db(ids)}
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"jds{TAG}.jsonl").open("w", encoding="utf-8") as f:
        for i in ids:
            j = jobs[i]
            f.write(json.dumps({k: j[k] for k in ("job_id", "source", "title", "company", "salary", "description")},
                               ensure_ascii=False, default=str) + "\n")
    if not (OUT / f"labels{TAG}.csv").exists():  # không ghi đè nhãn đã gán
        with (OUT / f"labels{TAG}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(LABEL_COLS)
            for i in ids:
                w.writerow([i, jobs[i]["source"] or "linkedin"] + [""] * (len(LABEL_COLS) - 2))
    print(f"{len(ids)} JD -> {OUT}")


def _f(x):
    return float(x) if x not in ("", None) else None


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 0.01 * max(abs(a), abs(b), 1)


def predict(job: dict) -> dict:
    from qdrant_jobs import job_points

    p = job_points(job, "whole")[1][0]
    sal = ({"min": p.get("salary_min"), "max": p.get("salary_max"), "currency": p.get("salary_currency"),
            "period": p.get("salary_period")} if "salary_currency" in p else None)
    return {"employment_type": p.get("employment_type"), "work_mode": p.get("work_mode"),
            "years_required": p.get("years_required"), "education": p.get("education"), "salary": sal}


def gold(r: dict) -> dict:
    sal = None
    if r["salary_currency"]:
        sal = {"min": _f(r["salary_min"]), "max": _f(r["salary_max"]), "currency": r["salary_currency"],
               "period": r["salary_period"] or "month"}
    return {"employment_type": r["employment_type"] or None, "work_mode": r["work_mode"] or None,
            "years_required": float(r["years_required"]) if r["years_required"] else None,
            "education": r["education"] or None, "salary": sal}


def correct(field: str, p, g) -> bool:
    if p is None or g is None:
        return False
    if field == "salary":
        return (p["currency"] == g["currency"] and p["period"] == g["period"]
                and _close(_f(p["min"]), g["min"]) and _close(_f(p["max"]), g["max"]))
    return p == g


def score(rows) -> dict:
    """rows = [(market, pred, gold)] -> {field: {n_pred, n_gold, tp, precision, recall, f1}}."""
    out = {}
    for fld in FIELDS:
        n_pred = sum(p[fld] is not None for _, p, _ in rows)
        n_gold = sum(g[fld] is not None for _, _, g in rows)
        tp = sum(correct(fld, p[fld], g[fld]) for _, p, g in rows)
        pr = tp / n_pred if n_pred else None
        rc = tp / n_gold if n_gold else None
        f1 = 2 * pr * rc / (pr + rc) if pr and rc else None
        out[fld] = {"n_pred": n_pred, "n_gold": n_gold, "tp": tp, "precision": pr, "recall": rc, "f1": f1}
    return out


def run() -> None:
    jds = {j["job_id"]: j for j in map(json.loads, (OUT / f"jds{TAG}.jsonl").open(encoding="utf-8"))}
    labels = list(csv.DictReader((OUT / f"labels{TAG}.csv").open(encoding="utf-8")))
    rows, errors = [], []
    for r in labels:
        job = jds[r["job_id"]]
        p, g = predict(job), gold(r)
        mkt = "vn" if job["source"] in ("itviec", "vietnamworks") else "intl"
        rows.append((mkt, p, g))
        errors += [{"job_id": r["job_id"], "title": job["title"], "field": f, "pred": p[f], "gold": g[f]}
                   for f in FIELDS if (p[f] is not None or g[f] is not None) and not correct(f, p[f], g[f])]
    res = {"all": score(rows), **{m: score([x for x in rows if x[0] == m]) for m in ("intl", "vn")}}
    (OUT / f"metadata_accuracy{TAG}.json").write_text(json.dumps({"n": len(rows), "scores": res, "errors": errors},
                                                           ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pct = lambda x: "—" if x is None else f"{x:.2f}"  # noqa: E731
    md = [f"# Độ đúng metadata job ({len(rows)} JD gán tay: "
          f"{sum(m == 'intl' for m, _, _ in rows)} LinkedIn, {sum(m == 'vn' for m, _, _ in rows)} VN)", "",
          "precision = đúng / số job hệ thống trả giá trị; recall = đúng / số job JD có ghi. "
          f"Nhãn: embeddings/Eval/results/job_metadata/labels{TAG}.csv.", ""]
    for part, sc in res.items():
        md += [f"## {part}", "", "| trường | P | R | F1 | đúng | hệ thống trả | JD có ghi |", "|---|---|---|---|---|---|---|"]
        md += [f"| {f} | {pct(s['precision'])} | {pct(s['recall'])} | {pct(s['f1'])} | {s['tp']} | {s['n_pred']} | "
               f"{s['n_gold']} |" for f, s in sc.items()]
        md.append("")
    md += ["## Lỗi (pred ≠ gold)", "", "| job_id | title | trường | hệ thống | nhãn |", "|---|---|---|---|---|"]
    md += [f"| {e['job_id']} | {(e['title'] or '')[:50]} | {e['field']} | {e['pred']} | {e['gold']} |" for e in errors]
    (OUT / f"metadata_accuracy{TAG}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    from eval_tracking import log_eval

    log_eval(f"eval_job_metadata{TAG}", {"n": len(rows), "scores": res}, None,
             [OUT / f"metadata_accuracy{TAG}.md", OUT / f"metadata_accuracy{TAG}.json", OUT / f"labels{TAG}.csv"])
    print("\n".join(md[:30]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # embeddings/ (job_sections, qdrant_jobs)
    a = ap.parse_args()
    TAG = "_holdout" if a.holdout else ""
    sample() if a.sample else run()
