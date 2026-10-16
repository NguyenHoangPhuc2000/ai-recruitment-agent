"""
eval_fit_agreement.py
----------------------
Độ đồng thuận giữa người gán NHÃN FIT CV -> Job (Task 2 mục 1.2, inter-annotator agreement).

--make : lấy ~100 cặp (CV, job) phân tầng theo nhãn 0/1/2 từ mọi fit_labels*.csv (seed cố định), xuất trang gán nhãn
         MÙ (không hiện nhãn cũ, thứ tự xáo trộn) cho người gán thứ 2. Danh sách cặp (không có nhãn) -> sample.json.
--score: đọc CSV người thứ 2 xuất từ trang, so với nhãn hiện có trên đúng các cặp trong sample.json:
         tỉ lệ trùng, Cohen's κ (không trọng số), κ trọng số bậc hai (thang thứ bậc 0/1/2), κ nhị phân (≥ 1),
         CI 95% bootstrap theo cặp, ma trận nhầm lẫn 3x3.

CHẠY (từ src/; --make cần Postgres để lấy văn bản job):
  python -m agent.Eval.eval_fit_agreement --make
  python -m agent.Eval.eval_fit_agreement --score path/to/rater2.csv --rater "tên hoặc model"
ĐẦU RA: labeling_cv2job/agreement/{sample.json, labeling_supplement.html, agreement.md, agreement.json}
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np

from agent.Eval.eval_ablation import load_labels
from agent.Eval.tune_cv2job_weights import LAB, _HERE, read_labels, write_supplement

OUT = LAB / "agreement"


def kappa(a: List[int], b: List[int], k: int = 3, weights: str = "none") -> float:
    """Cohen's κ cho nhãn 0..k-1; weights "quadratic" = κ trọng số bậc hai."""
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    i, j = np.indices((k, k))
    W = ((i - j) ** 2 / (k - 1) ** 2) if weights == "quadratic" else (i != j).astype(float)
    E = np.outer(O.sum(1), O.sum(0)) / max(1, O.sum())
    return float(1 - (W * O).sum() / max(1e-9, (W * E).sum()))


def make(n: int, seed: int) -> None:
    from db import get_db_connection

    labels = load_labels()
    rng = random.Random(seed)
    by = {g: sorted(p for p, v in labels.items() if v == g) for g in (0, 1, 2)}
    pairs = [p for g, ps in by.items() for p in rng.sample(ps, min(len(ps), round(n / 3)))]
    rng.shuffle(pairs)
    ids = sorted({j for _, j in pairs})
    cols = "job_id, title, company, experience, description"
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:  # job đã gộp trùng vẫn còn trong job_postings_dup
            cur.execute(f"SELECT {cols} FROM job_postings WHERE job_id = ANY(%s) "
                        f"UNION ALL SELECT {cols} FROM job_postings_dup WHERE job_id = ANY(%s);", (ids, ids))
            jobs = {str(r[0]): dict(zip(cols.split(", "), r)) for r in cur.fetchall()}
    finally:
        conn.close()
    missing = [j for j in ids if j not in jobs]
    if missing:
        raise SystemExit(f"Không tìm thấy {len(missing)} job trong DB: {missing[:5]}")
    cvs = {c["cv_id"]: c for c in map(json.loads, (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8"))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample.json").write_text(json.dumps({"seed": seed, "pairs": pairs}, indent=1), encoding="utf-8")
    runs = [{"cv_id": c, "jobs": [{**jobs[j], "job_id": j}]} for c, j in pairs]
    write_supplement(runs, {}, cvs, 1, OUT, seed)  # labels rỗng -> mọi cặp đều hiện, không lộ nhãn cũ
    print(f"{len(pairs)} cặp ({', '.join(f'nhãn {g}: {sum(labels[p] == g for p in pairs)}' for g in (0, 1, 2))}) "
          f"-> {OUT / 'labeling_supplement.html'}")


def score(path: Path, n_boot: int, seed: int, rater: str) -> None:
    labels = load_labels()
    pairs = [tuple(p) for p in json.loads((OUT / "sample.json").read_text(encoding="utf-8"))["pairs"]]
    second = read_labels(path)
    common = [p for p in pairs if p in second]
    if not common:
        raise SystemExit("CSV không có cặp nào trong sample.json")
    a = np.array([labels[p] for p in common])
    b = np.array([second[p] for p in common])

    def stats(ix) -> Dict[str, float]:
        x, y = a[ix], b[ix]
        return {"exact": float(np.mean(x == y)), "kappa": kappa(x, y), "kappa_quadratic": kappa(x, y, weights="quadratic"),
                "kappa_binary": kappa((x >= 1).astype(int), (y >= 1).astype(int), k=2)}

    full = stats(np.arange(len(a)))
    rng = np.random.RandomState(seed)
    boots = [stats(rng.randint(0, len(a), len(a))) for _ in range(n_boot)]
    ci = {k: [round(float(np.percentile([s[k] for s in boots], q)), 3) for q in (2.5, 97.5)] for k in full}
    conf = np.zeros((3, 3), dtype=int)
    for x, y in zip(a, b):
        conf[x, y] += 1
    res = {"n_sample": len(pairs), "n_rated": len(common), "rater2": rater, "rater2_file": path.name,
           **{k: round(v, 3) for k, v in full.items()}, "ci95": ci, "confusion": conf.tolist()}
    (OUT / "agreement.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    band = lambda k: ("kém" if k < 0.2 else "khá thấp" if k < 0.4 else "trung bình" if k < 0.6  # noqa: E731
                      else "khá cao" if k < 0.8 else "rất cao")
    md = [f"# Độ đồng thuận nhãn fit CV -> Job ({len(common)}/{len(pairs)} cặp, phân tầng theo nhãn)\n",
          f"Nhãn gốc vs **{rater}**. Người gán thứ 2 là LLM thì đây là độ khớp người–LLM, không phải κ giữa người.\n",
          "| chỉ số | giá trị | CI 95% | mức (Landis & Koch) |", "|---|---|---|---|"]
    for k, name in (("exact", "tỉ lệ trùng"), ("kappa", "Cohen's κ"), ("kappa_quadratic", "κ trọng số bậc hai"),
                    ("kappa_binary", "κ nhị phân (≥ 1)")):
        md.append(f"| {name} | {full[k]:.3f} | [{ci[k][0]:.3f}; {ci[k][1]:.3f}] | {band(full[k]) if k != 'exact' else ''} |")
    md += [f"\n## Ma trận nhầm lẫn (hàng: nhãn gốc, cột: {rater})\n", "| | 0 | 1 | 2 |", "|---|---|---|---|"]
    md += [f"| **{i}** | " + " | ".join(str(v) for v in conf[i]) + " |" for i in range(3)]
    (OUT / "agreement.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description="Inter-annotator agreement cho nhãn fit CV -> Job")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--make", action="store_true")
    g.add_argument("--score", type=Path)
    ap.add_argument("--rater", default="người gán thứ 2", help="tên / model người gán thứ 2 (ghi vào báo cáo)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    if a.make:
        make(a.n, a.seed)
    else:
        score(a.score, a.bootstrap, a.seed, a.rater)


if __name__ == "__main__":
    # tự kiểm: κ = 1 khi trùng hết, κ trọng số phạt lệch 0↔2 nặng hơn 0↔1
    assert kappa([0, 1, 2, 1], [0, 1, 2, 1]) == 1.0
    assert kappa([0, 1, 2, 2], [1, 1, 2, 2], weights="quadratic") > kappa([0, 1, 2, 2], [2, 1, 2, 2], weights="quadratic")
    main()
