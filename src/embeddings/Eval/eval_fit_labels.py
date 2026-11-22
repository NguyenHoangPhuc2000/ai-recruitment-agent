"""
eval_fit_labels.py
-------------------
Đọc nhãn "fit" 0/1/2 (xuất từ labeling.html) + label_pool.json (từ make_label_sheet.py) và tính
MRR, Precision@K, Recall@K, nDCG@K, Hit@K cho từng cấu hình (dense, hybrid_new, hybrid_old, bm25, rerank),
kèm khoảng tin cậy bootstrap theo JD và so sánh cặp (paired bootstrap) với cấu hình cơ sở.

Quy ước (pooling chuẩn):
  - CV không nằm trong pool hoặc chưa gán nhãn được coi là KHÔNG phù hợp (gain 0).
  - Recall@K = số CV phù hợp trong top-K / số CV phù hợp trong pool (recall theo pool, không phải theo toàn corpus).
  - nDCG dùng gain = 2^nhãn - 1; ideal lấy từ các nhãn trong pool.
  - JD không có CV nào đạt ngưỡng phù hợp bị loại khỏi MRR/Recall/nDCG (báo cáo số lượng).
  - K nên <= pool_k; với K lớn hơn pool_k các cấu hình bị chấm thiệt thòi vì CV ngoài pool chưa được gán nhãn.

CHẠY (từ src/embeddings/)
  python Eval/eval_fit_labels.py --labels Eval/results/labeling/fit_labels.csv
  python Eval/eval_fit_labels.py --labels a.csv b.csv --rel-threshold 2 --baseline dense

ĐẦU RA (Eval/results/labeling/): fit_eval.csv, fit_eval_per_jd.csv, fit_eval.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
DEFAULT_DIR = _HERE / "results" / "labeling"


def read_labels(paths: List[str]) -> Dict[Tuple[str, str], int]:
    labels: Dict[Tuple[str, str], int] = {}
    for p in paths:
        with open(p, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                v = (row.get("label") or "").strip()
                if v in ("0", "1", "2"):
                    labels[(str(row["jd_id"]), str(row["cv_id"]))] = int(v)  # file sau ghi đè file trước
    return labels


def per_jd_metrics(ranked: List[str], gains: Dict[str, int], thr: int, ks: List[int]) -> Dict[str, float]:
    rel = [gains.get(c, 0) >= thr for c in ranked]
    n_rel = sum(1 for g in gains.values() if g >= thr)
    out = {"mrr": next((1.0 / (i + 1) for i, r in enumerate(rel) if r), 0.0)}
    ideal_all = sorted((2 ** g - 1 for g in gains.values()), reverse=True)
    for k in ks:
        hits = sum(rel[:k])
        out[f"hit@{k}"] = float(hits > 0)
        out[f"p@{k}"] = hits / k
        out[f"recall@{k}"] = hits / n_rel
        dcg = sum((2 ** gains.get(c, 0) - 1) / np.log2(i + 2) for i, c in enumerate(ranked[:k]))
        idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal_all[:k]))
        out[f"ndcg@{k}"] = dcg / idcg if idcg > 0 else 0.0
    return out


def score_pool(jds: List[dict], systems: List[str], labels: Dict[Tuple[str, str], int], thr: int,
               ks: List[int], min_coverage: float):
    """Metric theo (JD, cấu hình) cho các JD đủ nhãn. Trả (df, skipped_cov, skipped_norel, weak_stats)."""
    rows, skipped_cov, skipped_norel = [], [], []
    weak_stats = {True: [], False: []}
    for j in jds:
        gains = {c: labels[(j["jd_id"], c)] for c in j["pool"] if (j["jd_id"], c) in labels}
        cov = len(gains) / len(j["pool"])
        if cov < min_coverage:
            skipped_cov.append((j["jd_id"], round(cov, 2)))
            continue
        for c, g in gains.items():
            weak_stats[bool(j["weak_relevant"].get(c, False))].append(g >= thr)
        if not any(g >= thr for g in gains.values()):
            skipped_norel.append(j["jd_id"])
            continue
        for s in systems:
            rows.append({"jd_id": j["jd_id"], "title": j["title"], "system": s,
                         **per_jd_metrics(j["rankings"][s], gains, thr, ks)})
    return pd.DataFrame(rows), skipped_cov, skipped_norel, weak_stats


def _boot_means(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return x[idx].mean(axis=1)


def summarize(wide: Dict[str, pd.DataFrame], systems: List[str], metric_cols: List[str],
              main_metrics: List[str], idx: np.ndarray) -> pd.DataFrame:
    """Trung bình mọi metric + CI 95% bootstrap cho các metric chính."""
    summary = []
    for s in systems:
        row = {"system": s, **{m: wide[m][s].mean() for m in metric_cols}}
        for m in main_metrics:
            lo, hi = np.percentile(_boot_means(wide[m][s].to_numpy(), idx), [2.5, 97.5])
            row[f"{m}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        summary.append(row)
    return pd.DataFrame(summary).sort_values("mrr", ascending=False)


def paired_compare(wide: Dict[str, pd.DataFrame], systems: List[str], baseline: str,
                   main_metrics: List[str], idx: np.ndarray) -> pd.DataFrame:
    """Paired bootstrap: chênh lệch từng cấu hình so với baseline, CI 95% và p hai phía."""
    comp = []
    for s in systems:
        if s == baseline:
            continue
        for m in main_metrics:
            d = (wide[m][s] - wide[m][baseline]).to_numpy()
            bm = _boot_means(d, idx)
            lo, hi = np.percentile(bm, [2.5, 97.5])
            p = 2 * min((bm <= 0).mean(), (bm >= 0).mean())
            comp.append({"system": s, "metric": m, "diff_vs_" + baseline: round(float(d.mean()), 4),
                         "ci95": f"[{lo:.3f}, {hi:.3f}]", "p_boot": round(float(min(1.0, p)), 4),
                         "ci_excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(comp)


def main():
    ap = argparse.ArgumentParser(description="Đánh giá các cấu hình truy xuất bằng nhãn fit thật")
    ap.add_argument("--labels", nargs="+", required=True, help="CSV jd_id,cv_id,label (xuất từ labeling.html)")
    ap.add_argument("--pool", default=str(DEFAULT_DIR / "label_pool.json"))
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--rel-threshold", type=int, choices=[1, 2], default=1,
                    help="Nhãn >= ngưỡng này coi là phù hợp (1 = nới, 2 = chặt)")
    ap.add_argument("--baseline", default="hybrid_new", help="Cấu hình cơ sở cho so sánh cặp")
    ap.add_argument("--min-coverage", type=float, default=0.95,
                    help="JD có tỉ lệ cặp trong pool đã gán nhãn thấp hơn mức này sẽ bị bỏ qua")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(DEFAULT_DIR))
    args = ap.parse_args()

    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    meta, jds = pool["meta"], pool["jds"]
    systems = meta["systems"]
    if args.baseline not in systems:
        sys.exit(f"--baseline {args.baseline!r} không có trong {systems}")
    if max(args.ks) > meta["pool_k"]:
        print(f"CẢNH BÁO: K={max(args.ks)} > pool_k={meta['pool_k']}: CV ngoài pool chưa có nhãn bị tính là không phù hợp, "
              f"số liệu K lớn sẽ thấp giả tạo.")
    labels = read_labels(args.labels)

    df, skipped_cov, skipped_norel, weak_stats = score_pool(jds, systems, labels, args.rel_threshold,
                                                             args.ks, args.min_coverage)
    if df.empty:
        sys.exit("Không có JD nào đủ nhãn để đánh giá.")
    n_jd = df["jd_id"].nunique()
    metric_cols = [c for c in df.columns if c not in ("jd_id", "title", "system")]
    kmain = 10 if 10 in args.ks else max(args.ks)
    main_metrics = ["mrr", f"ndcg@{kmain}", f"p@{kmain}", f"recall@{kmain}"]

    # bootstrap theo JD: cùng bộ chỉ số mẫu cho mọi cấu hình -> so sánh cặp hợp lệ
    idx = np.random.RandomState(args.seed).randint(0, n_jd, size=(args.bootstrap, n_jd))
    wide = {m: df.pivot(index="jd_id", columns="system", values=m)[systems] for m in metric_cols}
    sdf = summarize(wide, systems, metric_cols, main_metrics, idx)
    cdf = paired_compare(wide, systems, args.baseline, main_metrics, idx)

    wr, wn = weak_stats[True], weak_stats[False]
    weak_txt = (f"Trong pool: CV đúng ngành (weak label) được chấm phù hợp {np.mean(wr):.1%} (n={len(wr)}); "
                f"CV khác ngành {np.mean(wn):.1%} (n={len(wn)}).") if wr and wn else ""

    # ---- xuất ---------------------------------------------------------------------------------
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sdf.to_csv(out / "fit_eval.csv", index=False)
    df.to_csv(out / "fit_eval_per_jd.csv", index=False)
    show = ["system"] + main_metrics + [f"{m}_ci" for m in main_metrics] + [f"hit@{kmain}"]
    allk = ["system", "mrr"] + [f"{m}@{k}" for m in ("p", "recall", "ndcg") for k in args.ks]
    lab_counts = pd.Series(list(labels.values())).value_counts().sort_index().to_dict()
    header = (f"# Đánh giá bằng nhãn fit thật\n\nJD dùng: {n_jd}/{len(jds)} | ngưỡng phù hợp: nhãn >= {args.rel_threshold} | "
              f"phân bố nhãn: {lab_counts} | baseline: {args.baseline}\n")
    if skipped_cov:
        header += f"\nBỏ qua (thiếu nhãn): {skipped_cov}\n"
    if skipped_norel:
        header += f"\nBỏ qua (không có CV phù hợp trong pool): {skipped_norel}\n"
    md = [header, "\n## Chỉ số chính (CI 95% bootstrap theo JD)\n\n" + sdf[show].round(4).to_markdown(index=False),
          "\n\n## Tất cả K\n\n" + sdf[allk].round(4).to_markdown(index=False),
          f"\n\n## So sánh cặp với {args.baseline}\n\n" + cdf.to_markdown(index=False)]
    if weak_txt:
        md.append("\n\n## Nhãn yếu theo ngành vs nhãn fit\n\n" + weak_txt)
    md.append("\n\n*Lưu ý: pooling theo các cấu hình đã liệt kê; cấu hình mới ngoài pool sẽ bị chấm thiệt thòi. "
              "Với ~30 JD, chênh lệch nhỏ (<0.03-0.05) thường nằm trong nhiễu — xem cột ci_excludes_0.*\n")
    (out / "fit_eval.md").write_text("\n".join(md), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(header)
    print(sdf[show].round(4).to_string(index=False))
    print(f"\nSo sánh cặp với {args.baseline}:")
    print(cdf.to_string(index=False))
    if weak_txt:
        print("\n" + weak_txt)
    print(f"\nĐã lưu vào {out}: fit_eval.csv, fit_eval_per_jd.csv, fit_eval.md")


if __name__ == "__main__":
    main()
