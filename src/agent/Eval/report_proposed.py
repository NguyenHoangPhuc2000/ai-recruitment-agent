"""
report_proposed.py
-------------------
Hình + bảng cho báo cáo Task 2 chương III (Proposed method), từ kết quả eval_ablation (không chạy lại search / LLM):
  5_ablation_progress.png   P@5 và nDCG@5 qua B1 -> B2 -> V1 -> V2 -> V3 -> V-final (đọc ablation/ablation.json)
  6_confusion_v1_v3.png     "confusion matrix" top-5 trên pool đã nhãn của mỗi CV: dự đoán phù hợp = nằm trong top-5,
                            thật = nhãn >= 1; V1 hybrid vs V3 đa yếu tố
  failure_cases.md          job nhãn 0 lọt top-5 của V1 (kèm cấp độ, số năm CV) + P@5 từng CV V1 -> V3

CHẠY (từ src/, sau eval_ablation --stage eval): python -m agent.Eval.report_proposed
ĐẦU RA: agent/Eval/results/data_stats/
"""

from __future__ import annotations

import json
import re
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import agent.Eval.eval_rerank as R  # noqa: E402
from agent.Eval.eval_ablation import OUT as ABL, load_labels  # noqa: E402
from agent.Eval.report_data_stats import BLUE, INK, MUTED, OUT, ORANGE, SURFACE, save, style  # noqa: E402
from agent.Eval.tune_cv2job_weights import _HERE  # noqa: E402

LABELS = {"B1_bm25": "B1\nBM25", "B2_bge-m3": "B2\nbge-m3", "V1_hybrid": "V1\nhybrid", "V2_ce": "V2\n+CE",
          "V3_multi": "V3\nđa yếu tố", "Vfinal_agent": "V-final\nagent"}


def v1_v3(labels) -> tuple:
    """(cands, top5 V1, top5 V3) — V3 chọn trọng số leave-one-CV-out như eval_ablation."""
    from agent.explain import DEFAULT_MODEL

    R.SKILL_MODEL = DEFAULT_MODEL
    cvs = {c["cv_id"]: c for c in map(json.loads, (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8"))}
    cands = {}
    for r in map(json.loads, (ABL / "runs.jsonl").open(encoding="utf-8")):
        if r["query"] == "rawtext" and r["sw"] == 0.9:
            cands[r["cv_id"]] = {"cv": cvs[r["cv_id"]], "jobs": r["jobs"][:R.TOP_N]}
    cids = sorted(cands)
    feats = R.load_features()
    mats = {c: R.cv_matrix(c, cands[c], feats) for c in cids}
    v3 = {}
    for held in cids:
        best = max(R.GRIDS["R2_multifactor"], key=lambda w: np.mean(
            [R.metrics(R.rank_ids(cands[c], mats[c], w), c, labels, 1)["ndcg@5"] for c in cids if c != held]))
        v3[held] = R.rank_ids(cands[held], mats[held], best)
    v1 = {c: [j["job_id"] for j in cands[c]["jobs"][:R.K]] for c in cids}
    return cands, v1, v3


def confusion(top5: Dict[str, List[str]], labels) -> np.ndarray:
    m = np.zeros((2, 2), dtype=int)  # hàng: thật (phù hợp, không), cột: dự đoán (top-5, ngoài)
    for c, top in top5.items():
        for (cc, j), g in labels.items():
            if cc == c:
                m[0 if g >= 1 else 1, 0 if j in top else 1] += 1
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    table = pd.read_json(ABL / "ablation.json")
    t1 = table[table.thr == 1].set_index("method").loc[list(LABELS)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for ax, k in zip(axes, ("p@5", "ndcg@5")):
        vals = t1[k].to_numpy()
        colors = [MUTED if m.startswith("B") else BLUE for m in t1.index]
        best = int(np.argmax(vals))
        colors[best] = ORANGE
        ax.bar(range(len(vals)), vals, color=colors, width=0.6, edgecolor=SURFACE, linewidth=2)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.3f}" if k == "ndcg@5" else f"{v:.2f}", ha="center", color=INK, fontsize=9)
        ax.set_xticks(range(len(vals)), [LABELS[m] for m in t1.index], fontsize=8.5)
        ax.set_ylim(0, max(vals) * 1.15)
        ax.set_ylabel(k)
        style(ax, f"{k.upper()} (nhãn ≥ 1)")
    fig.suptitle(f"Ablation CV → Job: baseline (xám) → phiên bản đề xuất (xanh), tốt nhất (cam) — 20 CV, {len(labels):,} nhãn",
                 x=0.01, ha="left", fontsize=11, color=INK)
    figs = [save(fig, "5_ablation_progress.png")]

    cands, v1, v3 = v1_v3(labels)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, (name, top) in zip(axes, (("V1 hybrid", v1), ("V3 đa yếu tố", v3))):
        m = confusion(top, labels)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=m.max() * 1.6)
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f"{v}\n({v / m.sum():.0%})", ha="center", va="center", color=INK, fontsize=10)
        ax.set_xticks([0, 1], ["trong top-5", "ngoài top-5"])
        ax.set_yticks([0, 1], ["nhãn ≥ 1", "nhãn 0"])
        prec = m[0, 0] / m[:, 0].sum()
        ax.set_title(f"{name}\nprecision top-5 = {prec:.2f}, job nhãn 0 lọt top-5 = {m[1, 0]}", fontsize=10, color=INK, loc="left")
        ax.tick_params(colors=MUTED, labelsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Confusion matrix top-5 trên pool đã nhãn (thật × dự đoán)", x=0.01, ha="left", fontsize=11, color=INK)
    figs.append(save(fig, "6_confusion_v1_v3.png"))

    # ---------- ca lỗi ----------
    rows, per_cv = [], []
    for c in sorted(cands):
        cv = cands[c]["cv"]
        title = cv["parsed"].get("title") or ""
        bad_title = (not title) or bool(re.search(r"not provided|n/a", title, re.I)) or len(title) > 80
        byid = {j["job_id"]: j for j in cands[c]["jobs"]}
        for j in v1[c]:
            if labels.get((c, j), 0) == 0:
                rows.append({"ngành CV": cv["category"], "chức danh CV (parse)": title[:60] + ("…" if len(title) > 60 else ""),
                             "năm KN": cv["parsed"].get("years_experience"), "job V1 đưa vào top-5": byid[j]["title"],
                             "cấp độ job": byid[j].get("experience"), "còn trong top-5 V3": "có" if j in v3[c] else "không"})
        p = lambda top: sum(labels.get((c, j), 0) >= 1 for j in top) / R.K  # noqa: E731
        per_cv.append({"ngành CV": cv["category"], "parse chức danh lỗi": "có" if bad_title else "",
                       "P@5 V1": p(v1[c]), "P@5 V3": p(v3[c]), "Δ": round(p(v3[c]) - p(v1[c]), 2)})
    fc, pc = pd.DataFrame(rows), pd.DataFrame(per_cv).sort_values("Δ")
    md = ["# Failure cases V1 (hybrid) — CV → Job\n",
          f"Job **nhãn 0** (không phù hợp) lọt top-5 của V1: **{len(fc)}** / {5 * len(cands)} vị trí; "
          f"V3 loại được {int((fc['còn trong top-5 V3'] == 'không').sum())}.\n",
          fc.to_markdown(index=False),
          "\n## P@5 từng CV: V1 → V3\n", pc.to_markdown(index=False),
          f"\n![tiến triển]({figs[0]})\n", f"![confusion]({figs[1]})\n"]
    (OUT / "failure_cases.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
