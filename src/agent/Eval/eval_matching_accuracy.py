"""
eval_matching_accuracy.py
--------------------------
Metric đề bài "Semantic Matching Accuracy" cho CV -> Job, định nghĩa:

  Với mỗi cặp (CV, job) đã gán nhãn fit thật (0/1/2), hệ thống quyết định "phù hợp / không phù hợp";
  Semantic Matching Accuracy = tỉ lệ cặp mà quyết định đó trùng nhãn người (phù hợp = nhãn >= 1; bản strict: nhãn 2).

Khác P@K/MRR (đo xếp hạng trong top-K): đây là bài toán phân loại từng cặp, nên báo kèm balanced accuracy, F1 lớp
"phù hợp", ROC-AUC (không phụ thuộc ngưỡng) và mốc "đoán lớp đa số".
Ngưỡng / trọng số chọn LEAVE-ONE-CV-OUT (học trên 19 CV, chấm CV còn lại) -> số không lạc quan. CI 95% bootstrap theo CV.

Bộ phân loại:
  cos_bge-m3 / cos_qwen3-emb : cosine dense (CV thô 2000 ký tự vs "title. description") > ngưỡng   — mọi cặp có nhãn
  lr_agent                   : hồi quy logistic trên [cosine bge-m3, độ phủ kỹ năng, khớp cấp độ] — đúng các yếu tố
                               rank_jobs dùng (kỹ năng trích bằng cv2job-core)                 — 200 cặp top-10 agent
  lr_agent+ce                : như trên + điểm cross-encoder bge-reranker-v2-m3
  (dòng cos_* cũng chấm lại trên đúng 200 cặp đó để so cùng tập)

Không cần Postgres / GPU: dùng cache vector của eval_embedding_baseline (data/cache/emb_baseline/*_10000_7.npz) và
đặc trưng của eval_rerank (labeling_cv2job/rerank/features*.jsonl).

CHẠY (từ src/):  python -m agent.Eval.eval_matching_accuracy
ĐẦU RA: agent/Eval/results/labeling_cv2job/matching_accuracy/{matching_accuracy.md, .json}
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import numpy as np

from agent.Eval.eval_embedding_baseline import CACHE, LAB, load_labels

OUT = LAB / "matching_accuracy"
FEATS = LAB / "rerank"
SKILL_FEATS = FEATS / "features_cv2job-core_v2.jsonl"  # model trích kỹ năng hiện tại của agent (CV2JOB_LLM)
TAG = "10000_7"


def cosines(labels: Dict[tuple, int]) -> Dict[str, Dict[tuple, float]]:
    ids = [j["job_id"] for j in json.loads((CACHE / f"corpus_{TAG}.json").read_text(encoding="utf-8"))]
    pos = {j: i for i, j in enumerate(ids)}
    cv_ids = sorted({c for c, _ in labels})  # cùng thứ tự query như eval_embedding_baseline
    out = {}
    for m in ("bge-m3", "qwen3-emb-0.6b"):
        z = np.load(CACHE / f"{m}_{TAG}.npz")
        D, Q = z["docs"], z["queries"]
        assert len(Q) == len(cv_ids), f"cache {m}: {len(Q)} query != {len(cv_ids)} CV — chạy lại eval_embedding_baseline"
        out[m] = {(c, j): float(Q[cv_ids.index(c)] @ D[pos[j]]) for (c, j) in labels if j in pos}
    return out


def features() -> Dict[tuple, Dict]:
    f: Dict[tuple, Dict] = {}
    for p in (FEATS / "features.jsonl", SKILL_FEATS):  # ce từ features.jsonl; kỹ năng / cấp độ từ file cv2job-core
        for r in map(json.loads, p.open(encoding="utf-8")):
            keep = ("ce",) if p.name == "features.jsonl" else ("skill_cov", "exp_fit")
            f.setdefault((r["cv_id"], r["job_id"]), {}).update({k: r[k] for k in keep if k in r})
    return f


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC = P(điểm cặp phù hợp > điểm cặp không phù hợp), hoà tính 1/2."""
    p, n = s[y == 1], s[y == 0]
    if not len(p) or not len(n):
        return float("nan")
    return float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))


def _best_threshold(s: np.ndarray, y: np.ndarray) -> float:
    cands = np.unique(s)
    cuts = np.concatenate([[cands[0] - 1e-9], (cands[:-1] + cands[1:]) / 2, [cands[-1] + 1e-9]])
    acc = [((s > t) == y).mean() for t in cuts]
    return float(cuts[int(np.argmax(acc))])


def loco_predict(X: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str) -> tuple:
    """Dự đoán leave-one-CV-out. kind "thr": X 1 cột, ngưỡng tối ưu accuracy; "lr": logistic regression chuẩn hoá."""
    pred, score = np.zeros(len(y), dtype=int), np.zeros(len(y))
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if kind == "thr":
            t = _best_threshold(X[tr, 0], y[tr])
            pred[te], score[te] = X[te, 0] > t, X[te, 0]
        else:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
            pred[te], score[te] = clf.predict(X[te]), clf.predict_proba(X[te])[:, 1]
    return pred, score


def scores(y: np.ndarray, pred: np.ndarray, s: np.ndarray) -> Dict[str, float]:
    tp, fp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    rec1 = tp / max(1, (y == 1).sum())
    rec0 = int(((pred == 0) & (y == 0)).sum()) / max(1, (y == 0).sum())
    return {"acc": float((pred == y).mean()), "bal_acc": (rec1 + rec0) / 2,
            "f1": 2 * tp / max(1, 2 * tp + fp + fn), "auc": _auc(y, s)}


def boot_ci(y, pred, s, groups, n_boot: int, seed: int = 42) -> Dict[str, List[float]]:
    rng = np.random.RandomState(seed)
    gs = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in gs}
    vals: Dict[str, list] = {}
    for _ in range(n_boot):
        ii = np.concatenate([idx[g] for g in rng.choice(gs, len(gs))])
        for k, v in scores(y[ii], pred[ii], s[ii]).items():
            vals.setdefault(k, []).append(v)
    return {k: [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]
            for k, v in vals.items()}


def evaluate(pairs: List[tuple], X: np.ndarray, labels, thr: int, kind: str, n_boot: int) -> Dict:
    y = np.array([labels[p] >= thr for p in pairs], dtype=int)
    groups = np.array([c for c, _ in pairs])
    pred, s = loco_predict(X, y, groups, kind)
    major = int(y.mean() >= 0.5)
    return {"n": len(y), "pos_rate": round(float(y.mean()), 3), "majority_acc": round(float((y == major).mean()), 3),
            **{k: round(v, 3) for k, v in scores(y, pred, s).items()}, "ci": boot_ci(y, pred, s, groups, n_boot)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()

    labels = load_labels()
    cos = cosines(labels)
    feats = features()
    all_pairs = sorted(cos["bge-m3"])
    agent_pairs = sorted(p for p in all_pairs if {"skill_cov", "exp_fit", "ce"} <= feats.get(p, {}).keys())

    def X(pairs, cols):
        return np.array([[cos["bge-m3"][p] if c == "cos" else cos["qwen3-emb-0.6b"][p] if c == "cos_qwen"
                          else feats[p][c] for c in cols] for p in pairs], dtype=float)

    configs = [  # (tên, tập cặp, cột, kiểu)
        ("cos_bge-m3", "all", ["cos"], "thr"),
        ("cos_qwen3-emb", "all", ["cos_qwen"], "thr"),
        ("cos_bge-m3", "agent_top10", ["cos"], "thr"),
        ("lr_agent", "agent_top10", ["cos", "skill_cov", "exp_fit"], "lr"),
        ("lr_agent+ce", "agent_top10", ["cos", "skill_cov", "exp_fit", "ce"], "lr"),
    ]
    res = {"n_cv": len({c for c, _ in all_pairs}), "n_pairs_all": len(all_pairs), "n_pairs_agent": len(agent_pairs),
           "rows": []}
    for thr in (1, 2):
        for name, subset, cols, kind in configs:
            pairs = all_pairs if subset == "all" else agent_pairs
            r = evaluate(pairs, X(pairs, cols), labels, thr, kind, a.bootstrap)
            res["rows"].append({"name": f"{name}@{subset}@thr{thr}", "classifier": name, "pairs": subset,
                                "label_thr": thr, **r})
            print(res["rows"][-1], flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "matching_accuracy.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# Semantic Matching Accuracy — CV -> Job (nhãn fit thật)\n",
          f"{res['n_cv']} CV. Mỗi cặp (CV, job) có nhãn: hệ thống quyết định phù hợp / không; accuracy = tỉ lệ trùng nhãn "
          "người. Ngưỡng / hồi quy học leave-one-CV-out; CI 95% bootstrap theo CV. `all` = mọi cặp có nhãn nằm trong "
          f"cache vector ({res['n_pairs_all']}); `agent_top10` = cặp trong top-10 của agent có đủ đặc trưng rerank "
          f"({res['n_pairs_agent']}). majority = đoán toàn lớp đa số.\n",
          "Lưu ý: cặp có nhãn đến từ top-K của các cấu hình tìm kiếm (pooling), không phải cặp ngẫu nhiên -> thiếu cặp "
          "\"dễ\" (job khác hẳn ngành); accuracy trên cặp ngẫu nhiên sẽ cao hơn. Trên `agent_top10` gần 90% cặp đã phù "
          "hợp nên ở ngưỡng ≥ 1 mọi bộ phân loại gần như chỉ đoán \"phù hợp\" (bal. acc ≈ 0,5).\n"]
    for thr, title in ((1, "Phù hợp = nhãn ≥ 1"), (2, "Phù hợp = nhãn 2 (strict)")):
        md += [f"## {title}\n", "| bộ phân loại | cặp | n | tỉ lệ phù hợp | majority | **accuracy** | CI | bal. acc | F1 | AUC |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for r in (r for r in res["rows"] if r["label_thr"] == thr):
            ci = r["ci"]["acc"]
            md.append(f"| {r['classifier']} | {r['pairs']} | {r['n']} | {r['pos_rate']:.2f} | {r['majority_acc']:.2f} | "
                      f"**{r['acc']:.3f}** | [{ci[0]:.2f}, {ci[1]:.2f}] | {r['bal_acc']:.3f} | {r['f1']:.3f} | {r['auc']:.3f} |")
        md.append("")
    (OUT / "matching_accuracy.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    from eval_tracking import log_eval

    log_eval("eval_matching_accuracy", {"rows": [{k: v for k, v in r.items() if k != "ci"} for r in res["rows"]]},
             vars(a), [OUT / "matching_accuracy.md", OUT / "matching_accuracy.json"])


if __name__ == "__main__":
    main()
