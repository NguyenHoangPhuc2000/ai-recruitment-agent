"""
eval_ablation_at10.py
----------------------
nDCG@10 / P@10 / judged@10 của Baseline 1 (BM25) và Baseline 2 (bge-m3 dense) — số @10 trên slide 10, để so với
nDCG@10 trong paper BGE-M3. Dùng lại top-10 đã lưu của eval_ablation (bm25_runs.jsonl, runs.jsonl sw 1,0), cùng
công thức eval_rerank.metrics, chỉ đổi K = 10. Job chưa nhãn = không phù hợp (xem judged@10).
Chỉ nhãn người (1.028 cặp như ablation.md): bỏ fit_labels_*_llm.csv (110 nhãn LLM của eval_embedding_baseline,
gán sau ablation; load_labels() gom mọi CSV nên chạy lại ablation hôm nay sẽ tính cả chúng).

CHẠY (từ src/, không cần DB):  python -m agent.Eval.eval_ablation_at10
ĐẦU RA: labeling_cv2job/ablation/ablation_at10.{json,md}
"""

import json

import numpy as np

import agent.Eval.eval_rerank as R
from agent.Eval.eval_ablation import OUT
from agent.Eval.tune_cv2job_weights import LAB, read_labels


def main():
    labels = {}
    for f in sorted(LAB.rglob("fit_labels*.csv")):
        if not f.stem.endswith("_llm"):
            labels.update(read_labels(f))
    bm25 = {r["cv_id"]: r["jobs"] for r in map(json.loads, (OUT / "bm25_runs.jsonl").open(encoding="utf-8"))}
    dense = {r["cv_id"]: r["jobs"] for r in map(json.loads, (OUT / "runs.jsonl").open(encoding="utf-8"))
             if r["query"] == "rawtext" and r["sw"] == 1.0}
    cids = sorted(dense)
    assert len(cids) == 20 and set(bm25) == set(cids), (len(cids), len(bm25))
    R.K = 10  # metrics() đọc K của module: P, nDCG (cả IDCG), judged đều tính trên 10 vị trí
    rows = []
    for name, runs in (("B1_bm25", bm25), ("B2_bge-m3", dense)):
        for thr in (1, 2):
            per = [R.metrics([j["job_id"] for j in runs[c][:10]], c, labels, thr) for c in cids]
            rows.append({"method": name, "thr": thr, "n_cv": len(cids), "n_labels": len(labels),
                         **{k.replace("@5", "@10"): round(float(np.mean([p[k] for p in per])), 3)
                            for k in ("p@5", "ndcg@5", "judged@5")}})
    (OUT / "ablation_at10.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# Baseline @10 (20 CV, top-10 đã lưu của eval_ablation; job chưa nhãn = không phù hợp)\n",
          "| method | nhãn ≥ | p@10 | ndcg@10 | judged@10 |", "|---|---|---|---|---|"]
    md += [f"| {r['method']} | {r['thr']} | {r['p@10']} | {r['ndcg@10']} | {r['judged@10']} |" for r in rows]
    (OUT / "ablation_at10.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
