"""
eval_qdrant_vs_pgvector.py
---------------------------
Chất lượng bước retrieve_jobs trên TOÀN BỘ job_postings sau gộp trùng (66.088 job): Qdrant "jobs" (hybrid_search,
dense + sparse bge-m3) so với pgvector + FTS (search.weighted_hybrid_search_top_k), cùng truy vấn agent
(build_job_query), cùng cách agent lấy ứng viên: 20 kết quả -> agent/dedupe.py -> giữ 10.
Nhãn fit thật 20 CV (LABEL_FILES, có fit_labels_dedup.csv) + nhãn bổ sung trong thư mục qdrant/.
Δ = Qdrant − pgvector, CI 95% bootstrap ghép cặp theo CV; c_* = chỉ chấm trên job đã có nhãn (condensed).

CHẠY (từ src/, cần Postgres + Qdrant):
  python -m agent.Eval.eval_qdrant_vs_pgvector --write-supplement   # chạy search, tạo trang gán nhãn cặp chưa nhãn
  python -m agent.Eval.eval_qdrant_vs_pgvector --rescore            # chấm lại runs.jsonl sau khi lưu CSV nhãn
ĐẦU RA: agent/Eval/results/labeling_cv2job/qdrant/{qdrant_vs_pgvector.md, runs.jsonl, labeling_supplement.html}
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.Eval import eval_embedding_baseline as eb
from agent.Eval.tune_cv2job_weights import LAB, _HERE, read_labels, write_supplement

OUT = LAB / "qdrant"
FETCH, K = 20, 10  # như retrieve_jobs_node: DEDUPE_FETCH 20 -> dedupe -> RERANK_POOL 10
# Cặp nhãn mâu thuẫn sau gộp trùng (bản sao vs tin đại diện khác nhãn) -> đưa lại vào trang gán nhãn
RELABEL = {("22622351", "3887593436"), ("13343786", "3900978367")}


def load_labels() -> dict:
    labels = eb.load_labels()
    for f in sorted(OUT.glob("fit_labels_supplement*.csv")):
        labels.update(read_labels(f))
    return labels


def run(cvs: dict, cv_ids: list) -> list:
    from qdrant_jobs import hybrid_search
    from search import weighted_hybrid_search_top_k

    from agent.dedupe import dedupe_jobs
    from agent.job_nodes import build_job_query

    runs = []
    for c in cv_ids:
        q = build_job_query(cvs[c]["parsed"], cvs[c]["text"])
        for system, fn in (("pgvector", lambda: weighted_hybrid_search_top_k(q, k=FETCH, raise_errors=True)),
                           ("qdrant", lambda: hybrid_search(q, k=FETCH))):
            jobs = dedupe_jobs(fn())[:K]
            runs.append({"cv_id": c, "system": system,
                         "jobs": [{k: j.get(k) for k in ("job_id", "title", "company", "experience", "description")}
                                  for j in jobs]})
            print(f"{c} {system}: {len(jobs)} job", flush=True)
    return runs


def report(runs: list, labels: dict, n_boot: int) -> tuple:
    """(markdown, số liệu cho MLflow)."""
    rows = []
    for r in runs:
        gains = {j: g for (c, j), g in labels.items() if c == r["cv_id"]}
        top = [j["job_id"] for j in r["jobs"]]
        cond = eb.metrics([j for j in top if j in gains], gains)
        rows.append({"system": r["system"], "cv_id": r["cv_id"], **eb.metrics(top, gains),
                     "c_ndcg@10": cond["ndcg@10"], "c_p@5": cond["p@5"]})
    df = pd.DataFrame(rows)
    cols = ["ndcg@10", "p@5", "p@10", "mrr@10", "p@5_strict", "judged@10", "c_ndcg@10", "c_p@5"]
    a, b = (df[df.system == s].set_index("cv_id").sort_index() for s in ("pgvector", "qdrant"))
    idx = np.random.RandomState(42).randint(0, len(a), size=(n_boot, len(a)))
    lines = ["| system | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    nums = {"n_cv": len(a), "n_labels": len(labels)}
    for name, g in (("pgvector", a), ("qdrant", b)):
        lines.append(f"| {name} | " + " | ".join(f"{g[k].mean():.3f}" for k in cols) + " |")
        nums[name] = {k: float(g[k].mean()) for k in cols}
    delta = []
    for k in ("ndcg@10", "p@5", "c_ndcg@10"):
        d = (b[k] - a[k]).to_numpy()
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        delta.append(f"Δ{k} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        nums[f"delta_{k}"] = {"mean": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}
    overlap = np.mean([len({j["job_id"] for j in p["jobs"]} & {j["job_id"] for j in q["jobs"]}) / K
                       for p, q in zip(*(sorted((r for r in runs if r["system"] == s), key=lambda r: r["cv_id"])
                                         for s in ("pgvector", "qdrant")))])
    nums["top10_overlap"] = float(overlap)
    return "\n".join([f"# Qdrant vs pgvector — retrieve_jobs trên {len(a)} CV, {len(labels)} nhãn", "", *lines, "",
                      "Qdrant − pgvector (CI 95% bootstrap ghép cặp): " + "; ".join(delta),
                      f"Trùng top-10 giữa hai hệ: {overlap:.0%}"]), nums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--write-supplement", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=5000)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    cv_ids = sorted({c for c, _ in labels})
    cvs = {c["cv_id"]: c for c in map(json.loads, (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8"))
           if c["cv_id"] in cv_ids}
    path = OUT / "runs.jsonl"
    if a.rescore:
        runs = [json.loads(l) for l in path.open(encoding="utf-8")]
    else:
        runs = run(cvs, cv_ids)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in runs), encoding="utf-8")
    if a.write_supplement:  # cặp chưa nhãn trong top-10 hai hệ + 2 cặp mâu thuẫn (bỏ nhãn cũ để hiện lại trên trang)
        from qdrant_jobs import _jobs_from_db

        extra = [{"cv_id": c, "jobs": _jobs_from_db([j])} for c, j in sorted(RELABEL)]
        write_supplement(runs + extra, {p: g for p, g in labels.items() if p not in RELABEL}, cvs, K, OUT, 14)
    md, nums = report(runs, labels, a.bootstrap)
    (OUT / "qdrant_vs_pgvector.md").write_text(md + "\n", encoding="utf-8")
    from eval_tracking import log_eval

    log_eval("eval_qdrant_vs_pgvector", nums, vars(a), [OUT / "qdrant_vs_pgvector.md", path])
    print(md)


if __name__ == "__main__":
    main()
