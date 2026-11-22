"""
eval_ablation.py
-----------------
Bảng ablation Task 2 CV -> Job trên CÙNG 20 CV, CÙNG bộ nhãn fit (mọi file fit_labels*.csv trong labeling_cv2job),
CÙNG metric top-5 (job chưa nhãn = không phù hợp; báo judged@5):
  B1_bm25     BM25 Okapi (rank_bm25; tokenizer + stop word như baselinemodel/baseline1_lexical.py), "title. description"
  B2_bge-m3   dense bge-m3 (pgvector, sw 1,0)
  V1_hybrid   dense 0,9 + keyword 0,1 (embeddings/search.py; = R0 của eval_rerank)
  V2_ce       V1 top-10 -> cross-encoder bge-reranker-v2-m3
  V3_multi    V1 + độ phủ kỹ năng + khớp cấp độ, trọng số leave-one-CV-out
  Vfinal_agent trọng số cố định trong agent/rerank.WEIGHTS (hybrid 1 + kỹ năng 2 + cấp độ 0, không CE)
Query mọi cách = text CV thô 2000 ký tự (agent/job_nodes.build_job_query).
Mọi cách tìm trên CÙNG corpus: bảng job_postings hiện tại (đã gộp trùng; bản sao nằm ở job_postings_dup, không dùng).
Không dùng lại cache weights/runs.jsonl (tạo trên corpus 94k trước khi gộp trùng).

CHẠY (từ src/, cần Postgres; mỗi stage một process để không tranh RAM/VRAM, như eval_rerank):
  python -m agent.Eval.eval_ablation --stage search    # dense + hybrid (search.py) + BM25
  python -m agent.Eval.eval_ablation --stage ce        # cross-encoder cho top-10 hybrid mới (GPU)
  python -m agent.Eval.eval_ablation --stage skills    # kỹ năng job bằng LLM lõi (Ollama)
  python -m agent.Eval.eval_ablation --stage eval      # chấm; trang gán nhãn bổ sung nếu top-5 còn cặp chưa nhãn
ĐẦU RA: labeling_cv2job/ablation/{ablation.md, ablation.json, runs.jsonl, bm25_runs.jsonl, labeling_supplement.html}
"""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import Dict, List

import numpy as np
import pandas as pd

import agent.Eval.eval_rerank as R
from agent.Eval.tune_cv2job_weights import _HERE, LAB, read_labels, run_searches, write_supplement
from agent.job_nodes import build_job_query

OUT = LAB / "ablation"
METHODS = ["B1_bm25", "B2_bge-m3", "V1_hybrid", "V2_ce", "V3_multi", "Vfinal_agent"]


def load_labels() -> Dict[tuple, int]:
    labels = {}
    for f in sorted(LAB.rglob("fit_labels*.csv")):
        labels.update(read_labels(f))
    return labels


def search_runs(cvs: List[Dict]) -> Dict[float, Dict[str, List[Dict]]]:
    """sw -> cv -> top-10 trên DB hiện tại (cache ablation/runs.jsonl)."""
    out: Dict[float, Dict[str, List[Dict]]] = {}
    for r in run_searches(cvs, [1.0, 0.9], R.TOP_N, OUT / "runs.jsonl"):
        if r["query"] == "rawtext":
            out.setdefault(r["sw"], {})[r["cv_id"]] = r["jobs"][:R.TOP_N]
    return out


def bm25_runs(cands: Dict[str, Dict]) -> Dict[str, List[Dict]]:
    path = OUT / "bm25_runs.jsonl"
    if path.exists():
        return {r["cv_id"]: r["jobs"] for r in map(json.loads, path.open(encoding="utf-8"))}
    from rank_bm25 import BM25Okapi

    from db import get_db_connection
    from sparse_search import STOP_WORDS

    cols = "job_id, title, company, experience, description"
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT {cols} FROM job_postings;")
            jobs = [dict(zip(("job_id", "title", "company", "experience", "description"), r)) for r in cur.fetchall()]
    finally:
        conn.close()

    def tok(s: str) -> List[str]:  # = baselinemodel/baseline1_lexical._simple_tokenize
        return [t for t in re.findall(r"[a-zA-Z0-9À-ỹ]+", s.lower()) if t not in STOP_WORDS]

    t = time.perf_counter()
    bm = BM25Okapi([tok(f"{j['title'] or ''}. {j['description'] or ''}") for j in jobs])
    print(f"BM25 index {len(jobs)} job: {time.perf_counter() - t:.0f} s", flush=True)
    out = {}
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for cid, c in cands.items():
            scores = bm.get_scores(tok(build_job_query(c["cv"]["parsed"], c["cv"]["text"])))
            out[cid] = [{**jobs[i], "job_id": str(jobs[i]["job_id"])} for i in np.argsort(-scores)[:R.TOP_N]]
            f.write(json.dumps({"cv_id": cid, "jobs": out[cid]}, ensure_ascii=False, default=str) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser(description="Bảng ablation B1/B2/V1..Vfinal trên nhãn fit thật CV -> Job")
    ap.add_argument("--stage", choices=["search", "ce", "skills", "eval"], required=True)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    from agent.explain import DEFAULT_MODEL

    R.SKILL_MODEL = DEFAULT_MODEL  # đặc trưng kỹ năng của LLM lõi đang chạy trong agent
    labels = load_labels()
    cv_ids = set(R.load_candidates("rawtext"))  # 20 CV có nhãn fit
    cvs = [c for c in map(json.loads, (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8")) if c["cv_id"] in cv_ids]
    runs = search_runs(cvs)
    cands = {c["cv_id"]: {"cv": c, "jobs": runs[0.9][c["cv_id"]]} for c in cvs}
    cids = sorted(cands)
    if a.stage == "search":
        bm25_runs(cands)
        return
    if a.stage == "ce":
        return R.stage_ce(cands)
    if a.stage == "skills":
        return R.stage_skills(cands)
    feats = R.load_features()
    mats = {c: R.cv_matrix(c, cands[c], feats) for c in cids}
    print(f"{len(cids)} CV, {len(labels)} nhãn, đặc trưng kỹ năng: {R.skill_features_path().name}", flush=True)

    def loo(grid) -> Dict[str, List[str]]:
        picked = {}
        for held in cids:
            best = max(grid, key=lambda w: np.mean([R.metrics(R.rank_ids(cands[c], mats[c], w), c, labels, 1)["ndcg@5"]
                                                    for c in cids if c != held]))
            picked[held] = R.rank_ids(cands[held], mats[held], best)
        return picked

    bm25, dense = bm25_runs(cands), runs[1.0]
    top5 = {"B1_bm25": {c: [j["job_id"] for j in bm25[c][:R.K]] for c in cids},
            "B2_bge-m3": {c: [j["job_id"] for j in dense[c][:R.K]] for c in cids},
            "V1_hybrid": loo(R.GRIDS["R0_hybrid"]), "V2_ce": loo(R.GRIDS["R1_crossenc"]),
            "V3_multi": loo(R.GRIDS["R2_multifactor"]), "Vfinal_agent": loo(R.GRIDS["R3_agent"])}

    rng = np.random.RandomState(a.seed)
    idx = rng.randint(0, len(cids), size=(a.bootstrap, len(cids)))
    rows = []
    for thr in (1, 2):
        per = {m: {c: R.metrics(top5[m][c], c, labels, thr) for c in cids} for m in METHODS}
        for m in METHODS:
            row = {"method": m, "thr": thr, **{k: float(np.mean([per[m][c][k] for c in cids]))
                                                for k in ("p@5", "mrr", "ndcg@5", "hit@5", "judged@5")}}
            for k in ("p@5", "ndcg@5"):
                d = np.array([per[m][c][k] - per["B2_bge-m3"][c][k] for c in cids])
                lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
                row[f"Δ{k}_vs_B2"] = f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
            rows.append(row)
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_json(OUT / "ablation.json", orient="records", force_ascii=False, indent=1)

    md = [f"# Ablation CV -> Job: Baseline 1 / Baseline 2 / V1 ... V-final ({len(cids)} CV, {len(labels)} nhãn fit)\n",
          "Cùng 20 CV, cùng query (text CV 2000 ký tự), cùng bộ nhãn, top-5. Job chưa nhãn = không phù hợp (xem judged@5). "
          "mrr trong top-5. Δ so với Baseline 2 (bge-m3 dense), CI 95% bootstrap ghép cặp theo CV. "
          "Trọng số V3 chọn leave-one-CV-out.\n"]
    for thr, g in table.groupby("thr"):
        md.append(f"\n## Phù hợp: nhãn >= {thr}\n\n" + g.drop(columns="thr").round(3).to_markdown(index=False))
    (OUT / "ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    from eval_tracking import log_eval

    log_eval("eval_ablation", {"table": rows}, vars(a), [OUT / "ablation.json"])

    byid = {j["job_id"]: j for rr in (bm25, dense) for js in rr.values() for j in js}
    byid.update({j["job_id"]: j for c in cands.values() for j in c["jobs"]})
    sup = [{"cv_id": c, "jobs": [byid[j] for j in top5[m][c]]} for m in METHODS for c in cids]
    if any((r["cv_id"], j["job_id"]) not in labels for r in sup for j in r["jobs"]):
        cvs = {c: cands[c]["cv"] for c in cids}
        write_supplement(sup, labels, cvs, R.K, OUT, a.seed)


if __name__ == "__main__":
    main()
