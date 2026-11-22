"""
tune_cv2job_weights.py
-----------------------
Đo lại trọng số semantic/keyword của search.weighted_hybrid_search_top_k() cho chiều CV -> Job, bằng NHÃN FIT
THẬT (labeling_cv2job: 20 CV, 243 cặp) — sau khi sửa FTS (commit 745da14: OR thay AND, fts_tokens 'simple').
Trọng số 0,9/0,1 cũ được chọn lúc nhánh keyword gần như hỏng nên cần đo lại.

Với mỗi CV x query (agent | rawtext) x trọng số: lấy top-K job, chấm bằng nhãn 0/1/2.
Job chưa có nhãn (ngoài pool) tính là KHÔNG phù hợp (pooling chuẩn) -> báo kèm judged@K (tỉ lệ top-K đã có nhãn);
judged thấp nghĩa là cấu hình đó bị chấm thiệt -> xuất unjudged_pairs.jsonl để gán bổ sung (--write-supplement).

CHẠY (từ src/, cần Postgres cv_matching):
  python -m agent.Eval.tune_cv2job_weights
  python -m agent.Eval.tune_cv2job_weights --write-supplement      # tạo labeling_supplement.html cho cặp chưa nhãn
ĐẦU RA: agent/Eval/results/labeling_cv2job/weights/{weights.md, weights.json, runs.jsonl}
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.job_nodes import parsed_prefix_query  # "agent" = query cũ (chức danh + kỹ năng + CV)

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
LAB = _HERE / "results" / "labeling_cv2job"
sys.path.insert(0, str(_SRC / "embeddings" / "Eval"))
from eval_fit_labels import per_jd_metrics  # noqa: E402

WEIGHTS = [1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.0]


def read_labels(path: Path) -> Dict[tuple, int]:
    out = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            v = (r.get("label") or "").strip()
            if v in ("0", "1", "2"):
                out[(str(r["jd_id"]), str(r["cv_id"]))] = int(v)
    return out


def run_searches(cvs: List[Dict], weights: List[float], k: int, cache: Path) -> List[Dict]:
    """Kết quả search, cache theo (cv, query, sw) vào runs.jsonl để chạy lại không cần Postgres."""
    from search import weighted_hybrid_search_top_k

    done = {}
    if cache.exists():
        for r in map(json.loads, cache.open(encoding="utf-8")):
            done[(r["cv_id"], r["query"], r["sw"])] = r
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("a", encoding="utf-8") as f:
        for i, cv in enumerate(cvs, 1):
            queries = {"agent": parsed_prefix_query(cv["parsed"], cv["text"]), "rawtext": cv["text"][:2000]}
            for qname, q in queries.items():
                for sw in weights:
                    key = (cv["cv_id"], qname, sw)
                    if key in done:
                        continue
                    res = weighted_hybrid_search_top_k(q, k=k, semantic_weight=sw, keyword_weight=round(1 - sw, 4))
                    r = {"cv_id": cv["cv_id"], "query": qname, "sw": sw,
                         "jobs": [{"job_id": str(j["job_id"]), "title": j["title"], "company": j.get("company"),
                                   "experience": j.get("experience"), "description": j.get("description")} for j in res]}
                    done[key] = r
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
            print(f"  {i}/{len(cvs)} CV {cv['category']}", flush=True)
    return list(done.values())


def evaluate(runs: List[Dict], labels: Dict[tuple, int], k: int, n_boot: int, seed: int):
    rows = []
    for r in runs:
        ranked = [j["job_id"] for j in r["jobs"]][:k]
        gains_all = {jid: g for (cid, jid), g in labels.items() if cid == r["cv_id"]}
        judged = sum((r["cv_id"], j) in labels for j in ranked) / max(1, len(ranked))
        for thr in (1, 2):
            if not any(g >= thr for g in gains_all.values()):
                continue
            m = per_jd_metrics(ranked, gains_all, thr, [k])
            rows.append({"query": r["query"], "sw": r["sw"], "thr": thr, "cv_id": r["cv_id"],
                         "mrr": m["mrr"], f"p@{k}": m[f"p@{k}"], f"ndcg@{k}": m[f"ndcg@{k}"],
                         f"hit@{k}": m[f"hit@{k}"], f"judged@{k}": judged})
    df = pd.DataFrame(rows)
    rng = np.random.RandomState(seed)
    out = []
    for (q, thr), g in df.groupby(["query", "thr"]):
        base = g[g["sw"] == 0.9].set_index("cv_id")
        cvs = sorted(base.index)
        idx = rng.randint(0, len(cvs), size=(n_boot, len(cvs)))
        for sw, gg in g.groupby("sw"):
            gg = gg.set_index("cv_id").loc[cvs]
            d = (gg[f"p@{k}"] - base[f"p@{k}"]).to_numpy()
            bm = d[idx].mean(axis=1)
            lo, hi = np.percentile(bm, [2.5, 97.5])
            out.append({"query": q, "thr": thr, "sw": sw, "kw": round(1 - sw, 2), "n_cv": len(cvs),
                        "mrr": gg["mrr"].mean(), f"p@{k}": gg[f"p@{k}"].mean(), f"ndcg@{k}": gg[f"ndcg@{k}"].mean(),
                        f"hit@{k}": gg[f"hit@{k}"].mean(), f"judged@{k}": gg[f"judged@{k}"].mean(),
                        f"Δp@{k}_vs_0.9": d.mean(), "ci95": f"[{lo:+.3f}, {hi:+.3f}]"})
    return pd.DataFrame(out).sort_values(["thr", "query", "sw"], ascending=[True, True, False])


def write_supplement(runs: List[Dict], labels: Dict[tuple, int], cvs: Dict[str, Dict], k: int, out: Path, seed: int):
    """labeling_supplement.html: chỉ các cặp (CV, job) trong top-K của mọi cấu hình mà chưa có nhãn."""
    from agent.Eval.make_cv2job_label_sheet import html_template, job_text

    need: Dict[str, Dict[str, Dict]] = {}
    for r in runs:
        for j in r["jobs"][:k]:
            if (r["cv_id"], j["job_id"]) not in labels:
                need.setdefault(r["cv_id"], {})[j["job_id"]] = j
    rng = random.Random(seed)
    items = []
    for cid, jobs in need.items():
        ids = list(jobs)
        rng.shuffle(ids)
        cv = cvs[cid]
        items.append({"jd_id": cid, "title": cv["parsed"].get("title") or "CV", "text": cv["text"][:6000],
                      "items": [{"cv_id": jid, "text": job_text(jobs[jid], 6000)} for jid in ids]})
    rng.shuffle(items)
    n = sum(len(v) for v in need.values())
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    html = (html_template().replace("__DATA__", data).replace("__RUNID__", f"cv2job-supplement-{seed}-{n}")
            .replace("__TITLE__", "Gán nhãn bổ sung CV -> Job"))
    (out / "labeling_supplement.html").write_text(html, encoding="utf-8")
    print(f"Cặp chưa nhãn trong top-{k}: {n} ({len(need)} CV) -> {out / 'labeling_supplement.html'}")


def main():
    ap = argparse.ArgumentParser(description="Đo lại trọng số hybrid CV -> Job bằng nhãn fit thật")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--labels", nargs="+", default=[str(LAB / "fit_labels.csv")])
    ap.add_argument("--write-supplement", action="store_true")
    a = ap.parse_args()

    out = LAB / "weights"
    pool = json.loads((LAB / "label_pool.json").read_text(encoding="utf-8"))
    ids = {j["jd_id"] for j in pool["jds"]}
    cvs = {c["cv_id"]: c for c in map(json.loads, (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8")) if c["cv_id"] in ids}
    labels = {}
    for p in a.labels:
        labels.update(read_labels(Path(p)))
    runs = run_searches(list(cvs.values()), WEIGHTS, max(a.k, 10), out / "runs.jsonl")
    table = evaluate(runs, labels, a.k, a.bootstrap, a.seed)
    table.to_json(out / "weights.json", orient="records", force_ascii=False, indent=1)
    md = [f"# Trọng số hybrid CV -> Job (nhãn fit thật, {len(cvs)} CV, {len(labels)} nhãn)\n",
          "sw = semantic, kw = keyword. Job chưa nhãn tính là không phù hợp; judged@K = tỉ lệ top-K đã có nhãn.\n"]
    for thr, g in table.groupby("thr"):
        md.append(f"\n## Ngưỡng phù hợp: nhãn >= {thr}\n\n" + g.drop(columns="thr").round(3).to_markdown(index=False))
    (out / "weights.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    if a.write_supplement:
        write_supplement(runs, labels, cvs, a.k, out, a.seed)


if __name__ == "__main__":
    main()
