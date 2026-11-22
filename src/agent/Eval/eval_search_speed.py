"""
eval_search_speed.py
---------------------
Đo tốc độ + chất lượng bước retrieve_jobs (search.weighted_hybrid_search_top_k, query = text CV thô, sw 0,9)
khi đổi 3 thứ:
  probes : số cụm ivfflat quét (pgvector mặc định 1; lists=94 -> chỉ quét ~1% bảng)
  terms  : cách chọn từ cho nhánh keyword — "tf" (cũ: từ lặp nhiều trong CV -> toàn từ phổ biến, OR khớp ~98% bảng)
           hoặc "idf" (từ hiếm theo bảng fts_term_df)
  scope  : nhánh keyword quét "all" (cả bảng, cũ) hay chỉ chấm điểm cho 100 ứng viên "semantic"
Chất lượng chấm bằng nhãn fit thật (3 file nhãn, 20 CV); job chưa nhãn tính là không phù hợp, kèm judged@5.
pool_fit@10 = số job phù hợp (nhãn >= 1) trong top-10 — đúng tập ứng viên agent đưa vào rerank R3.

CHẠY (từ src/, cần Postgres cv_matching + bảng fts_term_df):
  python -m agent.Eval.eval_search_speed [--write-supplement]
  python -m agent.Eval.eval_search_speed --rescore      # chấm lại runs.jsonl với nhãn mới, không cần Postgres
  python -m agent.Eval.eval_search_speed --rerank       # top-5 cuối sau R3 (cần eval_rerank --stage ce/skills --pool ...)
ĐẦU RA: agent/Eval/results/labeling_cv2job/search_speed/{search_speed.md, runs.jsonl}
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import pandas as pd

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.Eval.tune_cv2job_weights import LAB, _HERE, read_labels, write_supplement

# (probes, terms, scope); (1, "tf", "all") = cấu hình cũ
CONFIGS = [(1, "tf", "all"), (1, "idf", "all"), (1, "idf", "semantic"), (10, "idf", "semantic")]
# fit_labels_dedup.csv ĐẦU TIÊN: nhãn kế thừa từ bản sao (job_postings_dup, gộp trùng 2026-10-14) sang tin đại diện —
# nhãn gán trực tiếp cho tin đại diện ở các file sau luôn ghi đè.
LABEL_FILES = [LAB / "fit_labels_dedup.csv", LAB / "fit_labels.csv",LAB / "weights" / "fit_labels_supplement.csv",
               LAB / "rerank" / "fit_labels_rerank.csv", LAB / "search_speed" / "fit_labels_supplement2.csv",
               LAB / "search_speed" / "top10" / "fit_labels_supplement3.csv"]


def quality(ranked, gains) -> dict:
    top5 = ranked[:5]
    first = next((r for r, j in enumerate(top5, 1) if gains.get(j, 0) >= 1), None)
    return {"p@5": sum(gains.get(j, 0) >= 1 for j in top5) / 5,
            "p@5_strict": sum(gains.get(j, 0) >= 2 for j in top5) / 5,
            "mrr": 1 / first if first else 0.0,
            "judged@5": sum(j in gains for j in top5) / 5,
            "pool_fit@10": sum(gains.get(j, 0) >= 1 for j in ranked),
            "judged@10": sum(j in gains for j in ranked) / max(1, len(ranked))}


def rescore(out, labels, n_boot: int = 5000, seed: int = 42) -> None:
    """Chấm lại runs.jsonl đã lưu với nhãn mới (không cần Postgres, không đo thời gian) + CI bootstrap ghép cặp
    của chênh lệch so với cấu hình mặc định p1-idf-semantic."""
    import numpy as np

    rows = []
    for r in map(json.loads, (out / "runs.jsonl").open(encoding="utf-8")):
        gains = {jid: g for (cid, jid), g in labels.items() if cid == r["cv_id"]}
        rows.append({"config": r["query"], "cv_id": r["cv_id"], **quality([j["job_id"] for j in r["jobs"]], gains)})
    df = pd.DataFrame(rows)
    base = df[df.config == "p1-idf-semantic"].set_index("cv_id")
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(base), size=(n_boot, len(base)))
    out_rows = []
    for cfg, g in df.groupby("config", sort=False):
        g = g.set_index("cv_id").loc[base.index]
        row = {"config": cfg, **g.drop(columns="config").mean().to_dict()}
        for m in ("p@5", "mrr", "pool_fit@10"):
            d = (g[m] - base[m]).to_numpy()
            lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
            row[f"Δ{m}"] = f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
        out_rows.append(row)
    table = pd.DataFrame(out_rows)
    md = [f"# Chấm lại retrieve_jobs ({len(base)} CV, {len(labels)} nhãn)\n",
          "Từ runs.jsonl đã lưu. Δ = chênh so với p1-idf-semantic (mặc định), CI 95% bootstrap ghép cặp theo CV.\n",
          table.round(3).to_markdown(index=False)]
    (out / "search_speed_rescore.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))


def rerank_pools(labels, pools=("rawtext", "p1-idf-semantic", "p10-idf-semantic"), n_boot: int = 5000,
                 seed: int = 42) -> None:
    """Top-5 CUỐI mà agent trả: R3 với trọng số cố định của agent (agent/rerank.WEIGHTS) áp lên top-10 của từng
    cấu hình search. Cần features (ce, skill_cov) đã tính: eval_rerank --stage ce|skills --pool <cấu hình>."""
    import numpy as np

    from agent.Eval.eval_rerank import cv_matrix, load_candidates, load_features, metrics, rank_ids
    from agent.rerank import WEIGHTS

    feats = load_features()
    per = {}
    for pool in pools:
        cands = load_candidates(pool)
        miss = sum((cid, j["job_id"]) not in feats or "ce" not in feats[(cid, j["job_id"])]
                   or "skill_cov" not in feats[(cid, j["job_id"])] for cid, c in cands.items() for j in c["jobs"])
        if miss:
            print(f"  {pool}: {miss} cặp thiếu features -> chạy eval_rerank --stage ce/skills --pool {pool}")
        per[pool] = {cid: rank_ids(c, cv_matrix(cid, c, feats), WEIGHTS) for cid, c in cands.items()}
    cids = sorted(set.intersection(*(set(v) for v in per.values())))
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(cids), size=(n_boot, len(cids)))
    base_pool = "rawtext"  # agent trước commit 6dad649
    rows = []
    for thr in (1, 2):
        base = {c: metrics(per[base_pool][c], c, labels, thr) for c in cids}
        for pool in pools:
            m = {c: metrics(per[pool][c], c, labels, thr) for c in cids}
            row = {"pool": pool, "thr": thr, **{k: np.mean([m[c][k] for c in cids])
                                                for k in ("p@5", "mrr", "ndcg@5", "hit@5", "judged@5")}}
            for k in ("p@5", "ndcg@5"):
                d = np.array([m[c][k] - base[c][k] for c in cids])
                lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
                row[f"Δ{k}"] = f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
            rows.append(row)
    table = pd.DataFrame(rows)
    out = LAB / "search_speed"
    md = [f"# Top-5 cuối sau rerank R3 theo pool search ({len(cids)} CV, {len(labels)} nhãn)\n",
          f"R3 trọng số cố định của agent {WEIGHTS}. rawtext = pool cũ (probes=1, từ TF, keyword cả bảng). "
          f"Δ so với {base_pool}, CI 95% bootstrap ghép cặp.\n"]
    for thr, g in table.groupby("thr"):
        md.append(f"\n## Nhãn >= {thr}\n\n" + g.drop(columns="thr").round(3).to_markdown(index=False))
    (out / "search_speed_rerank.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))


def compare_skill_models(labels, models, pool: str = "p10-idf-semantic", n_boot: int = 5000, seed: int = 42) -> None:
    """Top-5 cuối sau R3 (trọng số cố định của agent) khi đổi model trích kỹ năng job; Δ so với models[0].
    Cần eval_rerank --stage skills --pool <pool> --skill-model <model> cho từng model."""
    import numpy as np

    import agent.Eval.eval_rerank as er
    from agent.rerank import WEIGHTS

    cands = er.load_candidates(pool)
    per = {}
    for m in models:
        er.SKILL_MODEL = m
        feats = er.load_features()
        miss = sum("skill_cov" not in feats.get((cid, j["job_id"]), {}) for cid, c in cands.items() for j in c["jobs"])
        if miss:
            print(f"  {m}: {miss} cặp thiếu skill_cov -> eval_rerank --stage skills --pool {pool} --skill-model {m}")
        per[m] = {cid: er.rank_ids(c, er.cv_matrix(cid, c, feats), WEIGHTS) for cid, c in cands.items()}
    cids = sorted(cands)
    idx = np.random.RandomState(seed).randint(0, len(cids), size=(n_boot, len(cids)))
    rows = []
    for thr in (1, 2):
        base = {c: er.metrics(per[models[0]][c], c, labels, thr) for c in cids}
        for m in models:
            mm = {c: er.metrics(per[m][c], c, labels, thr) for c in cids}
            row = {"skill_model": m, "thr": thr, **{k: np.mean([mm[c][k] for c in cids])
                                                    for k in ("p@5", "mrr", "ndcg@5", "hit@5", "judged@5")}}
            for k in ("p@5", "ndcg@5"):
                d = np.array([mm[c][k] - base[c][k] for c in cids])
                lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
                row[f"Δ{k}"] = f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
            rows.append(row)
    table = pd.DataFrame(rows)
    md = [f"# Top-5 cuối sau rerank R3 theo model trích kỹ năng job ({len(cids)} CV, {len(labels)} nhãn, pool {pool})\n",
          f"R3 trọng số cố định của agent {WEIGHTS}. Δ so với {models[0]}, CI 95% bootstrap ghép cặp.\n"]
    for thr, g in table.groupby("thr"):
        md.append(f"\n## Nhãn >= {thr}\n\n" + g.drop(columns="thr").round(3).to_markdown(index=False))
    (LAB / "search_speed" / "skill_model_rerank.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="Tốc độ + chất lượng retrieve_jobs theo probes / cách chọn từ keyword")
    ap.add_argument("--skill-models", nargs="+", help="so top-5 cuối sau R3 giữa các model trích kỹ năng job")
    ap.add_argument("--write-supplement", action="store_true", help="tạo trang gán nhãn cho cặp top-5 chưa có nhãn")
    ap.add_argument("--rescore", action="store_true", help="chỉ chấm lại runs.jsonl đã lưu với nhãn hiện có")
    ap.add_argument("--rerank", action="store_true", help="chấm top-5 CUỐI sau rerank R3 cho từng pool search")
    a = ap.parse_args()
    if a.rescore or a.rerank or a.skill_models:
        labels = {}
        for p in LABEL_FILES:
            labels.update(read_labels(p))
        if a.skill_models:
            return compare_skill_models(labels, a.skill_models)
        return rerank_pools(labels) if a.rerank else rescore(LAB / "search_speed", labels)

    import search
    from embedding import encode_query

    out = LAB / "search_speed"
    out.mkdir(parents=True, exist_ok=True)
    pool = json.loads((LAB / "label_pool.json").read_text(encoding="utf-8"))
    ids = {j["jd_id"] for j in pool["jds"]}
    cvs = [c for c in map(json.loads, (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8")) if c["cv_id"] in ids]
    labels = {}
    for p in LABEL_FILES:
        labels.update(read_labels(p))

    encode_query("warm up")  # nạp model trước, để thời gian đo chỉ là search
    base = search.settings
    runs, rows = [], []
    for i, cv in enumerate(cvs, 1):
        q = cv["text"][:2000]
        for probes, terms, scope in CONFIGS:  # xen kẽ cấu hình trong từng CV -> cache Postgres công bằng giữa các cấu hình
            search.settings = dataclasses.replace(base, ivfflat_probes=probes)
            os.environ["KEYWORD_TERMS"] = terms
            t = time.perf_counter()
            res = search.weighted_hybrid_search_top_k(q, k=10, keyword_scope=scope)
            sec = time.perf_counter() - t
            ranked = [str(j["job_id"]) for j in res]
            gains = {jid: g for (cid, jid), g in labels.items() if cid == cv["cv_id"]}
            rows.append({"config": f"probes={probes}, {terms}, {scope}", "cv_id": cv["cv_id"], "seconds": sec,
                         **quality(ranked, gains)})
            runs.append({"cv_id": cv["cv_id"], "query": f"p{probes}-{terms}-{scope}", "sw": 0.9,
                         "jobs": [{"job_id": str(j["job_id"]), "title": j["title"], "company": j.get("company"),
                                   "experience": j.get("experience"), "description": j.get("description")}
                                  for j in res]})
        print(f"  {i}/{len(cvs)} CV", flush=True)
    search.settings = base

    with (out / "runs.jsonl").open("w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows)
    table = df.groupby("config", sort=False).agg(
        seconds_median=("seconds", "median"), seconds_max=("seconds", "max"), p5=("p@5", "mean"),
        p5_strict=("p@5_strict", "mean"), mrr=("mrr", "mean"), judged5=("judged@5", "mean"),
        pool_fit10=("pool_fit@10", "mean")).reset_index()
    md = [f"# Tốc độ + chất lượng retrieve_jobs ({len(cvs)} CV, {len(labels)} nhãn)\n",
          "Query = text CV thô 2000 ký tự, sw 0,9 / kw 0,1, top-10. Thời gian = 1 lần gọi search (model đã nạp, "
          "cache Postgres ấm). Job chưa nhãn tính là không phù hợp — judged@5 thấp nghĩa là cấu hình bị chấm thiệt.\n",
          table.round(3).to_markdown(index=False)]
    (out / "search_speed.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    if a.write_supplement:
        write_supplement(runs, labels, {c["cv_id"]: c for c in cvs}, 5, out, 42)


if __name__ == "__main__":
    main()
