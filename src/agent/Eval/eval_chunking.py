"""
eval_chunking.py
-----------------
Đo cách chia đoạn job cho pipeline Qdrant (embeddings/qdrant_jobs.py) trên CÙNG tập con + nhãn fit thật của baseline
embedding (eval_embedding_baseline: 20 CV, corpus 10.450 job, nhãn đủ top-10 của các hệ đã đo):
  whole          : 1 vector / job ("title. description", 1024 token) — cách hiện tại (pgvector)
  window         : cửa sổ ~180 từ chồng 40 trên cả bài, điểm job = đoạn cao nhất
  section        : theo mục (job_sections), bỏ mục pháp lý, tiền tố "<title> — <mục>:", điểm job = đoạn cao nhất
  section+sparse : section + nhánh sparse bge-m3 (thay Postgres FTS), hợp nhất min-max 0,9 / 0,1 như search.py
  sparse         : chỉ nhánh sparse (đối chiếu với keyword-only)
Truy vấn = text CV 2000 ký tự; dense có tiền tố EMBEDDING_INSTRUCTION, sparse dùng text CV trơn.
Offline bằng numpy (không cần Qdrant); --qdrant kiểm lại cấu hình section(+sparse) trên Qdrant thật + đo thời gian.

CHẠY (từ src/; GPU khuyến nghị):
  python -m agent.Eval.eval_chunking                 # offline
  python -m agent.Eval.eval_chunking --qdrant        # + nạp collection job_chunks_eval vào Qdrant và đo lại
  python -m agent.Eval.eval_chunking --write-supplement
ĐẦU RA: agent/Eval/results/labeling_cv2job/chunking/{chunking.md, chunking.json, rankings.json}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.Eval import eval_embedding_baseline as eb
from agent.Eval.tune_cv2job_weights import LAB, _HERE, read_labels
from agent.job_nodes import build_job_query

OUT = LAB / "chunking"
CACHE = eb.CACHE
TAG = "10000_7"
DENSE_W = 0.9


def encode_chunks(enc, jobs: List[Dict], mode: str):
    """(job_index của từng đoạn, dense, sparse) — cache theo mode."""
    from job_sections import chunk_job

    path = CACHE / f"chunks_{mode}_{TAG}.npz"
    owner, texts = [], []
    for i, j in enumerate(jobs):
        for c in chunk_job(j["title"], j["description"], mode):
            owner.append(i)
            texts.append(c["text"])
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return np.array(owner), z["dense"], list(z["sparse"])
    t = time.perf_counter()
    dense, sparse = enc.encode(texts, batch_size=8 if mode == "whole" else 32)  # whole 1024 token: VRAM 4 GB
    sec = time.perf_counter() - t
    print(f"[{mode}] {len(texts)} đoạn / {len(jobs)} job, {sec:.0f} s ({1000 * sec / len(jobs):.0f} ms/job)", flush=True)
    np.savez(path, dense=dense, sparse=np.array(sparse, dtype=object))
    (CACHE / f"chunks_{mode}_{TAG}_timing.json").write_text(json.dumps({"n_chunks": len(texts), "n_jobs": len(jobs),
                                                                       "encode_s": sec}))
    return np.array(owner), dense, sparse


def to_csr(vecs: List[Dict[int, float]], dim: int = 250002):
    from scipy.sparse import csr_matrix

    rows, cols, vals = [], [], []
    for r, v in enumerate(vecs):
        rows += [r] * len(v)
        cols += list(v)
        vals += list(v.values())
    return csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(len(vecs), dim))


def job_max(scores: np.ndarray, owner: np.ndarray, n_jobs: int) -> np.ndarray:
    out = np.full(n_jobs, -np.inf, dtype=np.float32)
    np.maximum.at(out, owner, scores)
    return out


def minmax_top(x: np.ndarray, pool: int = 200) -> np.ndarray:
    """Min-max trong `pool` job cao nhất của nhánh (ngoài pool = 0), như weighted hybrid của search.py."""
    out = np.zeros_like(x)
    top = np.argsort(-x)[:pool]
    lo, hi = x[top].min(), x[top].max()
    out[top] = (x[top] - lo) / (hi - lo + 1e-4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qdrant", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--write-supplement", action="store_true")
    a = ap.parse_args()

    labels = eb.load_labels()
    for f in sorted(OUT.glob("fit_labels_supplement*.csv")):  # nhãn bổ sung cho cặp chưa nhãn của các cách chia đoạn
        labels.update(read_labels(f))
    cv_ids = sorted({c for c, _ in labels})
    cvs = {c["cv_id"]: c for c in map(json.loads, (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8"))
           if c["cv_id"] in cv_ids}
    jobs = json.loads((CACHE / f"corpus_{TAG}.json").read_text(encoding="utf-8"))
    ids = [j["job_id"] for j in jobs]
    queries = [build_job_query(cvs[c]["parsed"], cvs[c]["text"]) for c in cv_ids]

    from config import settings
    from qdrant_jobs import M3Encoder

    eb.unload_ollama()
    enc = M3Encoder(max_length=512)  # ~1,1 GB VRAM fp16
    qd, qs1 = enc.encode([settings.embedding_instruction + q for q in queries], batch_size=4)  # qs1: sparse cùng lượt
    _, qs = enc.encode(queries, batch_size=4)

    whole = np.load(CACHE / f"bge-m3_{TAG}.npz")["docs"]  # nhúng nguyên bài, 1024 token (baseline)
    scores: Dict[str, np.ndarray] = {"whole": qd @ whole.T}
    enc.max_length = 1024  # whole+sparse: cùng độ dài với baseline (phương án Qdrant 1 vector/job)
    _, wd, wsp = encode_chunks(enc, jobs, "whole")
    enc.max_length = 512
    cos = float(np.median(np.sum(wd * whole, axis=1)))
    print(f"[whole] cos median với vector baseline = {cos:.4f}", flush=True)
    S_wsp = (to_csr(qs) @ to_csr(wsp).T).toarray()
    scores["whole+sparse"] = np.stack([DENSE_W * minmax_top(qd[i] @ wd.T) + (1 - DENSE_W) * minmax_top(S_wsp[i])
                                       for i in range(len(cv_ids))])
    S_1p = (to_csr(qs1) @ to_csr(wsp).T).toarray()  # 1 lượt nhúng query: sparse lấy từ text có instruction
    scores["whole+sparse 1pass"] = np.stack([DENSE_W * minmax_top(qd[i] @ wd.T) + (1 - DENSE_W) * minmax_top(S_1p[i])
                                             for i in range(len(cv_ids))])
    for mode in ("window", "section"):
        owner, dense, sparse = encode_chunks(enc, jobs, mode)
        dmax = np.stack([job_max(qd[i] @ dense.T, owner, len(jobs)) for i in range(len(cv_ids))])
        scores[mode] = dmax
        if mode == "section":
            S_sp = (to_csr(qs) @ to_csr(sparse).T).toarray()  # [CV, đoạn]
            smax = np.stack([job_max(S_sp[i], owner, len(jobs)) for i in range(len(cv_ids))])
            scores["sparse"] = smax
            scores["section+sparse"] = np.stack([DENSE_W * minmax_top(dmax[i]) + (1 - DENSE_W) * minmax_top(smax[i])
                                                 for i in range(len(cv_ids))])

    rankings, rows = {}, []
    for name, S in scores.items():
        for qi, c in enumerate(cv_ids):
            order = [ids[i] for i in np.argsort(-S[qi])]
            top = order[:10]
            rankings.setdefault(name, {})[c] = top
            gains = {jid: g for (cid, jid), g in labels.items() if cid == c}
            cond = eb.metrics([j for j in order if j in gains][:10], gains)
            rows.append({"config": name, "cv_id": c, **eb.metrics(top, gains),
                         **{f"c_{k}": cond[k] for k in ("ndcg@10", "p@5")}})

    if a.qdrant:
        rows += qdrant_check(enc, jobs, cv_ids, qd, qs, labels, rankings)

    import pandas as pd

    df = pd.DataFrame(rows)
    base = df[df.config == "whole"].set_index("cv_id").loc[cv_ids]
    rng = np.random.RandomState(42)
    idx = rng.randint(0, len(cv_ids), size=(a.bootstrap, len(cv_ids)))
    cols = ["ndcg@10", "p@5", "p@10", "mrr@10", "p@5_strict", "judged@10", "c_ndcg@10", "c_p@5"]
    table = []
    for name in dict.fromkeys(df.config):
        g = df[df.config == name].set_index("cv_id").loc[cv_ids]
        row = {"config": name, **{k: round(float(g[k].mean()), 3) for k in cols}}
        if name != "whole":
            for k in ("ndcg@10", "p@5", "c_ndcg@10"):
                d = (g[k] - base[k]).to_numpy()
                lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
                row[f"Δ{k}"] = f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
        table.append(row)
    timing = {m: json.loads((CACHE / f"chunks_{m}_{TAG}_timing.json").read_text()) for m in ("window", "section")
              if (CACHE / f"chunks_{m}_{TAG}_timing.json").exists()}
    extra = json.loads((OUT / "qdrant_timing.json").read_text()) if (OUT / "qdrant_timing.json").exists() else {}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rankings.json").write_text(json.dumps(rankings, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "chunking.json").write_text(json.dumps({"table": table, "timing": timing, "qdrant": extra},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")
    from eval_tracking import log_eval

    log_eval("eval_chunking", {"table": table, "timing": timing, "qdrant": extra}, None, [OUT / "chunking.json"])
    md = ["# Chia đoạn job cho Qdrant — tìm job từ CV (nhãn fit thật)\n",
          f"{len(cv_ids)} CV, {len(labels)} nhãn, corpus {len(jobs)} job (tập con của baseline embedding). bge-m3. "
          "Điểm job = đoạn cao nhất. Job chưa nhãn = không phù hợp (judged@10 < 1 -> xem cột c_* condensed). "
          "Δ so với whole, CI 95% bootstrap ghép cặp theo CV.\n",
          pd.DataFrame(table).to_markdown(index=False), ""]
    for m, t in timing.items():
        md.append(f"- {m}: {t['n_chunks']} đoạn ({t['n_chunks'] / t['n_jobs']:.1f}/job), nhúng dense+sparse "
                  f"{t['encode_s']:.0f} s ({1000 * t['encode_s'] / t['n_jobs']:.0f} ms/job).")
    if extra:
        md.append(f"- Qdrant: {json.dumps(extra, ensure_ascii=False)}")
    (OUT / "chunking.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    if a.write_supplement:
        from agent.Eval.tune_cv2job_weights import write_supplement

        byid = {j["job_id"]: {**j, "company": "", "experience": ""} for j in jobs}
        # "sparse" (chỉ nhánh sparse) là đối chiếu, không phải ứng viên -> không đưa vào trang gán nhãn (bớt 129 cặp)
        runs = [{"cv_id": c, "jobs": [byid[j] for j in r[c]]} for name, r in rankings.items() if name != "sparse"
                for c in cv_ids]
        if any((r["cv_id"], j["job_id"]) not in labels for r in runs for j in r["jobs"]):
            write_supplement(runs, labels, cvs, 10, OUT, 11)


def qdrant_check(enc, jobs, cv_ids, qd, qs, labels, rankings) -> List[Dict]:
    """Nạp section vào Qdrant (job_chunks_eval) rồi tìm lại bằng search_jobs; kết quả phải khớp offline."""
    from qdrant_jobs import client, ingest, search_jobs

    coll = "job_chunks_eval"
    qc = client()
    timing = {}
    if not qc.collection_exists(coll) or qc.count(coll).count < len(jobs):  # < 1 đoạn/job = lần nạp trước bị ngắt
        import agent.nodes  # noqa: F401
        from qdrant_jobs import _jobs_from_db

        full = _jobs_from_db([j["job_id"] for j in jobs])  # metadata đủ cột (company, location, source, ...)
        st = ingest(full, coll, "section", recreate=True, encoder=enc)
        timing["ingest"] = {k: round(v, 1) if isinstance(v, float) else v for k, v in st.items()}
    timing["points"] = qc.count(coll).count
    rows = []
    for name, w in (("qdrant section", 1.0), ("qdrant section+sparse", DENSE_W)):
        lat = []
        for i, c in enumerate(cv_ids):
            t = time.perf_counter()
            res = search_jobs(qd[i], qs[i], k=10, dense_w=w, collection=coll, qc=qc)
            lat.append(time.perf_counter() - t)
            top = [r["job_id"] for r in res]
            rankings.setdefault(name, {})[c] = top
            gains = {jid: g for (cid, jid), g in labels.items() if cid == c}
            rows.append({"config": name, "cv_id": c, **eb.metrics(top, gains), "c_ndcg@10": np.nan, "c_p@5": np.nan})
        timing[f"{name} p50_ms"] = round(1000 * float(np.median(lat)), 1)
        timing[f"{name} p95_ms"] = round(1000 * float(np.percentile(lat, 95)), 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "qdrant_timing.json").write_text(json.dumps(timing, ensure_ascii=False), encoding="utf-8")
    return rows


if __name__ == "__main__":
    main()
