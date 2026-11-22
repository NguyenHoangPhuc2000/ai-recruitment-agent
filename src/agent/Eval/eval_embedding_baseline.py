"""
eval_embedding_baseline.py
---------------------------
Baseline đề bài "Qwen Embedding" so với bge-m3 (model của hệ thống) cho bước tìm job CV -> Job, chấm bằng NHÃN FIT
THẬT (labeling_cv2job: 20 CV, nhãn 0/1/2).

Không nhúng lại cả 95k job: corpus con = mọi job đã có nhãn + N job ngẫu nhiên làm nhiễu (seed cố định). HAI model nhúng
CÙNG văn bản job ("title. description", cắt 1024 token) trên GPU -> khác nhau chỉ ở model. Truy vấn = text CV thô
2000 ký tự (agent/job_nodes.build_job_query), mỗi model theo cách khuyến nghị:
  bge-m3        : tiền tố EMBEDDING_INSTRUCTION của hệ thống
  Qwen3-Emb-0.6B: "Instruct: <nhiệm vụ>\\nQuery:<CV>" (model card), văn bản job không tiền tố
Chỉ nhánh dense (cosine) — đúng phần đề bài so sánh; hệ thống thật còn nhánh keyword + rerank.
Thêm 1 dòng đối chiếu "bge-m3 (vector DB)": vector đang dùng thật (văn bản ghép kèm lương / địa điểm, encode CPU).

Thiên lệch pooling: nhãn gom từ top-K của các cấu hình dùng bge-m3 -> job Qwen tìm ra mà chưa nhãn bị tính "không phù
hợp". Báo judged@K; --write-supplement xuất trang gán nhãn bổ sung cho cặp chưa nhãn trong top-K của mọi model.

CHẠY (từ src/, cần Postgres; GPU khuyến nghị — script tạm dỡ model Ollama khỏi VRAM):
  python -m agent.Eval.eval_embedding_baseline --n-distract 10000
  python -m agent.Eval.eval_embedding_baseline --write-supplement      # sau khi đã chạy, tạo trang gán nhãn
ĐẦU RA: agent/Eval/results/labeling_cv2job/embedding_baseline/{baseline.md, baseline.json, rankings.json}
Cache vector (lớn, không commit): data/cache/emb_baseline/

Embedding API thương mại (đề: "OpenAI Embedding — chỉ benchmark"; hệ thống chạy local, không gọi API):
  openai-3-small : text-embedding-3-small, chạy KHI có OPENAI_API_KEY (~8M token ≈ 0,16 USD)
  gemini-emb-001 : gemini-embedding-001 (3072 chiều), chạy KHI có GEMINI_API_KEY; job taskType RETRIEVAL_DOCUMENT,
                   CV RETRIEVAL_QUERY (cách khuyến nghị của API)
Không có key -> bỏ qua. Cùng văn bản job / CV, cắt 1024 token (đếm bằng tiktoken cl100k — xấp xỉ cho Gemini).
Gửi ~10,5k JD công khai + 20 CV Resume.csv (dataset công khai). Tiến độ lưu dần ({model}_{tag}_partial.npz) -> lỗi
quota giữa chừng chạy lại tiếp được.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.Eval.eval_search_speed import LABEL_FILES
from agent.Eval.tune_cv2job_weights import LAB, _HERE, read_labels
from agent.job_nodes import build_job_query

OUT = LAB / "embedding_baseline"
CACHE = _HERE.parents[2] / "data" / "cache" / "emb_baseline"
MAX_TOKENS = 1024
KS = (5, 10)
QWEN_TASK = "Given a candidate's CV, retrieve job postings that fit the candidate"
MODELS = {
    "bge-m3": {"hf": "BAAI/bge-m3", "query": None, "batch": 8},  # None = tiền tố hệ thống (settings.embedding_instruction)
    # batch 4: batch 8 x 1024 token đỉnh 3,6 GB VRAM -> tràn sang RAM chung, 28 s/batch (GPU 4 GB); batch 4: 2,4 GB
    "qwen3-emb-0.6b": {"hf": "Qwen/Qwen3-Embedding-0.6B", "query": f"Instruct: {QWEN_TASK}\nQuery:", "batch": 4},
    "openai-3-small": {"api": "openai", "model": "text-embedding-3-small", "key": "OPENAI_API_KEY", "batch": 128},
    "gemini-emb-001": {"api": "gemini", "model": "gemini-embedding-001", "key": "GEMINI_API_KEY", "batch": 20},  # gói free: ~30k token/phút
}


def _api_batch(cfg: Dict, texts: List[str], task: str) -> List[List[float]]:
    import os

    import requests

    key = os.environ[cfg["key"]]
    if cfg["api"] == "openai":
        url, headers = "https://api.openai.com/v1/embeddings", {"Authorization": f"Bearer {key}"}
        body = {"model": cfg["model"], "input": texts}
    else:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg['model']}:batchEmbedContents"
        headers = {"x-goog-api-key": key}
        body = {"requests": [{"model": f"models/{cfg['model']}", "content": {"parts": [{"text": t}]}, "taskType": task}
                             for t in texts]}
    for attempt in range(8):
        r = requests.post(url, headers=headers, json=body, timeout=120)
        if r.status_code not in (429, 500, 503) or "insufficient_quota" in r.text:  # hết credit: thử lại vô ích
            break
        wait = min(60, 2 ** attempt * 2)
        print(f"  [{cfg['api']}] {r.status_code}, chờ {wait}s", flush=True)
        time.sleep(wait)
    r.raise_for_status()
    js = r.json()
    if cfg["api"] == "openai":
        return [d["embedding"] for d in sorted(js["data"], key=lambda d: d["index"])]
    return [e["values"] for e in js["embeddings"]]


def _embed_api(cfg: Dict, texts: List[str], task: str, ckpt: Path) -> np.ndarray:
    import tiktoken

    tok = tiktoken.get_encoding("cl100k_base")
    texts = [tok.decode(tok.encode(t)[:MAX_TOKENS]) or " " for t in texts]
    out = list(np.load(ckpt)["v"]) if ckpt.exists() else []
    for n, i in enumerate(range(len(out), len(texts), cfg["batch"])):
        out += _api_batch(cfg, texts[i:i + cfg["batch"]], task)
        if n % 10 == 9:
            np.savez(ckpt, v=np.asarray(out, dtype=np.float32))
        print(f"  [{cfg['api']}] {min(i + cfg['batch'], len(texts))}/{len(texts)}", flush=True)
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)




def load_labels() -> Dict[tuple, int]:
    labels = {}
    # + nhãn bổ sung cho cặp chưa nhãn trong top-10 (trang --write-supplement), vd fit_labels_supplement4.csv
    for f in [*LABEL_FILES, *sorted(OUT.glob("fit_labels_supplement*.csv"))]:
        if f.exists():
            labels.update(read_labels(f))
    return labels


def corpus(labels: Dict[tuple, int], n_distract: int, seed: int) -> List[Dict]:
    """Job có nhãn + n_distract job ngẫu nhiên (cố định theo seed), kèm vector bge-m3 đang lưu trong DB."""
    path = CACHE / f"corpus_{n_distract}_{seed}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from db import get_db_connection

    labeled = sorted({jid for _, jid in labels})
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT setseed(%s);", (seed / 1000,))
            cur.execute("SELECT job_id FROM job_postings WHERE embedding IS NOT NULL AND NOT (job_id = ANY(%s)) "
                        "ORDER BY random() LIMIT %s;", (labeled, n_distract))
            ids = labeled + [r[0] for r in cur.fetchall()]
            cur.execute("SELECT job_id, title, description, embedding::text FROM job_postings WHERE job_id = ANY(%s);",
                        (ids,))
            rows = {r[0]: {"job_id": r[0], "title": r[1] or "", "description": r[2] or "", "db_vec": r[3]}
                    for r in cur.fetchall()}
    finally:
        conn.close()
    jobs = [rows[i] for i in ids if i in rows]
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
    return jobs


def unload_ollama() -> None:
    """Dỡ model Ollama khỏi VRAM (GPU 4 GB không đủ cho cả LLM lẫn model nhúng)."""
    import requests

    try:
        for m in requests.get("http://localhost:11434/api/ps", timeout=5).json().get("models", []):
            requests.post("http://localhost:11434/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=30)
    except Exception:
        pass


def embed(name: str, texts: List[str], queries: List[str], tag: str) -> tuple:
    """(vector job, vector CV) đã chuẩn hoá; cache theo model + tag corpus."""
    path = CACHE / f"{name}_{tag}.npz"
    if path.exists():
        z = np.load(path)
        return z["docs"], z["queries"]
    cfg = MODELS[name]
    if "api" in cfg:
        import os

        if not os.getenv(cfg["key"]):
            print(f"[{name}] bỏ qua: chưa đặt {cfg['key']}", flush=True)
            return None
        ckpt = CACHE / f"{name}_{tag}_partial.npz"
        t = time.perf_counter()
        docs = _embed_api(cfg, texts, "RETRIEVAL_DOCUMENT", ckpt)
        t_docs = time.perf_counter() - t
        t = time.perf_counter()
        qs = _embed_api(cfg, queries, "RETRIEVAL_QUERY", CACHE / f"{name}_{tag}_partial_q.npz")
        t_q = time.perf_counter() - t
        np.savez(path, docs=docs, queries=qs)
        for f in (ckpt, CACHE / f"{name}_{tag}_partial_q.npz"):
            f.unlink(missing_ok=True)
        (CACHE / f"{name}_{tag}_timing.json").write_text(json.dumps(
            {"n_docs": len(texts), "docs_s": t_docs, "n_queries": len(queries), "queries_s": t_q, "device": "api"}))
        return docs, qs
    import torch
    from sentence_transformers import SentenceTransformer

    from config import settings

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kw = {"torch_dtype": torch.float16} if dev == "cuda" else {}
    model = SentenceTransformer(cfg["hf"], device=dev, model_kwargs=kw)
    model.max_seq_length = MAX_TOKENS
    t = time.perf_counter()
    docs = model.encode(texts, batch_size=cfg["batch"], normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
    t_docs = time.perf_counter() - t
    prefix = cfg["query"] if cfg["query"] is not None else settings.embedding_instruction
    t = time.perf_counter()
    qs = model.encode([prefix + q for q in queries], batch_size=4, normalize_embeddings=True, convert_to_numpy=True)
    t_q = time.perf_counter() - t
    print(f"[{name}] {len(texts)} job {t_docs:.0f}s ({1000 * t_docs / len(texts):.0f} ms/job), "
          f"{len(queries)} CV {t_q:.1f}s, device {dev}", flush=True)
    np.savez(path, docs=docs.astype(np.float32), queries=qs.astype(np.float32))
    (CACHE / f"{name}_{tag}_timing.json").write_text(json.dumps(
        {"n_docs": len(texts), "docs_s": t_docs, "n_queries": len(queries), "queries_s": t_q, "device": dev}))
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return docs.astype(np.float32), qs.astype(np.float32)


def metrics(ranked: List[str], gains: Dict[str, int]) -> Dict[str, float]:
    out = {}
    for thr, sfx in ((1, ""), (2, "_strict")):
        first = next((i for i, j in enumerate(ranked[:10]) if gains.get(j, 0) >= thr), None)
        out[f"mrr@10{sfx}"] = 1 / (first + 1) if first is not None else 0.0
        for k in KS:
            out[f"p@{k}{sfx}"] = sum(gains.get(j, 0) >= thr for j in ranked[:k]) / k
    ideal = sorted((2 ** g - 1 for g in gains.values()), reverse=True)
    for k in KS:
        dcg = sum((2 ** gains.get(j, 0) - 1) / np.log2(i + 2) for i, j in enumerate(ranked[:k]))
        idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal[:k]))
        out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
        out[f"judged@{k}"] = sum(j in gains for j in ranked[:k]) / k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-distract", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--write-supplement", action="store_true")
    a = ap.parse_args()

    labels = load_labels()
    cv_ids = sorted({c for c, _ in labels})
    cvs = {c["cv_id"]: c for c in map(json.loads, (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8"))
           if c["cv_id"] in cv_ids}
    cv_ids = [c for c in cv_ids if c in cvs]
    jobs = corpus(labels, a.n_distract, a.seed)
    ids = [j["job_id"] for j in jobs]
    tag = f"{a.n_distract}_{a.seed}"
    print(f"{len(cv_ids)} CV, {len(labels)} nhãn, corpus {len(jobs)} job "
          f"({len({j for _, j in labels} & set(ids))} có nhãn)", flush=True)

    texts = [f"{j['title']}. {j['description']}" for j in jobs]
    queries = [build_job_query(cvs[c]["parsed"], cvs[c]["text"]) for c in cv_ids]
    vecs = {}
    if any(not (CACHE / f"{m}_{tag}.npz").exists() for m, c in MODELS.items() if "hf" in c):
        unload_ollama()
    for m in MODELS:
        try:
            v = embed(m, texts, queries, tag)
        except Exception as e:  # API lỗi (hết credit, quota) -> bỏ model đó, vẫn chấm các model còn lại
            if "api" not in MODELS[m]:
                raise
            print(f"[{m}] bỏ qua: {type(e).__name__}: {str(e)[:200]}", flush=True)
            v = None
        if v is not None:  # openai-3-small khi chưa có OPENAI_API_KEY
            vecs[m] = v
    # đối chiếu: vector DB đang dùng thật + query encode như search.py (bge-m3 CPU, tiền tố hệ thống)
    from embedding import encode_query

    db_docs = np.array([json.loads(j["db_vec"]) for j in jobs], dtype=np.float32)
    db_q = np.array([encode_query(q) for q in queries], dtype=np.float32)
    vecs["bge-m3 (vector DB)"] = (db_docs, db_q)

    rankings, rows = {}, []
    for m, (D, Q) in vecs.items():
        sims = Q @ D.T
        for qi, c in enumerate(cv_ids):
            order = [ids[i] for i in np.argsort(-sims[qi])]
            top = order[:10]
            rankings.setdefault(m, {})[c] = top
            gains = {jid: g for (cid, jid), g in labels.items() if cid == c}
            # condensed list (Sakai 2007): bỏ job chưa nhãn rồi mới chấm -> không phạt model vì thiên lệch pooling
            cond = metrics([j for j in order if j in gains][:10], gains)
            rows.append({"model": m, "cv_id": c, **metrics(top, gains),
                         **{f"c_{k}": cond[k] for k in ("ndcg@10", "p@5", "mrr@10")}})

    import pandas as pd

    df = pd.DataFrame(rows)
    base = df[df.model == "bge-m3"].set_index("cv_id").loc[cv_ids]
    rng = np.random.RandomState(42)
    idx = rng.randint(0, len(cv_ids), size=(a.bootstrap, len(cv_ids)))
    cols = ["ndcg@5", "ndcg@10", "p@5", "p@10", "mrr@10", "p@5_strict", "judged@5", "judged@10",
            "c_ndcg@10", "c_p@5", "c_mrr@10"]
    table = []
    for m in vecs:
        g = df[df.model == m].set_index("cv_id").loc[cv_ids]
        row = {"model": m, **{k: round(float(g[k].mean()), 3) for k in cols}}
        if m != "bge-m3":
            for k in ("ndcg@10", "p@5", "mrr@10", "c_ndcg@10", "c_p@5"):
                d = (g[k] - base[k]).to_numpy()
                lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
                row[f"Δ{k}"] = f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
        table.append(row)
    timing = {m: json.loads((CACHE / f"{m}_{tag}_timing.json").read_text()) for m in MODELS
              if (CACHE / f"{m}_{tag}_timing.json").exists()}
    overlap = {k: round(float(np.mean([len(set(rankings["bge-m3"][c][:k]) & set(rankings["qwen3-emb-0.6b"][c][:k])) / k
                                       for c in cv_ids])), 3) for k in KS}

    # corpus khác mặc định (vd --n-distract 200 cho API có quota thấp) -> thư mục con, không ghi đè kết quả 10k
    out = OUT if a.n_distract == 10000 else OUT / f"distract_{a.n_distract}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rankings.json").write_text(json.dumps(rankings, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "baseline.json").write_text(json.dumps({"n_cv": len(cv_ids), "n_labels": len(labels), "n_corpus": len(jobs),
                                                   "n_distract": a.n_distract, "seed": a.seed, "table": table,
                                                   "timing": timing, "top_overlap": overlap},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")
    from eval_tracking import log_eval

    log_eval("eval_embedding_baseline", {"table": table, "timing": timing, "top_overlap": overlap}, vars(a),
             [out / "baseline.json"])
    md = [f"# Baseline Qwen Embedding vs bge-m3 — tìm job từ CV (dense, nhãn fit thật)\n",
          f"{len(cv_ids)} CV, {len(labels)} nhãn 0/1/2. Corpus {len(jobs)} job = job đã nhãn + {a.n_distract} job ngẫu "
          f"nhiên (seed {a.seed}). Cùng văn bản job, cắt {MAX_TOKENS} token. p/mrr: nhãn ≥ 1; _strict: nhãn 2; "
          "nDCG gain 2^nhãn − 1. Job chưa nhãn = không phù hợp. c_*: condensed list (bỏ job chưa nhãn rồi chấm, "
          "Sakai 2007) — không phạt model vì nhãn gom từ hệ thống bge-m3, nhưng chỉ xếp trên job đã nhãn. "
          "Δ so với bge-m3, CI 95% bootstrap ghép cặp theo CV.\n",
          pd.DataFrame(table).to_markdown(index=False), "",
          f"Trùng top-5 / top-10 giữa bge-m3 và Qwen: {overlap[5]:.2f} / {overlap[10]:.2f}.", ""]
    for m, t in timing.items():
        md.append(f"- {m}: nhúng {t['n_docs']} job {t['docs_s']:.0f} s ({1000 * t['docs_s'] / t['n_docs']:.0f} ms/job), "
                  f"{t['n_queries']} CV {t['queries_s']:.1f} s, {t['device']}{' fp16' if t['device'] != 'api' else ''}.")
    for m, c in MODELS.items():
        if "api" in c and m not in vecs:
            md.append(f"- {m}: không chạy (thiếu {c['key']} hoặc API lỗi / hết quota — xem log). Hệ thống theo đề chạy local, không gọi API thương mại; "
                      "embedding API chỉ là baseline so sánh.")
    (out / "baseline.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    if a.write_supplement:
        from agent.Eval.tune_cv2job_weights import write_supplement

        byid = {j["job_id"]: {**j, "company": "", "experience": ""} for j in jobs}
        runs = [{"cv_id": c, "jobs": [byid[j] for j in r[c]]} for m, r in rankings.items() for c in cv_ids]
        if any((r["cv_id"], j["job_id"]) not in labels for r in runs for j in r["jobs"]):
            write_supplement(runs, labels, cvs, 10, out, a.seed)
        else:  # không ghi đè trang gán nhãn cũ bằng trang rỗng
            print("Mọi cặp trong top-10 đã có nhãn — giữ nguyên labeling_supplement.html")


if __name__ == "__main__":
    main()
