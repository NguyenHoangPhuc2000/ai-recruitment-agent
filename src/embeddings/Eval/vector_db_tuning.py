"""
vector_db_tuning.py
--------------------
Hạng mục 3: tinh chỉnh truy vấn + lưu trữ Vector DB dựa trên Recall@K / MRR.

Mọi thí nghiệm chạy trên CÙNG bộ query/nhãn với embedding_benchmark.py và chia
JD làm 2 nửa: DEV (chọn tham số) và TEST (báo cáo số cuối) để tránh chọn
tham số rồi tự chấm điểm trên chính dữ liệu đã chọn.

THÍ NGHIỆM
  A. Biểu diễn CV         : cả CV vs chunk (điểm = max / mean-top2 các chunk)
  B. Hybrid dense + BM25  : weighted (quét alpha) và RRF (quét k)
  C. Rerank (tùy chọn)    : cross-encoder trên top-N      (--reranker BAAI/bge-reranker-v2-m3)
  D. ANN (tùy chọn)       : quét m / ef_construct / hnsw_ef của Qdrant SERVER so với brute-force
                            (--qdrant-url http://localhost:6333). Qdrant local mode
                            (path=./qdrant_local_db hoặc :memory:) KHÔNG dùng HNSW — nó quét
                            toàn bộ nên các tham số HNSW không có tác dụng ở chế độ đó.

CHẠY (từ src/embeddings/)
  python Eval/vector_db_tuning.py --model bge-m3 --jd-source pg
  python Eval/vector_db_tuning.py --model lsa-256 --jd-source csv --jd-csv jds.csv
  python Eval/vector_db_tuning.py --model bge-m3 --reranker BAAI/bge-reranker-v2-m3 --rerank-queries 100
  python Eval/vector_db_tuning.py --model bge-m3 --qdrant-url http://localhost:6333

ĐẦU RA (Eval/results/): vector_db_tuning.json, vector_db_tuning.md, vector_db_best_config.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
for p in (str(_HERE), str(_HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import embedding_benchmark as eb  # noqa: E402


# --------------------------------------------------------------------------
# 1. Điểm số các hướng truy xuất (dùng lại trong make_label_sheet.py)
# --------------------------------------------------------------------------
def agg_scores(S_chunk: np.ndarray, doc_idx: np.ndarray, n_docs: int, how: str) -> np.ndarray:
    """Gộp điểm chunk -> điểm CV. how: max | mean_top2."""
    if how == "max":
        return eb.doc_scores_from_matrix(S_chunk, doc_idx, n_docs)
    out = np.zeros((S_chunk.shape[0], n_docs), dtype=np.float32)
    starts = np.r_[0, np.flatnonzero(np.diff(doc_idx)) + 1, len(doc_idx)]
    for d in range(n_docs):
        seg = S_chunk[:, starts[d]:starts[d + 1]]
        if seg.shape[1] == 1:
            out[:, d] = seg[:, 0]
        else:
            top2 = -np.sort(-seg, axis=1)[:, :2]
            out[:, d] = top2.mean(axis=1)
    return out


class BM25Index:
    """BM25 trên corpus CV: fit một lần, chấm nhiều lần (dùng cả trong app qua cv_search.py)."""

    def __init__(self, cv_texts: Sequence[str], k1=1.5, b=0.75):
        from scipy.sparse import csr_matrix
        from sklearn.feature_extraction.text import CountVectorizer

        self.vec = CountVectorizer(stop_words="english", min_df=2, max_df=0.9, ngram_range=(1, 1))
        tf = self.vec.fit_transform(cv_texts).tocsr().astype(np.float32)
        n = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = dl.mean()
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avgdl)
        w = (tf.data * (k1 + 1) / denom) * idf[tf.col]
        self.W = csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)

    def score(self, query_texts: Sequence[str]) -> np.ndarray:
        Q = self.vec.transform(query_texts)
        Q.data = np.minimum(Q.data, 3).astype(np.float32)  # chặn từ lặp quá nhiều trong JD dài
        return np.asarray((Q @ self.W.T).todense(), dtype=np.float32)


def bm25_scores(cv_texts: Sequence[str], query_texts: Sequence[str], k1=1.5, b=0.75) -> np.ndarray:
    return BM25Index(cv_texts, k1, b).score(query_texts)


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
    return (x - lo) / (hi - lo + 1e-12)


def rrf(score_mats: List[np.ndarray], k: int, weights: Sequence[float] = None) -> np.ndarray:
    weights = weights or [1.0] * len(score_mats)
    out = np.zeros_like(score_mats[0])
    for w, S in zip(weights, score_mats):
        rank = np.argsort(np.argsort(-S, axis=1), axis=1) + 1
        out += w / (k + rank)
    return out


def _pool_scores(S: np.ndarray, pool: int, norm) -> np.ndarray:
    """Giữ top-`pool` mỗi hàng của S, chuẩn hóa bằng `norm(điểm trong pool)`, ngoài pool = 0."""
    idx = np.argpartition(-S, pool - 1, axis=1)[:, :pool]
    out = np.zeros_like(S, dtype=np.float32)
    np.put_along_axis(out, idx, norm(np.take_along_axis(S, idx, axis=1)).astype(np.float32), axis=1)
    return out


def _semantic_inv(cos: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + (1.0 - cos))


def _semantic_minmax(cos: np.ndarray) -> np.ndarray:
    dist = 1.0 - cos
    hi, lo = dist.max(axis=1, keepdims=True), dist.min(axis=1, keepdims=True)
    return (hi - dist) / (hi - lo + 1e-4)


def _keyword_norm(raw: np.ndarray) -> np.ndarray:
    raw = np.maximum(raw, 0.0)
    return raw / (raw.max(axis=1, keepdims=True) + 1e-4)


def app_weighted_scores(S_dense: np.ndarray, S_kw: np.ndarray, sw: float, kw: float, pool: int,
                        semantic_norm: str = "inv") -> np.ndarray:
    """Mô phỏng công thức weighted_hybrid_search_top_k() trong search.py:
        semantic: semantic_norm="inv"    -> 1/(1+distance)   (công thức CŨ)
                  semantic_norm="minmax" -> min-max distance trong pool (công thức MỚI)
                  distance = 1 - cosine, chỉ cho top-`pool` theo semantic (còn lại = 0)
        keyword  = score / (max score trong top-`pool` theo keyword + 1e-4)    (còn lại = 0)
        điểm     = sw * semantic + kw * keyword
    Lưu ý: keyword ở đây là BM25 của benchmark, không phải ts_rank_cd của Postgres -> chỉ xấp xỉ."""
    pool = min(pool, S_dense.shape[1])
    sem = _semantic_minmax if semantic_norm == "minmax" else _semantic_inv
    return sw * _pool_scores(S_dense, pool, sem) + kw * _pool_scores(S_kw, pool, _keyword_norm)


def load_cross_encoder(name: str, device: str):
    import gc

    gc.collect()  # dọn bi-encoder (~2 GB với bge-m3) trước khi nạp cross-encoder, tránh hết RAM
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name, device=device, max_length=512)


def rerank_scores(ce, query_texts: Sequence[str], cv_texts: Sequence[str], base: np.ndarray,
                  top_n: int, batch_size: int) -> np.ndarray:
    """Chấm lại top-`top_n` của từng hàng `base` bằng cross-encoder; CV ngoài top-N = -1e9."""
    out = np.full((len(query_texts), base.shape[1]), -1e9, dtype=np.float32)
    for r, q in enumerate(query_texts):
        if r % 5 == 0:
            print(f"    rerank {r}/{len(query_texts)} ...", flush=True)
        top = eb.top_k(base[r], top_n)
        pairs = [(q[:2000], cv_texts[j][:2000]) for j in top]
        out[r, top] = ce.predict(pairs, batch_size=max(1, min(batch_size, 8)), show_progress_bar=False)
    return out


# --------------------------------------------------------------------------
# 2. Đánh giá dev/test
# --------------------------------------------------------------------------
def split_idx(n: int, seed: int):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    h = n // 2
    return np.sort(perm[:h]), np.sort(perm[h:])


@dataclass
class EvalCtx:
    dev: np.ndarray
    test: np.ndarray
    cv_ids: List[str]
    rel: List[set]
    ks: List[int]
    log: List[dict] = field(default_factory=list)

    def eval_on(self, S: np.ndarray, idx: np.ndarray) -> Dict:
        return eb.evaluate_scores(S[idx], self.cv_ids, [self.rel[i] for i in idx], self.ks)

    def sweep(self, name: str, candidates: List[tuple], margin: float = 0.01, skip: tuple = ()) -> dict:
        """candidates: [(config_dict, score_matrix)]. Ứng viên ĐẦU TIÊN là baseline: chỉ bị thay khi một
        ứng viên khác hơn MRR dev > margin (tránh chọn theo nhiễu). Báo cáo TEST của cấu hình được chọn.
        `skip`: các giá trị cấu hình (vd 'dense_only') vẫn được đo và ghi log để làm mốc so sánh nhưng
        KHÔNG được chọn."""
        best = None
        for cfg, S in candidates:
            d, t = self.eval_on(S, self.dev), self.eval_on(S, self.test)
            row = {"experiment": name, **cfg, "dev_mrr": d["mrr"], "dev_hit@10": d["hit@10"],
                   "test_mrr": t["mrr"], "test_hit@10": t["hit@10"], "test_ndcg@10": t["ndcg@10"],
                   **{f"test_recall@{k}": t[f"recall@{k}"] for k in self.ks},
                   **{f"test_recall@{k}_norm": t[f"recall@{k}_norm"] for k in self.ks}}
            self.log.append(row)
            if any(v in skip for v in cfg.values()):
                continue
            if best is None or d["mrr"] > best["dev_mrr"] + margin:
                best = {"dev_mrr": d["mrr"], "config": cfg, "scores": S, "row": row}
        return best


# --------------------------------------------------------------------------
# 3. Các thí nghiệm
# --------------------------------------------------------------------------
def exp_doc_repr(ctx: EvalCtx, corpora: Dict, Q: np.ndarray, n_docs: int) -> dict:
    """A. CV đầy đủ vs chunk (max / mean-top2)."""
    P_full, _ = corpora["full"]
    P_ch, di_ch = corpora["chunks"]
    S_ch = Q @ P_ch.T
    cands = [({"doc_repr": "full"}, Q @ P_full.T)]
    cands += [({"doc_repr": f"chunks-{how}"}, agg_scores(S_ch, di_ch, n_docs, how)) for how in ("max", "mean_top2")]
    best = ctx.sweep("A_doc_repr", cands)
    print(f"[A] chọn {best['config']}  test MRR={best['row']['test_mrr']:.4f}")
    return best


def exp_hybrid(ctx: EvalCtx, S_dense: np.ndarray, S_bm25: np.ndarray) -> dict:
    """B. Weighted (quét alpha trên điểm min-max) và RRF (quét k)."""
    cands = [({"hybrid": "dense_only"}, S_dense), ({"hybrid": "bm25_only"}, S_bm25)]
    Dn, Bn = minmax(S_dense), minmax(S_bm25)
    for a in list(np.round(np.arange(0.1, 1.0, 0.1), 1)) + [0.95]:
        cands.append(({"hybrid": f"weighted a={a}"}, a * Dn + (1 - a) * Bn))
    for k in (10, 30, 60):
        cands.append(({"hybrid": f"rrf k={k}"}, rrf([S_dense, S_bm25], k)))
    best = ctx.sweep("B_hybrid", cands, skip=("dense_only", "bm25_only"))
    print(f"[B] chọn {best['config']}  test MRR={best['row']['test_mrr']:.4f}")
    return best


def exp_app_formula(ctx: EvalCtx, S_dense: np.ndarray, S_bm25: np.ndarray) -> None:
    """B2. Công thức hybrid đang dùng trong search.py (cũ 1/(1+d) vs mới min-max)."""
    cands = [({"hybrid": "dense_only"}, S_dense)]
    for norm, label in (("inv", "CU 1/(1+d)"), ("minmax", "MOI minmax")):
        for sw, pool in itertools.product((0.8, 0.9, 0.95), (50, 100)):
            cands.append(({"hybrid": f"app {label} sw={sw} pool={pool}"},
                          app_weighted_scores(S_dense, S_bm25, sw, round(1 - sw, 2), pool, norm)))
    n_log = len(ctx.log)
    ctx.sweep("B2_app_formula", cands)
    print("[B2] công thức app (cũ vs mới), test MRR:")
    for r in ctx.log[n_log:]:
        print(f"     {r['hybrid']:<36} dev={r['dev_mrr']:.4f}  test={r['test_mrr']:.4f}  hit@10={r['test_hit@10']:.3f}")


def exp_rerank(ctx: EvalCtx, args, cv: pd.DataFrame, jd: pd.DataFrame, S_best: np.ndarray) -> dict:
    """C. Cross-encoder chấm lại top-N của cấu hình hybrid tốt nhất, trên `--rerank-queries` JD test."""
    ce = load_cross_encoder(args.reranker, args.device)
    sub = ctx.test[: args.rerank_queries]
    S_rr = rerank_scores(ce, jd["text"].iloc[sub].tolist(), cv["Resume_str"].tolist(), S_best[sub],
                         args.rerank_top, args.batch_size)
    before = ctx.eval_on(S_best, sub)
    after = eb.evaluate_scores(S_rr, ctx.cv_ids, [ctx.rel[i] for i in sub], ctx.ks)
    row = {"experiment": "C_rerank", "reranker": args.reranker, "top_n": args.rerank_top,
           "n_queries": len(sub), "mrr_before": before["mrr"], "mrr_after": after["mrr"],
           "hit@10_before": before["hit@10"], "hit@10_after": after["hit@10"]}
    ctx.log.append(row)
    print(f"[C] rerank MRR {before['mrr']:.4f} -> {after['mrr']:.4f}")
    return row


# --------------------------------------------------------------------------
# 4. D. ANN với Qdrant server
# --------------------------------------------------------------------------
def _build_hnsw_collection(client, models, coll: str, P: np.ndarray, doc_idx: np.ndarray, m: int, efc: int) -> float:
    """Tạo collection HNSW, upsert P, chờ index xong. Trả số giây upsert."""
    if client.collection_exists(coll):
        client.delete_collection(coll)
    client.create_collection(
        coll, vectors_config=models.VectorParams(size=P.shape[1], distance=models.Distance.COSINE),
        hnsw_config=models.HnswConfigDiff(m=m, ef_construct=efc, full_scan_threshold=10),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1000))  # ép Qdrant lập HNSW thật
    t0 = time.perf_counter()
    for s in range(0, len(P), 512):
        client.upsert(coll, points=[models.PointStruct(id=int(i), vector=P[i].tolist(), payload={"doc": int(doc_idx[i])})
                                    for i in range(s, min(s + 512, len(P)))])
    build_s = time.perf_counter() - t0
    # chờ index xong để đo đúng
    for _ in range(300):
        info = client.get_collection(coll)
        if info.status == models.CollectionStatus.GREEN and \
                (info.indexed_vectors_count or 0) >= 0.99 * (info.points_count or 1):
            break
        time.sleep(1)
    print(f"    [{coll}] indexed {info.indexed_vectors_count}/{info.points_count} status={info.status}")
    return build_s


def ann_sweep(url: str, P: np.ndarray, doc_idx: np.ndarray, Q: np.ndarray, ctx: EvalCtx, idx: np.ndarray,
              ms, efcs, efs, topn: int) -> List[dict]:
    from qdrant_client import QdrantClient, models

    client = QdrantClient(url=url, timeout=120)
    kmax = max(ctx.ks)
    rel_sub = [ctx.rel[i] for i in idx]
    # top-kmax vector chính xác (brute-force) theo từng hàng của idx; so overlap ở mức vector/chunk, cùng đơn vị với hit của Qdrant
    exact_top = eb.top_k(Q[idx] @ P.T, kmax)
    rows = []
    for m, efc in itertools.product(ms, efcs):
        coll = f"cv_tune_m{m}_efc{efc}"
        build_s = _build_hnsw_collection(client, models, coll, P, doc_idx, m, efc)
        for ef in efs:
            lat, ann_ids = [], []
            S_ann = np.full((len(idx), len(ctx.cv_ids)), -1.0, dtype=np.float32)
            for r, qi in enumerate(idx):
                t1 = time.perf_counter()
                hits = client.query_points(coll, query=Q[qi].tolist(), limit=topn,
                                           search_params=models.SearchParams(hnsw_ef=ef, exact=False)).points
                lat.append(1000 * (time.perf_counter() - t1))
                ann_ids.append({int(h.id) for h in hits})
                for h in hits:
                    d = h.payload["doc"]
                    S_ann[r, d] = max(S_ann[r, d], h.score)
            m_ann = eb.evaluate_scores(S_ann, ctx.cv_ids, rel_sub, ctx.ks)
            overlap = np.mean([len(ann_ids[r] & set(exact_top[r].tolist())) / kmax for r in range(len(idx))])
            rows.append({"experiment": "ann", "m": m, "ef_construct": efc, "hnsw_ef": ef,
                         "build_s": round(build_s, 1), "p50_ms": round(float(np.percentile(lat, 50)), 1),
                         "p95_ms": round(float(np.percentile(lat, 95)), 1),
                         f"overlap@{kmax}_vs_exact": round(float(overlap), 4),
                         "mrr": m_ann["mrr"], "hit@10": m_ann["hit@10"]})
            print(f"    m={m:<3} efc={efc:<4} ef={ef:<4} overlap@{kmax}={overlap:.3f} "
                  f"MRR={m_ann['mrr']:.4f} p50={rows[-1]['p50_ms']}ms")
        client.delete_collection(coll)
    ctx.log.extend(rows)
    return rows


def pick_hnsw(ann_rows: List[dict], kmax: int) -> dict:
    """Cấu hình nhanh nhất (p50) có overlap >= 0.98; nếu không có thì lấy overlap cao nhất."""
    ov = f"overlap@{kmax}_vs_exact"
    ok = [r for r in ann_rows if r[ov] >= 0.98]
    pick = min(ok, key=lambda r: r["p50_ms"]) if ok else max(ann_rows, key=lambda r: r[ov])
    return {k: pick[k] for k in ("m", "ef_construct", "hnsw_ef", "p50_ms", ov)}


# --------------------------------------------------------------------------
# 5. Xuất
# --------------------------------------------------------------------------
def write_report(out: Path, args, ctx: EvalCtx, n_docs: int, best_cfg: dict,
                 rerank_row: Optional[dict], ann_rows: List[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    eb.write_json(out / "vector_db_tuning.json", ctx.log, default=float)
    eb.write_json(out / "vector_db_best_config.auto.json", best_cfg)

    df = pd.DataFrame(ctx.log)
    cols = ["experiment", "doc_repr", "hybrid", "dev_mrr", "test_mrr", "test_hit@10", "test_ndcg@10"] + \
           [f"test_recall@{k}" for k in ctx.ks]
    md = ["# Vector DB tuning\n",
          f"Model: `{args.model}` | JD dev/test: {len(ctx.dev)}/{len(ctx.test)} | CV: {n_docs}\n"]
    for exp in ("A_doc_repr", "B_hybrid", "B2_app_formula"):
        sub = df[df["experiment"] == exp].dropna(axis=1, how="all")
        md.append(f"\n## {exp}\n\n" + sub[[c for c in cols if c in sub.columns]].round(4).to_markdown(index=False))
    if rerank_row:
        md.append("\n\n## C_rerank\n\n" + pd.DataFrame([rerank_row]).round(4).to_markdown(index=False))
    if ann_rows:
        md.append("\n\n## D_ann\n\n" + pd.DataFrame(ann_rows).round(4).to_markdown(index=False))
    md.append("\n\n## Cấu hình đề xuất\n\n```json\n" + json.dumps(best_cfg, ensure_ascii=False, indent=2) + "\n```\n")
    (out / "vector_db_tuning.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nĐã lưu vào {out}: vector_db_tuning.{{json,md}}, vector_db_best_config.auto.json")
    print(json.dumps(best_cfg, ensure_ascii=False, indent=2))


# --------------------------------------------------------------------------
# 6. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Tối ưu truy vấn/lưu trữ vector theo Recall@K & MRR")
    ap.add_argument("--model", default="bge-m3", choices=list(eb.MODEL_REGISTRY))
    ap.add_argument("--max-cvs", type=int, default=None)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10, 20, 50])
    ap.add_argument("--reranker", default=None, help="vd BAAI/bge-reranker-v2-m3")
    ap.add_argument("--rerank-top", type=int, default=50)
    ap.add_argument("--rerank-queries", type=int, default=100, help="Số query dùng cho rerank (chậm trên CPU)")
    ap.add_argument("--qdrant-url", default=None)
    ap.add_argument("--ann-m", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--ann-efc", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--ann-ef", type=int, nargs="+", default=[50, 100, 200, 400])  # limit=50 nên ef < 50 bị Qdrant nâng lên 50
    ap.add_argument("--out-dir", default=str(eb.DEFAULT_OUT_DIR))
    args = eb.parse_common_args(eb.add_common_args(ap))

    cv, jd, rel = eb.load_dataset(args, args.max_cvs)
    n_docs = len(cv)
    dev, test = split_idx(len(jd), args.seed)
    ctx = EvalCtx(dev, test, cv["ID"].tolist(), rel, args.ks)
    print(f"CV={n_docs} JD={len(jd)} (dev={len(dev)}, test={len(test)})  model={args.model}")

    corpora, Q, _, _ = eb.encode_all(args, args.model, cv, jd, ("full", "chunks"))
    bestA = exp_doc_repr(ctx, corpora, Q, n_docs)
    S_dense = bestA["scores"]
    S_bm25 = bm25_scores(cv["Resume_str"].tolist(), jd["text"].tolist())
    bestB = exp_hybrid(ctx, S_dense, S_bm25)
    exp_app_formula(ctx, S_dense, S_bm25)

    rerank_row = exp_rerank(ctx, args, cv, jd, bestB["scores"]) if args.reranker else None

    ann_rows = []
    if args.qdrant_url:
        P, doc_idx = corpora["chunks" if "chunks" in bestA["config"]["doc_repr"] else "full"]
        ann_rows = ann_sweep(args.qdrant_url, P, doc_idx, Q, ctx, test,
                             args.ann_m, args.ann_efc, args.ann_ef, topn=max(args.ks))
    else:
        print("[D] bỏ qua ANN (không có --qdrant-url). Qdrant local mode không dùng HNSW nên không có gì để tune.")

    best_cfg = {"model": args.model, "doc_repr": bestA["config"]["doc_repr"], "hybrid": bestB["config"]["hybrid"],
                "chunk_words": args.chunk_words, "chunk_stride": args.chunk_stride,
                "test_metrics": {k: float(v) for k, v in bestB["row"].items() if k.startswith("test_")},
                "note": "Chọn theo MRR trên DEV, số ở test_* là held-out. Nhãn là weak label theo ngành."}
    if ann_rows:
        best_cfg["hnsw"] = pick_hnsw(ann_rows, max(args.ks))
    write_report(Path(args.out_dir), args, ctx, n_docs, best_cfg, rerank_row, ann_rows)


if __name__ == "__main__":
    main()
