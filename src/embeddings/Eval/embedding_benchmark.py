"""
embedding_benchmark.py
-----------------------
Hạng mục 1 + 2: so sánh nhiều mô hình Embedding cho bài toán JD -> CV
(query = JD, corpus = CV) và đo Recall@K, MRR (kèm Hit@K, P@10, nDCG@10).

DỮ LIỆU
    Corpus : src/db/Resume/Resume.csv (2.483 CV, cột ID/Resume_str/Category)
    Query  : JD từ Postgres (job_postings) HOẶC file CSV (job_id,title,description)
    Nhãn   : WEAK LABEL — CV relevant với JD nếu Category của CV nằm trong tập
             ngành suy ra từ title JD (category_labels.py, khớp theo ranh giới từ).
             Đây KHÔNG phải nhãn fit thật; chỉ dùng so sánh TƯƠNG ĐỐI giữa các
             mô hình/cấu hình trên cùng bộ query. Xem ghi chú Recall bên dưới.

LƯU Ý VỀ RECALL@K
    Mỗi ngành có ~100 CV relevant, nên Recall@10 tối đa chỉ ~0.1 (kể cả
    hệ thống hoàn hảo). Báo cáo có thêm 2 cột:
        Recall@K_cap  = trần lý thuyết trung bình = mean(min(1, K/|relevant|))
        Recall@K_norm = Recall@K / Recall@K_cap  (0..1, dễ đọc hơn)
    Dùng MRR / Hit@K / nDCG@10 làm chỉ số chính để xếp hạng mô hình.

CÁCH CHẠY (từ src/embeddings/)
    python Eval/embedding_benchmark.py --models lsa-256 bge-m3 --jd-source csv --jd-csv jds.csv
    python Eval/embedding_benchmark.py --models bge-m3 bge-m3-instr multilingual-e5-large \
        --jd-source pg --max-jds-per-category 20 --device cpu
    python Eval/embedding_benchmark.py --list-models

    --doc-mode chunks : CV được cắt chunk, điểm CV = max điểm các chunk (xem --chunk-words)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_EMB_DIR = _HERE.parent
for p in (str(_HERE), str(_EMB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from category_labels import categories_for_title  # noqa: E402
from metrics import hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank  # noqa: E402

REPO_ROOT = _EMB_DIR.parent.parent
DEFAULT_CV_CSV = REPO_ROOT / "src" / "db" / "Resume" / "Resume.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "src" / "embeddings" / "Eval" / "results"
DEFAULT_CACHE_DIR = REPO_ROOT / "src" / "embeddings" / "Eval" / ".emb_cache"


# --------------------------------------------------------------------------
# 1. Registry mô hình
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    hf_id: str                 # id HuggingFace ("lsa" = baseline không cần tải model)
    query_prefix: str = ""
    passage_prefix: str = ""
    max_seq_length: int = 512
    note: str = ""


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "lsa-256": ModelSpec("lsa", note="TF-IDF + SVD 256 chiều — mốc so sánh không cần GPU/tải model"),
    "bge-m3": ModelSpec("BAAI/bge-m3", note="Đa ngôn ngữ, đang dùng trong dự án, không prefix"),
    "bge-m3-instr": ModelSpec(
        "BAAI/bge-m3",
        query_prefix="Represent this job description for retrieving matching resumes: ",
        note="bge-m3 + instruction đúng chiều JD->CV (prefix mặc định của dự án là chiều CV->job)",
    ),
    "multilingual-e5-large": ModelSpec(
        "intfloat/multilingual-e5-large", "query: ", "passage: ", note="Cần prefix query:/passage:"),
    "multilingual-e5-base": ModelSpec(
        "intfloat/multilingual-e5-base", "query: ", "passage: ", note="Bản nhẹ của e5-large"),
    "paraphrase-multilingual-MiniLM": ModelSpec(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", max_seq_length=128,
        note="Rất nhẹ; max_seq gốc 128 nên cắt CV mạnh"),
    "all-MiniLM-L6-v2": ModelSpec(
        "sentence-transformers/all-MiniLM-L6-v2", max_seq_length=256, note="Chỉ tiếng Anh, rất nhanh"),
    "bge-small-en": ModelSpec(
        "BAAI/bge-small-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
        note="Chỉ tiếng Anh, nhẹ"),
    "vietnamese-embedding": ModelSpec(
        "AITeamVN/Vietnamese_Embedding", note="Bản fine-tune bge-m3 cho tiếng Việt; chỉ có ý nghĩa nếu CV/JD tiếng Việt"),
}


# --------------------------------------------------------------------------
# 2. Encoder
# --------------------------------------------------------------------------
class Encoder:
    """encode_queries / encode_passages -> ndarray float32 đã L2-normalize."""

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...
    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...


def _l2(x: np.ndarray) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


class LsaEncoder(Encoder):
    """TF-IDF + TruncatedSVD, fit trên passages; queries transform bằng cùng vectorizer."""

    def __init__(self, dim: int = 256):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.9,
                                   ngram_range=(1, 2), max_features=200_000)
        self.dim = dim
        self.svd_cls = TruncatedSVD
        self.svd = None

    def encode_passages(self, texts):
        # Lần gọi đầu: fit trên corpus này. Các lần sau (vd. chunk sau khi đã fit trên CV đầy đủ):
        # chỉ transform để query/passages luôn cùng một không gian.
        if self.svd is None:
            X = self.vec.fit_transform(texts)
            self.svd = self.svd_cls(n_components=min(self.dim, X.shape[1] - 1), random_state=42)
            return _l2(self.svd.fit_transform(X))
        return _l2(self.svd.transform(self.vec.transform(texts)))

    def encode_queries(self, texts):
        return _l2(self.svd.transform(self.vec.transform(texts)))


class STEncoder(Encoder):
    def __init__(self, spec: ModelSpec, device: str, batch_size: int):
        from sentence_transformers import SentenceTransformer  # import muộn: tránh ép cài khi chỉ chạy lsa

        self.spec = spec
        self.batch_size = batch_size
        self.model = SentenceTransformer(spec.hf_id, device=device)
        self.model.max_seq_length = spec.max_seq_length

    def _enc(self, texts, prefix):
        out = self.model.encode([prefix + t for t in texts], batch_size=self.batch_size,
                                normalize_embeddings=True, show_progress_bar=len(texts) > 200,
                                convert_to_numpy=True)
        return out.astype(np.float32)

    def encode_queries(self, texts):
        return self._enc(texts, self.spec.query_prefix)

    def encode_passages(self, texts):
        return self._enc(texts, self.spec.passage_prefix)


def build_encoder(name: str, device: str, batch_size: int) -> Encoder:
    spec = MODEL_REGISTRY[name]
    if spec.hf_id == "lsa":
        return LsaEncoder()
    return STEncoder(spec, device, batch_size)


# --------------------------------------------------------------------------
# 3. Dữ liệu
# --------------------------------------------------------------------------
def load_cvs(path: Path, max_cvs: Optional[int], seed: int) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    df = df.dropna(subset=["ID", "Resume_str", "Category"]).drop_duplicates("ID").reset_index(drop=True)
    df["ID"] = df["ID"].astype(str)
    if max_cvs and len(df) > max_cvs:
        df = (df.groupby("Category", group_keys=False)
                .apply(lambda g: g.sample(max(1, round(max_cvs * len(g) / len(df))), random_state=seed))
                .reset_index(drop=True))
    return df[["ID", "Resume_str", "Category"]]


def _load_jds_pg(limit: int) -> pd.DataFrame:
    import psycopg2

    from config import settings  # src/embeddings/config.py

    conn = psycopg2.connect(settings.database_url, connect_timeout=10)
    try:
        cur = conn.cursor()
        cur.execute("SELECT job_id, title, description FROM job_postings "
                    "WHERE title IS NOT NULL AND description IS NOT NULL ORDER BY md5(job_id) LIMIT %s;", (limit,))
        rows = cur.fetchall()
    finally:
        conn.close()
    return pd.DataFrame(rows, columns=["job_id", "title", "description"])


def load_jds(source: str, csv_path: Optional[Path], per_category: int, seed: int,
             pool: int = 30000) -> pd.DataFrame:
    """Lấy JD, gán nhãn weak, bỏ JD không gán được ngành, cân bằng tối đa
    `per_category` JD cho mỗi ngành (tránh IT áp đảo)."""
    raw = _load_jds_pg(pool) if source == "pg" else pd.read_csv(csv_path)
    raw = raw.dropna(subset=["title", "description"]).copy()
    raw["job_id"] = raw["job_id"].astype(str)
    raw["cats"] = raw["title"].map(categories_for_title)
    raw = raw[raw["cats"].map(len) > 0]
    rng = random.Random(seed)
    picked: List[int] = []
    taken: Dict[str, int] = {}
    idx = list(raw.index)
    rng.shuffle(idx)
    for i in idx:
        cats = raw.at[i, "cats"]
        if all(taken.get(c, 0) >= per_category for c in cats):
            continue
        picked.append(i)
        for c in cats:
            taken[c] = taken.get(c, 0) + 1
    out = raw.loc[picked].reset_index(drop=True)
    out["text"] = out["title"].str.strip() + "\n\n" + out["description"].str.strip()
    return out


def relevant_sets(jd: pd.DataFrame, cv: pd.DataFrame) -> List[set]:
    by_cat: Dict[str, set] = {}
    for cid, cat in zip(cv["ID"], cv["Category"]):
        by_cat.setdefault(cat, set()).add(cid)
    return [set().union(*(by_cat.get(c, set()) for c in cats)) for cats in jd["cats"]]


def load_dataset(args, max_cvs: Optional[int] = None):
    """CV + JD + tập relevant, đã bỏ JD không có CV relevant. Dùng chung cho mọi script Eval
    để cùng (seed, nguồn JD) luôn cho ra cùng bộ JD và cùng split dev/test."""
    cv = load_cvs(Path(args.cv_csv), max_cvs, args.seed)
    jd = load_jds(args.jd_source, Path(args.jd_csv) if args.jd_csv else None,
                  args.max_jds_per_category, args.seed)
    rel = relevant_sets(jd, cv)
    keep = [i for i, r in enumerate(rel) if r]
    return cv, jd.iloc[keep].reset_index(drop=True), [rel[i] for i in keep]


def chunk_words(text: str, size: int, stride: int) -> List[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    out = []
    for s in range(0, len(words), stride):
        out.append(" ".join(words[s:s + size]))
        if s + size >= len(words):
            break
    return out


# --------------------------------------------------------------------------
# 4. Embedding có cache
# --------------------------------------------------------------------------
def _key(*parts) -> str:
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _timed(fn, *a):
    t0 = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t0


def embed_corpus(encoder: Encoder, name: str, cv: pd.DataFrame, doc_mode: str, chunk_size: int,
                 stride: int, cache_dir: Path, use_cache: bool):
    """Trả (matrix [n_passages, d], doc_index [n_passages] -> vị trí CV)."""
    texts, doc_idx = [], []
    for i, t in enumerate(cv["Resume_str"]):
        parts = chunk_words(t, chunk_size, stride) if doc_mode == "chunks" else [t]
        texts.extend(parts)
        doc_idx.extend([i] * len(parts))
    doc_idx = np.asarray(doc_idx)
    spec = MODEL_REGISTRY[name]
    # LSA fit trên chính corpus nên luôn tính lại (nhanh, và query cần vectorizer đã fit)
    if not use_cache or spec.hf_id == "lsa":
        return encoder.encode_passages(texts), doc_idx
    # Các biến thể chỉ khác query_prefix (vd bge-m3 và bge-m3-instr) encode CV giống hệt nhau -> dùng chung
    # một file cache, đặt theo tên model đầu tiên trong registry có cùng cấu hình passage.
    canon = next(k for k, v in MODEL_REGISTRY.items()
                 if (v.hf_id, v.passage_prefix, v.max_seq_length) == (spec.hf_id, spec.passage_prefix, spec.max_seq_length))
    fp = cache_dir / f"{canon}_{_key(spec.hf_id, spec.passage_prefix, spec.max_seq_length, doc_mode, chunk_size, stride, len(cv), cv['ID'].iloc[0], cv['ID'].iloc[-1])}.npy"
    if fp.exists():
        return np.load(fp), doc_idx
    mat = encoder.encode_passages(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(fp, mat)
    return mat, doc_idx


def embed_queries(encoder: Encoder, name: str, jd: pd.DataFrame, cache_dir: Path, use_cache: bool):
    """Embedding query (JD) có cache. Trả (matrix [n_jd, d], số giây encode).
    Khóa cache gồm hf_id, query_prefix, max_seq_length và hash toàn bộ nội dung JD, nên đổi seed/bộ JD
    thì tự tạo cache mới. Số giây của lần encode gốc được lưu cùng để cột
    encode_query_ms_per_jd vẫn có ý nghĩa khi đọc từ cache."""
    texts = jd["text"].tolist()
    spec = MODEL_REGISTRY[name]
    if not use_cache or spec.hf_id == "lsa":  # LSA phụ thuộc vectorizer vừa fit -> luôn tính lại
        return _timed(encoder.encode_queries, texts)
    h = hashlib.md5("\x1f".join(texts).encode("utf-8")).hexdigest()[:16]
    fp = cache_dir / f"{name}_q_{_key(spec.hf_id, spec.query_prefix, spec.max_seq_length, len(texts), h)}.npz"
    if fp.exists():
        d = np.load(fp)
        return d["q"], float(d["sec"])
    q, sec = _timed(encoder.encode_queries, texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(fp, q=q, sec=np.float64(sec))
    return q, sec


def encode_all(args, name: str, cv: pd.DataFrame, jd: pd.DataFrame, doc_modes: Sequence[str] = ("full",)):
    """Tạo encoder, embed corpus theo từng doc_mode rồi mới embed query (LSA phải fit corpus trước).
    Trả ({doc_mode: (P, doc_idx)}, Q, giây tạo encoder + encode corpus, giây encode query).
    Encoder là biến cục bộ nên được giải phóng khi hàm trả về (cần trước khi nạp cross-encoder)."""
    cache_dir, use_cache = Path(args.cache_dir), not args.no_cache
    t0 = time.perf_counter()
    enc = build_encoder(name, args.device, args.batch_size)
    corpora = {m: embed_corpus(enc, name, cv, m, args.chunk_words, args.chunk_stride, cache_dir, use_cache)
               for m in doc_modes}
    t_corpus = time.perf_counter() - t0
    Q, t_query = embed_queries(enc, name, jd, cache_dir, use_cache)
    return corpora, Q, t_corpus, t_query


def doc_scores_from_matrix(s: np.ndarray, doc_idx: np.ndarray, n_docs: int) -> np.ndarray:
    """[n_q, n_passages] -> [n_q, n_docs]; chunk của cùng 1 CV nằm liên tiếp nên
    lấy MAX theo đoạn bằng reduceat."""
    if len(doc_idx) == n_docs:
        return s
    starts = np.r_[0, np.flatnonzero(np.diff(doc_idx)) + 1]
    return np.maximum.reduceat(s, starts, axis=1)


# --------------------------------------------------------------------------
# 5. Đánh giá
# --------------------------------------------------------------------------
def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Chỉ số top-k theo điểm giảm dần (theo trục cuối nếu là ma trận)."""
    return np.argsort(-scores, axis=-1)[..., :k]


def evaluate_scores(scores: np.ndarray, cv_ids: Sequence[str], rel: List[set], ks: Sequence[int]) -> Dict:
    """Trả metric trung bình + per-query MRR. Bỏ query có |relevant| = 0."""
    kmax = max(ks)
    rows = []
    for i in range(scores.shape[0]):
        if not rel[i]:
            continue
        top = np.argpartition(-scores[i], min(kmax, scores.shape[1] - 1))[:kmax]
        top = top[np.argsort(-scores[i][top])]
        ranked = [cv_ids[j] for j in top]
        r = {"mrr": reciprocal_rank(ranked, rel[i]), "ndcg@10": ndcg_at_k(ranked, rel[i], 10),
             "p@10": precision_at_k(ranked, rel[i], 10)}
        for k in ks:
            r[f"recall@{k}"] = recall_at_k(ranked, rel[i], k)
            r[f"hit@{k}"] = hit_rate_at_k(ranked, rel[i], k)
            r[f"recall@{k}_cap"] = min(1.0, k / len(rel[i]))
        rows.append(r)
    df = pd.DataFrame(rows)
    out = df.mean().to_dict()
    for k in ks:
        out[f"recall@{k}_norm"] = out[f"recall@{k}"] / out[f"recall@{k}_cap"]
    out["n_queries"] = len(df)
    return out


def per_category_mrr(scores, cv_ids, rel, jd) -> Dict[str, float]:
    acc: Dict[str, List[float]] = {}
    for i in range(scores.shape[0]):
        if not rel[i]:
            continue
        rr = reciprocal_rank([cv_ids[j] for j in top_k(scores[i], 200)], rel[i])
        for c in jd["cats"].iloc[i]:
            acc.setdefault(c, []).append(rr)
    return {c: float(np.mean(v)) for c, v in sorted(acc.items())}


# --------------------------------------------------------------------------
# 6. CLI dùng chung + xuất file
# --------------------------------------------------------------------------
def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Tham số dữ liệu/encoder dùng chung cho embedding_benchmark, vector_db_tuning, make_label_sheet."""
    ap.add_argument("--cv-csv", default=str(DEFAULT_CV_CSV))
    ap.add_argument("--jd-source", choices=["pg", "csv"], default="pg")
    ap.add_argument("--jd-csv", default=None, help="CSV có cột job_id,title,description (khi --jd-source csv)")
    ap.add_argument("--max-jds-per-category", type=int, default=20)
    ap.add_argument("--chunk-words", type=int, default=200)
    ap.add_argument("--chunk-stride", type=int, default=150)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--no-cache", action="store_true")
    return ap


def parse_common_args(ap: argparse.ArgumentParser):
    args = ap.parse_args()
    if args.jd_source == "csv" and not args.jd_csv:
        ap.error("--jd-source csv cần --jd-csv")
    return args


def write_json(path: Path, obj, indent: int = 2, **kw) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=indent, **kw), encoding="utf-8")


# --------------------------------------------------------------------------
# 7. Main
# --------------------------------------------------------------------------
def run(args) -> Dict:
    cv, jd, rel = load_dataset(args, args.max_cvs)
    cv_ids = cv["ID"].tolist()
    print(f"CV: {len(cv)} | JD (có nhãn, cân bằng): {len(jd)} | "
          f"relevant TB/JD: {np.mean([len(r) for r in rel]):.1f}")

    results, details = {}, {}
    for name in args.models:
        print(f"\n>>> {name}")
        try:
            corpora, Q, t_corpus, t_query = encode_all(args, name, cv, jd, (args.doc_mode,))
        except Exception as e:  # một model lỗi (thiếu RAM, không tải được) không làm hỏng cả batch
            print(f"    BỎ QUA {name}: {type(e).__name__}: {e}")
            continue
        P, doc_idx = corpora[args.doc_mode]
        S = doc_scores_from_matrix(Q @ P.T, doc_idx, len(cv))
        m = evaluate_scores(S, cv_ids, rel, args.ks)
        m["encode_corpus_s"] = round(t_corpus, 1)
        m["encode_query_ms_per_jd"] = round(1000 * t_query / len(jd), 1)
        m["dim"] = int(P.shape[1])
        results[name] = m
        details[name] = per_category_mrr(S, cv_ids, rel, jd)
        print(f"    MRR={m['mrr']:.4f}  Hit@10={m['hit@10']:.3f}  nDCG@10={m['ndcg@10']:.3f}  "
              f"Recall@10_norm={m['recall@10_norm']:.3f}")

    if not results:
        raise SystemExit("Không model nào chạy được.")
    table = pd.DataFrame(results).T.sort_values("mrr", ascending=False)
    show = ["mrr", "ndcg@10", "p@10"] + [f"recall@{k}" for k in args.ks] + [f"hit@{k}" for k in args.ks] \
        + [f"recall@{k}_norm" for k in args.ks]
    print("\n=== KẾT QUẢ (xếp theo MRR) ===")
    print(table[show + ["dim", "encode_corpus_s", "encode_query_ms_per_jd"]].round(4).to_string())

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"embedding_benchmark_{args.doc_mode}"
    table.to_csv(out_dir / f"{tag}.csv")
    meta = {"doc_mode": args.doc_mode, "n_cv": len(cv), "n_jd": len(jd), "ks": list(args.ks),
            "label_note": "weak label theo ngành suy từ title JD (word-boundary); không phải nhãn fit thật"}
    write_json(out_dir / f"{tag}.json", {"meta": meta, "metrics": results, "per_category_mrr": details})
    print(f"\nĐã lưu: {out_dir / (tag + '.csv')}")
    return {"table": table, "meta": meta}


def main():
    ap = argparse.ArgumentParser(description="Benchmark embedding JD->CV (Recall@K, MRR)")
    ap.add_argument("--models", nargs="+", default=["lsa-256", "bge-m3"], choices=list(MODEL_REGISTRY))
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--max-cvs", type=int, default=None, help="Giới hạn số CV (lấy mẫu phân tầng) để chạy thử")
    ap.add_argument("--doc-mode", choices=["full", "chunks"], default="full")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10, 20, 50])
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parse_common_args(add_common_args(ap))
    if args.list_models:
        for k, v in MODEL_REGISTRY.items():
            print(f"{k:34s} {v.hf_id:55s} {v.note}")
        return
    run(args)


if __name__ == "__main__":
    main()
