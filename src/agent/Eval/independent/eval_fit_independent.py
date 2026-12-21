"""Independent CV-JD fit evaluation on cnamuangtoun/resume-job-description-fit (test split, 1,759 pairs).

Blind cross-check: written without reference to any other scoring code in this repo.
Only the model input (agent.fit.fit_prompt) is shared, so the prompt matches training.

Run (model served by Ollama):
    python src/agent/Eval/independent/eval_fit_independent.py --model cv2job-core-v4
Score an existing predictions file without calling the model:
    python src/agent/Eval/independent/eval_fit_independent.py --predictions path/to/predictions.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "src"))
from agent.fit import fit_prompt  # noqa: E402  (model input interface only)

LABELS = ["No Fit", "Potential Fit", "Good Fit"]  # index = ordinal 0/1/2
INVALID = -1
BENCH = REPO / "data" / "benchmark" / "test.parquet"
BENCH_URL = "https://huggingface.co/api/datasets/cnamuangtoun/resume-job-description-fit/parquet/default/test/0.parquet"


# ---------------------------------------------------------------- data
def load_benchmark() -> pd.DataFrame:
    if not BENCH.exists():
        BENCH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BENCH_URL, BENCH)
    df = pd.read_parquet(BENCH)
    df["key"] = [pair_key(r, j) for r, j in zip(df.resume_text, df.job_description_text)]
    df["gold"] = df.label.map(LABELS.index)
    df["jd"] = pd.factorize(df.job_description_text)[0]
    assert df.gold.notna().all(), "unknown gold label"
    return df


def pair_key(resume: str, jd: str) -> str:
    return hashlib.sha256((resume + "\x00" + jd).encode("utf-8")).hexdigest()


def parse_label(text: str | None) -> int:
    """Raw model text -> 0/1/2, or INVALID. Accepts a JSON object (optionally wrapped in other text)
    whose "fit" value equals a benchmark label, case/whitespace-insensitive. Nothing else is guessed."""
    if not text:
        return INVALID
    obj = None
    for cand in (text, *re.findall(r"\{[^{}]*\}", text)):
        try:
            obj = json.loads(cand)
            break
        except (json.JSONDecodeError, TypeError):
            continue
    if not isinstance(obj, dict):
        return INVALID
    val = str(obj.get("fit", "")).strip().lower()
    return next((i for i, l in enumerate(LABELS) if l.lower() == val), INVALID)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------- model calls
def run_model(df: pd.DataFrame, model: str, ollama: str, out: Path) -> None:
    done = {r["key"] for r in read_jsonl(out)}
    todo = df[~df.key.isin(done)]
    print(f"{len(done)} already predicted, {len(todo)} to go -> {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for i, r in enumerate(todo.itertuples(), 1):
            body = json.dumps({"model": model, "prompt": fit_prompt(r.resume_text, r.job_description_text),
                               "stream": False, "format": "json",
                               "options": {"temperature": 0, "num_ctx": 4096}}).encode()
            req = urllib.request.Request(ollama, body, {"Content-Type": "application/json"})
            t0 = time.perf_counter()
            # HTTP/connection errors propagate on purpose: an infra failure is not a model answer; rerun resumes.
            with urllib.request.urlopen(req, timeout=600) as resp:
                raw = json.loads(resp.read())["response"]
            sec = time.perf_counter() - t0
            f.write(json.dumps({"key": r.key, "raw": raw, "pred": parse_label(raw), "latency_s": round(sec, 3)},
                               ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}  last {sec:.2f}s")


# ---------------------------------------------------------------- metrics
def classification(gold: np.ndarray, pred: np.ndarray) -> dict:
    n = len(gold)
    # rows = gold 0..2, cols = pred 0..2 + invalid
    cm = np.zeros((3, 4), dtype=int)
    for g, p in zip(gold, pred):
        cm[g, p if p >= 0 else 3] += 1
    per_class, f1s = {}, []
    for c, name in enumerate(LABELS):
        tp = cm[c, c]
        pp = cm[:, c].sum()          # predicted as c
        gp = cm[c, :].sum()          # gold c (invalid predictions count as misses here)
        prec = tp / pp if pp else 0.0
        rec = tp / gp if gp else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[name] = {"precision": float(prec), "recall": float(rec), "f1": float(f1), "support": int(gp)}
        f1s.append(f1)
    # Unweighted kappa: invalid is its own category, so it never agrees with gold.
    kappa = cohen_kappa_score(gold, pred, labels=[0, 1, 2, INVALID])
    # Quadratic kappa needs an ordinal value: score invalid as the label farthest from gold (worst case).
    worst = np.where(gold == 0, 2, 0)
    qwk = cohen_kappa_score(gold, np.where(pred == INVALID, worst, pred), labels=[0, 1, 2], weights="quadratic")
    return {"n": n, "accuracy": float((gold == pred).mean()), "macro_f1": float(np.mean(f1s)),
            "invalid_rate": float((pred == INVALID).mean()), "kappa": float(kappa), "qwk": float(qwk),
            "per_class": per_class,
            "confusion": {"rows_gold": LABELS, "cols_pred": LABELS + ["invalid"], "matrix": cm.tolist()}}


def acc_f1(gold, pred) -> tuple[float, float]:
    c = classification(gold, pred)
    return c["accuracy"], c["macro_f1"]


def cluster_bootstrap(gold, pred, jd, n_boot=2000, seed=0) -> dict:
    # Resample JDs, not pairs: the ~25 CVs of one JD share the same JD text, so their errors are
    # correlated. Pair-level resampling treats them as independent and gives CIs that are too narrow.
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(jd == j) for j in np.unique(jd)]
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        a, f = acc_f1(gold[idx], pred[idx])
        accs.append(a)
        f1s.append(f)
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {"accuracy_ci95": ci(accs), "macro_f1_ci95": ci(f1s), "n_boot": n_boot, "unit": "job description"}


def dcg(gains: np.ndarray, k: int) -> float:
    g = gains[:k]
    return float(np.sum(g / np.log2(np.arange(2, len(g) + 2))))


def ranking(gold, pred, jd, n_orders=20, seed=0) -> dict:
    """Per JD: rank its CVs by predicted label (Good > Potential > No > invalid); ties averaged over
    n_orders random orders. Gain = 2^gold - 1."""
    rng = np.random.default_rng(seed)
    rank_score = np.where(pred == INVALID, -1, pred)
    nd5, nd10, p5, p5s = [], [], [], []
    for j in np.unique(jd):
        m = jd == j
        g, s = gold[m], rank_score[m]
        gains = 2.0 ** g - 1
        ideal = np.sort(gains)[::-1]
        idcg5, idcg10 = dcg(ideal, 5), dcg(ideal, 10)
        k5 = min(5, len(g))  # shortcut: P@5 divides by min(5, #CVs) for JDs with < 5 CVs
        acc = np.zeros(4)
        for _ in range(n_orders):
            order = np.lexsort((rng.random(len(s)), -s))  # primary: score desc, ties: random
            go = gains[order]
            acc += [dcg(go, 5) / idcg5 if idcg5 else 0, dcg(go, 10) / idcg10 if idcg10 else 0,
                    (g[order][:5] >= 1).sum() / k5, (g[order][:5] == 2).sum() / k5]
        acc /= n_orders
        if idcg5:  # idcg5 == 0 <=> idcg10 == 0 <=> no CV with gold > No Fit
            nd5.append(acc[0])
            nd10.append(acc[1])
        p5.append(acc[2])
        p5s.append(acc[3])
    n_jd = len(np.unique(jd))
    return {"ndcg@5": float(np.mean(nd5)) if nd5 else None, "ndcg@10": float(np.mean(nd10)) if nd10 else None,
            "p@5": float(np.mean(p5)), "p@5_strict": float(np.mean(p5s)),
            "n_jd": n_jd, "n_jd_ndcg": len(nd5), "tie_orders": n_orders}


def score(gold, pred, jd) -> dict:
    gold, pred, jd = map(np.asarray, (gold, pred, jd))
    return {**classification(gold, pred), "bootstrap": cluster_bootstrap(gold, pred, jd),
            "ranking": ranking(gold, pred, jd)}


def baselines(gold, jd, n_random=100) -> dict:
    gold, jd = np.asarray(gold), np.asarray(jd)
    major = int(np.bincount(gold, minlength=3).argmax())
    mb = score(gold, np.full_like(gold, major), jd)
    rng = np.random.default_rng(0)
    runs = [{**classification(gold, p), **{"r_" + k: v for k, v in ranking(gold, p, jd, seed=i).items()}}
            for i, p in enumerate(rng.integers(0, 3, (n_random, len(gold))))]
    keys = ["accuracy", "macro_f1", "kappa", "qwk", "r_ndcg@5", "r_ndcg@10", "r_p@5", "r_p@5_strict"]
    rnd = {k.removeprefix("r_"): float(np.mean([r[k] for r in runs])) for k in keys}
    return {"majority": {"label": LABELS[major], "accuracy": mb["accuracy"], "macro_f1": mb["macro_f1"],
                         "kappa": mb["kappa"], "qwk": mb["qwk"], **{k: mb["ranking"][k] for k in
                                                                    ("ndcg@5", "ndcg@10", "p@5", "p@5_strict")}},
            f"uniform_random_mean_of_{n_random}": rnd}


# ---------------------------------------------------------------- report
def print_report(s: dict) -> None:
    b, r = s["bootstrap"], s["ranking"]
    print(f"\nPairs scored: {s['n']} (missing predictions: {s['n_missing']}), JDs: {r['n_jd']}")
    print(f"{'metric':<22}{'model':>10}{'majority':>10}{'random':>10}")
    mj, rd = s["baselines"]["majority"], next(v for k, v in s["baselines"].items() if k.startswith("uniform"))
    rows = [("accuracy", s["accuracy"], mj["accuracy"], rd["accuracy"]),
            ("macro-F1", s["macro_f1"], mj["macro_f1"], rd["macro_f1"]),
            ("kappa", s["kappa"], mj["kappa"], rd["kappa"]), ("QWK", s["qwk"], mj["qwk"], rd["qwk"]),
            ("nDCG@5", r["ndcg@5"], mj["ndcg@5"], rd["ndcg@5"]), ("nDCG@10", r["ndcg@10"], mj["ndcg@10"], rd["ndcg@10"]),
            ("P@5 (>=Potential)", r["p@5"], mj["p@5"], rd["p@5"]),
            ("P@5 strict (Good)", r["p@5_strict"], mj["p@5_strict"], rd["p@5_strict"])]
    fmt = lambda v: f"{v:10.3f}" if v is not None else f"{'n/a':>10}"
    for name, *vals in rows:
        print(f"{name:<22}" + "".join(fmt(v) for v in vals))
    print(f"invalid rate {s['invalid_rate']:.3f} | acc 95% CI {b['accuracy_ci95'][0]:.3f}-{b['accuracy_ci95'][1]:.3f}"
          f" | macro-F1 95% CI {b['macro_f1_ci95'][0]:.3f}-{b['macro_f1_ci95'][1]:.3f} (JD bootstrap)")
    print(f"nDCG over {r['n_jd_ndcg']}/{r['n_jd']} JDs (others have no relevant CV)")
    print("per class:", {k: {m: round(v, 3) for m, v in d.items()} for k, d in s["per_class"].items()})
    print("confusion (rows gold No/Pot/Good; cols pred No/Pot/Good/invalid):")
    for name, row in zip(LABELS, s["confusion"]["matrix"]):
        print(f"  {name:<14}{row}")
    if s.get("latency_s"):
        print("latency s:", s["latency_s"])


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--ollama", default="http://localhost:11435/api/generate")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--predictions", type=Path, help="score this jsonl instead of calling the model")
    a = ap.parse_args(argv)
    if not (a.model or a.predictions):
        ap.error("--model or --predictions required")

    df = load_benchmark()
    if a.limit:
        df = df.head(a.limit)
    out = a.predictions or HERE / "runs" / re.sub(r"[^\w.-]", "_", a.model) / "predictions.jsonl"
    if not a.predictions:
        run_model(df, a.model, a.ollama, out)

    preds = {r["key"]: r for r in read_jsonl(out)}
    # Score only pairs that have a prediction (e.g. --limit); the count of missing ones is reported.
    m = df[df.key.isin(preds)]
    gold, jd = m.gold.to_numpy(), m.jd.to_numpy()
    # Re-parse raw text so the stored "pred" field is never trusted blindly.
    pred = np.array([parse_label(preds[k].get("raw")) for k in m.key])
    s = score(gold, pred, jd)
    s["n_missing"] = int(len(df) - len(m))
    s["baselines"] = baselines(gold, jd)
    lat = [preds[k]["latency_s"] for k in m.key if preds[k].get("latency_s") is not None]
    if lat:
        s["latency_s"] = {"mean": float(np.mean(lat)), "p50": float(np.median(lat)),
                          "p95": float(np.percentile(lat, 95)), "total": float(np.sum(lat))}
    s["model"] = a.model
    (out.parent / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print_report(s)
    print(f"\nsummary -> {out.parent / 'summary.json'}")
    return s


if __name__ == "__main__":
    main()
