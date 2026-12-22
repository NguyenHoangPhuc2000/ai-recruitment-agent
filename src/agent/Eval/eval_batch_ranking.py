"""Xếp hạng lô CV theo JD (chế độ recruiter) trên benchmark tải công khai cnamuangtoun/resume-job-description-fit.

Mỗi JD của split (test: 71 JD / 1.759 cặp, val: 28 JD / 683 cặp — tách như finetune/build_sft_data.py) là một phiên:
xếp các CV đã gán nhãn của nó (No / Potential / Good Fit, nhãn người) bằng
  random · bge_cos (cosine BGE-M3 CV–JD) · coverage (độ phủ kỹ năng JD, như sessions.rank trước khi có fit)
  · fit (nhãn của LLM lõi) · fit+coverage (cách xếp của app trước 2026-12-22)
  · p_fit (1 - P(No Fit) từ logprobs của LLM lõi, cách app đang xếp, chốt trên val 2026-12-22)
rồi tính nDCG@5/@10, P@5 (nhãn ≥ 1), P@5 chặt (nhãn 2), MRR (CV Good Fit đầu tiên), AUC (≥1 vs 0) cho từng JD và lấy
trung bình. Điểm hoà được phá ngẫu nhiên, lấy trung bình 20 thứ tự. Chênh lệch so với coverage
và của p_fit so với từng cách khác: bootstrap theo JD.

Đọc CV / trích kỹ năng JD / chấm fit gọi LLM nên được lưu dần vào results/batch_ranking/<split>/<model>/ (chạy lại không gọi lại).
  python -m agent.Eval.eval_batch_ranking --split val
  python -m agent.Eval.eval_batch_ranking --split test --model cv2job-core
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

import agent.graph.nodes  # noqa: F401  (sys.path cho embeddings/, parsers/)

HERE = Path(__file__).resolve().parent
LABELS = ("No Fit", "Potential Fit", "Good Fit")
SEEDS = 20


def _h(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


def _cache(path: Path) -> dict:
    return {d["key"]: d for d in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_split(split: str):
    """Các cặp của split, gom theo JD; val tách theo JD đúng như dữ liệu SFT (seed 7, 10% JD)."""
    from finetune.build_sft_data import load_bench

    df = load_bench("train" if split == "val" else "test")
    df["jd_id"] = df.groupby("job_description_text", sort=False).ngroup()
    if split == "val":
        jds = list(df["jd_id"].unique())
        random.Random(7).shuffle(jds)
        df = df[df.jd_id.isin(set(jds[:max(1, int(len(jds) * 0.1))]))]
    return df


def parse_cvs(texts: list, out: Path) -> dict:
    from parsers.cv_parser import parse_cv
    from parsers.cv_schema import validate_cv_fields

    path, done = out / "cvs.jsonl", _cache(out / "cvs.jsonl")
    for i, t in enumerate(texts):
        k = _h(t)
        if k in done:
            continue
        t0 = time.perf_counter()
        res = parse_cv(t, is_text=True)
        row = {"key": k, "cv": validate_cv_fields(res["fields"])[0], "text": res["text"], "sec": time.perf_counter() - t0}
        _append(path, row)
        done[k] = row
        print(f"  đọc CV {i + 1}/{len(texts)} ({row['sec']:.1f}s)", flush=True)
    return done


def jd_skills(jds: dict, out: Path) -> dict:
    from web.sessions import jd_required_skills

    path, done = out / "jd_skills.jsonl", _cache(out / "jd_skills.jsonl")
    for jd_id, text in jds.items():
        k = _h(text)
        if k not in done:
            row = {"key": k, "skills": jd_required_skills("", text)}
            _append(path, row)
            done[k] = row
            print(f"  JD {jd_id}: {len(row['skills'])} kỹ năng", flush=True)
    return done


def fits(pairs: list, model: str, out: Path) -> dict:
    """pairs = [(cv text, jd text)] -> {key: {"p": [P(No), P(Potential), P(Good)] hoặc None, "label": tên nhãn hoặc None}}."""
    from agent.fit import predict_fit_probs

    path = out / "fit_probs.jsonl"
    done = _cache(path)
    for i, (cv, jd) in enumerate(pairs):
        k = _h(jd) + _h(cv)
        if k not in done:
            p, label, sec = predict_fit_probs(cv, jd, model)
            row = {"key": k, "p": p, "label": LABELS[label] if label >= 0 else None, "sec": sec}
            _append(path, row)
            done[k] = row
            if (i + 1) % 25 == 0:
                print(f"  fit {i + 1}/{len(pairs)} ({sec:.1f}s)", flush=True)
    return done


def cosines(cv_texts: list, jd_texts: list, out: Path) -> dict:
    """Cosine BGE-M3 (bản encode tài liệu của hệ thống) giữa CV và JD; vector lưu .npz theo md5 văn bản."""
    from embedding import encode_documents

    path = out / "bge_vectors.npz"
    vec = dict(np.load(path)) if path.exists() else {}
    todo = [t for t in dict.fromkeys(cv_texts + jd_texts) if _h(t) not in vec]
    for i in range(0, len(todo), 16):
        part = todo[i:i + 16]
        for t, v in zip(part, encode_documents(part)):
            vec[_h(t)] = np.asarray(v, dtype=np.float32)
        np.savez(path, **vec)
        print(f"  encode {min(i + 16, len(todo))}/{len(todo)}", flush=True)
    return vec


def ndcg(order: list, gold: list, k: int) -> float:
    dcg = sum((2 ** gold[i] - 1) / np.log2(r + 2) for r, i in enumerate(order[:k]))
    ideal = sum((2 ** g - 1) / np.log2(r + 2) for r, g in enumerate(sorted(gold, reverse=True)[:k]))
    return dcg / ideal if ideal else float("nan")


def auc(scores: list, gold: list) -> float:
    pos = [s for s, g in zip(scores, gold) if g >= 1]
    neg = [s for s, g in zip(scores, gold) if g == 0]
    if not pos or not neg:
        return float("nan")
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def jd_metrics(keys: list, gold: list) -> dict:
    """keys: khoá xếp hạng (tuple hoặc số), lớn = trước. Hoà phá ngẫu nhiên, trung bình SEEDS thứ tự."""
    acc = []
    for seed in range(SEEDS):
        rng = random.Random(seed)
        tie = [rng.random() for _ in keys]
        order = sorted(range(len(keys)), key=lambda i: (keys[i], tie[i]), reverse=True)
        first_good = next((r for r, i in enumerate(order) if gold[i] == 2), None)
        acc.append({"ndcg5": ndcg(order, gold, 5), "ndcg10": ndcg(order, gold, 10),
                    "p5": np.mean([gold[i] >= 1 for i in order[:5]]), "p5_strict": np.mean([gold[i] == 2 for i in order[:5]]),
                    "mrr_good": 1 / (first_good + 1) if first_good is not None else float("nan")})
    m = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
    flat = [k if not isinstance(k, tuple) else k[0] * 10 + k[1] for k in keys]  # fit trước, độ phủ ∈ [0, 1] sau
    m["auc"] = auc(flat, gold)
    return m


def bootstrap(a: list, b: list, n: int = 5000, seed: int = 42) -> tuple:
    d = np.array(a) - np.array(b)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    boot = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--model", default=None, help="LLM lõi chấm fit / đọc CV (mặc định CV2JOB_LLM)")
    ap.add_argument("--max-jds", type=int, default=None, help="chạy thử trên vài JD đầu")
    a = ap.parse_args()
    from agent.explain import DEFAULT_MODEL, SkillMatcher, cv_phrases
    from agent.fit import BANDS, fit_band, p_fit
    from web.sessions import _match, coverage

    model = a.model or DEFAULT_MODEL
    tag = model.replace(":", "-").replace("/", "-")
    out = HERE / "results" / "batch_ranking" / a.split / tag  # đọc CV + kỹ năng JD + fit đều theo model -> cache riêng
    out.mkdir(parents=True, exist_ok=True)
    df = load_split(a.split)
    if a.max_jds:
        df = df[df.jd_id.isin(sorted(df.jd_id.unique())[:a.max_jds])]
    jds = {int(j): t for j, t in df.groupby("jd_id")["job_description_text"].first().items()}
    print(f"{a.split}: {len(df)} cặp, {len(jds)} JD, {df.resume_text.nunique()} CV | model {model}")

    cvs = parse_cvs(list(df.resume_text.unique()), out)
    skills = jd_skills(jds, out)
    fit = fits(list(zip(df.resume_text, df.job_description_text)), model, out)
    vec = cosines(list(df.resume_text.unique()), list(jds.values()), out)

    matcher, per_jd, match_sec = SkillMatcher(), {m: [] for m in ("random", "bge_cos", "coverage", "fit", "fit+coverage", "p_fit")}, []
    for jd_id, g in df.groupby("jd_id"):
        jd_text, sk = jds[int(jd_id)], skills[_h(jds[int(jd_id)])]["skills"]
        gold, cov, fl, cos, pf = [], [], [], [], []
        for r in g.itertuples():
            c = cvs[_h(r.resume_text)]
            t0 = time.perf_counter()
            m = _match(matcher, sk, cv_phrases(c["cv"]), c["text"])
            match_sec.append(time.perf_counter() - t0)
            gold.append(LABELS.index(r.label))
            cov.append(coverage(m, len(sk))[2] or 0.0)
            f = fit[_h(jd_text) + _h(r.resume_text)]
            fl.append(LABELS.index(f["label"]) if f["label"] in LABELS else None)
            pf.append(p_fit(f["p"]))
            cos.append(float(vec[_h(r.resume_text)] @ vec[_h(jd_text)]))
        for name, keys in (("random", [0] * len(gold)), ("bge_cos", cos), ("coverage", cov),
                           ("fit", [f if f is not None else -1 for f in fl]),
                           ("fit+coverage", [(f if f is not None else -1, c) for f, c in zip(fl, cov)]),
                           ("p_fit", [p if p is not None else -1 for p in pf])):
            per_jd[name].append(jd_metrics(keys, gold))

    keys = list(per_jd["random"][0])
    summary = {"split": a.split, "model": model, "n_pairs": len(df), "n_jd": len(jds), "n_cv": int(df.resume_text.nunique()),
               "label_counts": df.label.value_counts().to_dict(), "methods": {}, "delta_vs_coverage": {}, "delta_p_fit_vs": {}}
    for name, rows in per_jd.items():
        summary["methods"][name] = {k: round(float(np.nanmean([r[k] for r in rows])), 4) for k in keys}
        if name != "coverage":
            summary["delta_vs_coverage"][name] = {k: [round(x, 4) for x in bootstrap([r[k] for r in rows], [r[k] for r in per_jd["coverage"]])]
                                                  for k in ("ndcg10", "p5", "auc")}
        if name != "p_fit":
            summary["delta_p_fit_vs"][name] = {k: [round(x, 4) for x in bootstrap([r[k] for r in per_jd["p_fit"]], [r[k] for r in rows])]
                                               for k in ("ndcg10", "p5", "auc")}
    pairs_fit = [fit[_h(t) + _h(c)] for c, t in zip(df.resume_text, df.job_description_text)]
    gold_all = [LABELS.index(x) for x in df.label]
    pred = [LABELS.index(p["label"]) if p["label"] in LABELS else -1 for p in pairs_fit]
    summary["fit_classification"] = {"acc": round(float(np.mean([p == y for p, y in zip(pred, gold_all)])), 4),
                                     "acc_fit_unfit": round(float(np.mean([(p >= 1) == (y >= 1) for p, y in zip(pred, gold_all)])), 4),
                                     "invalid": round(float(np.mean([p < 0 for p in pred])), 4)}
    band = np.array([fit_band(y if y >= 0 else None, p_fit(p["p"])) for y, p in zip(pred, pairs_fit)], dtype=float)  # nan = chưa chấm
    is_fit = np.array(gold_all) >= 1
    summary["bands"] = {name: {"n": int((band == i).sum()), "fit_rate": round(float(is_fit[band == i].mean()), 4) if (band == i).any() else None,
                               "share_of_fit": round(float((is_fit & (band == i)).sum() / is_fit.sum()), 4)} for i, name in enumerate(BANDS)}
    parse_s = [cvs[_h(t)]["sec"] for t in df.resume_text.unique()]
    fit_s = [p["sec"] for p in pairs_fit]
    per_cv = np.mean(parse_s) + np.mean(fit_s) + np.mean(match_sec)
    summary["seconds_per_cv"] = {"parse": round(float(np.mean(parse_s)), 2), "fit": round(float(np.mean(fit_s)), 2),
                                 "skill_match": round(float(np.mean(match_sec)), 2), "total": round(float(per_cv), 2),
                                 "cv_per_minute": round(60 / per_cv, 1)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
