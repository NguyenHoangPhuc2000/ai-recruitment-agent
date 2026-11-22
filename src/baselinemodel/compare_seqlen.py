"""
compare_seqlen.py
--------------------
Chay A/B test dung dan giua 2 gia tri SEMANTIC_MAX_SEQ_LENGTH tren CUNG MOT
bo du lieu (cache CV + JD ra file 1 lan, dung lai cho ca 2 cau hinh) - de
tranh nhieu do Postgres ORDER BY random() + setseed() KHONG dam bao tai lap
tuyet doi giua cac lan chay (khac voi random.Random(seed) cua Python o phan
sample CV, luon tai lap dung).

Cach dung:
    python compare_seqlen.py --cv-sample-size 100 --jd-pool-size 500 --seqlens 256,512,1024
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

import real_config as rconfig
from real_data_loader import load_real_cvs, load_real_jds, _is_relevant_by_category
from data_loader import RetrievalGroup
from evaluation import evaluate_single_query, aggregate_metrics

CACHE_PATH = Path("compare_seqlen_cache.pkl")


def get_or_build_dataset(cv_sample_size: int, jd_pool_size: int, seed: int, force_refresh: bool):
    """Lay CV+JD 1 LAN DUY NHAT, cache ra file de dam bao moi cau hinh
    seqlen deu chay tren CHINH XAC cung 1 bo du lieu."""
    if CACHE_PATH.exists() and not force_refresh:
        with open(CACHE_PATH, "rb") as f:
            cached = pickle.load(f)
        if (cached["cv_sample_size"], cached["jd_pool_size"], cached["seed"]) == (
            cv_sample_size, jd_pool_size, seed,
        ):
            print(f"[Cache] Dung lai dataset da luu ({CACHE_PATH}) — "
                  f"{len(cached['cvs'])} CV, {len(cached['jds'])} JD.")
            return cached["cvs"], cached["jds"]

    print("[Cache] Lay du lieu moi tu disk (CV) + Postgres (JD)...")
    cvs = load_real_cvs(sample_size=cv_sample_size, seed=seed)
    jds = load_real_jds(pool_size=jd_pool_size, seed=seed)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(
            {"cv_sample_size": cv_sample_size, "jd_pool_size": jd_pool_size, "seed": seed,
             "cvs": cvs, "jds": jds},
            f,
        )
    print(f"[Cache] Da luu dataset vao {CACHE_PATH} de tai su dung cho cac seqlen khac.")
    return cvs, jds


def build_groups(cvs, jds):
    candidate_texts = [jd.text for jd in jds]
    groups = []
    for cv in cvs:
        relevance = [1 if _is_relevant_by_category(jd.title, cv.category) else 0 for jd in jds]
        groups.append(RetrievalGroup(query_text=cv.text, candidate_texts=candidate_texts, relevance=relevance))
    return groups


def run_semantic_with_seqlen(groups, seqlen: int, batch_size: int = 4):
    from baseline2_semantic import SemanticBaseline

    baseline = SemanticBaseline(
        model_name=rconfig.SEMANTIC_MODEL_NAME,
        device=rconfig.SEMANTIC_DEVICE,
        batch_size=batch_size,
    )
    baseline.model.max_seq_length = seqlen

    per_query_metrics = []
    for i, g in enumerate(groups, start=1):
        ranked = baseline.rank_group(g)
        per_query_metrics.append(evaluate_single_query(ranked))
        if i % 20 == 0:
            print(f"    ... {i}/{len(groups)} query đã xử lý (seqlen={seqlen})")
    return aggregate_metrics(per_query_metrics)


def main():
    parser = argparse.ArgumentParser(description="A/B test SEMANTIC_MAX_SEQ_LENGTH tren cung 1 dataset")
    parser.add_argument("--cv-sample-size", type=int, default=100)
    parser.add_argument("--jd-pool-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=rconfig.RANDOM_SEED)
    parser.add_argument("--seqlens", type=str, default="256,1024", help="Danh sach seqlen, phan cach boi dau phay")
    parser.add_argument("--refresh-dataset", action="store_true", help="Bo qua cache, lay lai CV/JD moi")
    args = parser.parse_args()

    seqlens = [int(s.strip()) for s in args.seqlens.split(",")]

    cvs, jds = get_or_build_dataset(args.cv_sample_size, args.jd_pool_size, args.seed, args.refresh_dataset)
    groups = build_groups(cvs, jds)

    print(f"\nDa dung {len(groups)} retrieval group tu dataset CO DINH (dung chung cho moi seqlen).\n")

    results = {}
    for seqlen in seqlens:
        print(f">>> Dang chay Semantic voi max_seq_length={seqlen} tren {len(groups)} query...")
        results[seqlen] = run_semantic_with_seqlen(groups, seqlen)

    print(f"\n{'='*100}")
    print("SO SANH TRUC TIEP TREN CUNG 1 DATASET (chi khac max_seq_length)")
    print(f"{'='*100}")
    import pandas as pd
    df = pd.DataFrame(results).T
    df.index.name = "max_seq_length"
    print(df.to_string())


if __name__ == "__main__":
    main()
