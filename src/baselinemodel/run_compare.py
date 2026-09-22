"""
run_compare.py
---------------
Chạy cả 2 baseline trên cùng một tập dữ liệu và xuất bảng so sánh metric
(giống format cần trình bày ở Slide 9 - Tier 1: Retrieval & Ranking).

Cách chạy:
    # Test nhanh với dữ liệu giả lập (không cần mạng/GPU)
    python run_compare.py --synthetic --n 200

    # Chạy trên dataset thật (cần internet để tải từ HuggingFace, hoặc --csv)
    python run_compare.py --csv data/resume_job_fit.csv
    python run_compare.py --hf-dataset cnamuangtoun/resume-job-description-fit

    # Bỏ qua baseline semantic nếu chưa cài sentence-transformers / chưa có GPU
    python run_compare.py --synthetic --skip-semantic
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

import config
from data_loader import build_retrieval_groups, load_dataset, make_synthetic_dataset
from evaluation import aggregate_metrics, evaluate_single_query


def run_baseline(name: str, ranker, groups) -> dict:
    print(f"\n>>> Đang chạy {name} trên {len(groups)} query...")
    per_query_metrics = []
    for i, group in enumerate(groups):
        ranked_relevance = ranker.rank_group(group)
        per_query_metrics.append(evaluate_single_query(ranked_relevance))
        if (i + 1) % max(1, len(groups) // 5) == 0:
            print(f"    ... {i + 1}/{len(groups)} query đã xử lý")
    return aggregate_metrics(per_query_metrics)


def main():
    parser = argparse.ArgumentParser(description="So sánh Baseline 1 (Lexical) vs Baseline 2 (Semantic)")
    parser.add_argument("--csv", type=str, default=None, help="Đường dẫn file CSV/parquet cục bộ")
    parser.add_argument("--hf-dataset", type=str, default=config.HF_DATASET_NAME)
    parser.add_argument("--synthetic", action="store_true", help="Dùng dữ liệu giả lập để smoke-test")
    parser.add_argument("--n", type=int, default=200, help="Số dòng dữ liệu giả lập (chỉ dùng với --synthetic)")
    parser.add_argument("--num-negatives", type=int, default=config.NUM_NEGATIVES_PER_QUERY)
    parser.add_argument("--skip-semantic", action="store_true", help="Chỉ chạy baseline lexical")
    parser.add_argument("--lexical-method", choices=["bm25", "tfidf"], default=config.LEXICAL_METHOD)
    args = parser.parse_args()

    if args.synthetic:
        df = make_synthetic_dataset(args.n)
    elif args.csv:
        df = load_dataset(csv_path=args.csv)
    else:
        df = load_dataset(hf_dataset_name=args.hf_dataset)

    groups = build_retrieval_groups(df, num_negatives=args.num_negatives)
    print(f"Đã dựng {len(groups)} retrieval group từ {len(df)} dòng dữ liệu.")

    results = {}

    from baseline1_lexical import LexicalBaseline

    lexical = LexicalBaseline(method=args.lexical_method)
    results[f"Baseline 1 - Lexical ({args.lexical_method.upper()})"] = run_baseline(
        "Baseline 1 (Lexical)", lexical, groups
    )

    if not args.skip_semantic:
        try:
            from baseline2_semantic import SemanticBaseline

            semantic = SemanticBaseline()
            results[f"Baseline 2 - Semantic ({config.SEMANTIC_MODEL_NAME})"] = run_baseline(
                "Baseline 2 (Semantic)", semantic, groups
            )
        except ImportError as e:
            print(f"\n[Bỏ qua Baseline 2] {e}")

    table = pd.DataFrame(results).T
    print("\n=== BẢNG SO SÁNH (Tier 1 - Retrieval & Ranking) ===")
    print(table.round(4).to_string())

    out_path = config.RESULTS_DIR / "baseline_comparison.csv"
    table.to_csv(out_path)
    with open(config.RESULTS_DIR / "baseline_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu kết quả vào: {out_path}")


if __name__ == "__main__":
    main()
