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

    # Chạy trên DATA THẬT của bạn: 100 CV (PDF, src/db/data/data/<NGÀNH>/) +
    # JD thật lấy mẫu từ Postgres (bảng job_postings). Relevance ở chế độ này
    # là WEAK LABEL suy từ keyword ngành nghề khớp với title JD (không phải
    # nhãn fit thật) — chỉ dùng để so sánh TƯƠNG ĐỐI 2 baseline.
    # Cần: Postgres đang chạy (Docker), .env đã cấu hình đúng DB_HOST/DB_PORT.
    python run_compare.py --real-data
    python run_compare.py --real-data --cv-sample-size 20 --jd-pool-size 100  # chạy nhanh để test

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
    parser.add_argument(
        "--real-data", action="store_true",
        help="Dùng DATA THẬT: 100 CV PDF (src/db/data/data/) + JD thật từ Postgres (job_postings). "
             "Relevance là weak label theo keyword ngành, xem docstring đầu file.",
    )
    parser.add_argument("--cv-sample-size", type=int, default=None, help="[--real-data] Số CV thật lấy mẫu (mặc định trong real_config.py)")
    parser.add_argument("--jd-pool-size", type=int, default=None, help="[--real-data] Số JD thật lấy mẫu từ Postgres (mặc định trong real_config.py)")
    args = parser.parse_args()

    if args.real_data:
        import real_config as rconfig
        from real_data_loader import build_real_retrieval_groups

        cv_sample_size = args.cv_sample_size or rconfig.CV_SAMPLE_SIZE
        jd_pool_size = args.jd_pool_size or rconfig.JD_POOL_SIZE
        groups = build_real_retrieval_groups(
            cv_sample_size=cv_sample_size,
            jd_pool_size=jd_pool_size,
        )
        print(
            f"\n[Lưu ý] Relevance ở chế độ --real-data là weak label suy từ keyword "
            f"ngành nghề khớp title JD, KHÔNG phải nhãn fit thật. Chỉ dùng để so "
            f"sánh tương đối Baseline 1 vs Baseline 2, không phản ánh chất lượng match tuyệt đối.\n"
        )
    else:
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

    lexical = LexicalBaseline(method=args.lexical_method, use_stop_words=args.real_data)
    results[f"Baseline 1 - Lexical ({args.lexical_method.upper()})"] = run_baseline(
        "Baseline 1 (Lexical)", lexical, groups
    )

    if not args.skip_semantic:
        try:
            from baseline2_semantic import SemanticBaseline

            if args.real_data:
                # Dùng device/batch_size/max_seq_length từ real_config.py (không
                # phải config.py gốc) — nếu không truyền đủ 3 tham số này,
                # SemanticBaseline sẽ rơi về default của config.py
                # (max_seq_length=2048, batch_size=32), gây OOM khi chạy CPU.
                semantic = SemanticBaseline(
                    device=rconfig.SEMANTIC_DEVICE,
                    batch_size=rconfig.SEMANTIC_BATCH_SIZE,
                )
                if rconfig.SEMANTIC_MAX_SEQ_LENGTH:
                    semantic.model.max_seq_length = rconfig.SEMANTIC_MAX_SEQ_LENGTH
            else:
                semantic = SemanticBaseline()
            results[f"Baseline 2 - Semantic ({config.SEMANTIC_MODEL_NAME})"] = run_baseline(
                "Baseline 2 (Semantic)", semantic, groups
            )
        except ImportError as e:
            print(f"\n[Bỏ qua Baseline 2] {e}")

    table = pd.DataFrame(results).T
    print("\n=== BẢNG SO SÁNH (Tier 1 - Retrieval & Ranking) ===")
    print(table.round(4).to_string())

    results_dir = rconfig.RESULTS_DIR if args.real_data else config.RESULTS_DIR
    file_prefix = "real_data_comparison" if args.real_data else "baseline_comparison"

    out_path = results_dir / f"{file_prefix}.csv"
    table.to_csv(out_path)
    with open(results_dir / f"{file_prefix}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu kết quả vào: {out_path}")


if __name__ == "__main__":
    main()
