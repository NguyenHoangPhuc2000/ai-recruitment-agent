"""
main.py
========
Diem vao (entrypoint) cua tool. Chi lo viec:
  1. Doc tham so dong lenh (CLI)
  2. Doc CSV an toan
  3. Goi cac module con (tokenizer_utils, token_stats, report) theo dung thu tu
Khong chua logic nghiep vu - de xem tung buoc lam gi, mo file tuong ung.

Chay:
    python main.py --input Resume.csv --output token_analysis_report.md
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from config import CATEGORY_COLUMN, DEFAULT_INPUT_PATH, DEFAULT_OUTPUT_PATH, ID_COLUMN, TEXT_COLUMN
from tokenizer_utils import load_bge_m3_tokenizer
from token_stats import compute_corpus_stats, process_dataframe
from report import write_markdown_report


def load_csv_safely(input_path: str) -> pd.DataFrame:
    """Doc file CSV voi xu ly an toan encoding utf-8 hoac latin-1."""
    try:
        return pd.read_csv(input_path, encoding="utf-8")
    except UnicodeDecodeError:
        print("[WARN] utf-8 that bai, thu lai voi encoding latin-1 ...", file=sys.stderr)
        return pd.read_csv(input_path, encoding="latin-1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phan tich token BAAI/bge-m3 cho Resume.csv")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Duong dan file Resume.csv")
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT_PATH, help="Duong dan file bao cao Markdown"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not Path(args.input).exists():
        raise FileNotFoundError(f"Khong tim thay file: {args.input}")

    print(f"[INFO] Dang doc du lieu tu: {args.input}")
    df = load_csv_safely(args.input)

    missing_cols = {TEXT_COLUMN, CATEGORY_COLUMN, ID_COLUMN} - set(df.columns)
    if missing_cols:
        raise ValueError(f"Thieu cac cot bat buoc trong CSV: {missing_cols}")

    tokenizer = load_bge_m3_tokenizer()

    results = process_dataframe(df, tokenizer)
    if not results:
        raise RuntimeError("Khong co dong du lieu hop le nao de thong ke.")

    corpus_stats = compute_corpus_stats(results)
    write_markdown_report(args.output, corpus_stats, results)

    print("\n[SUMMARY]")
    print(f"  Total rows        : {corpus_stats.total_rows}")
    print(f"  Mean tokens        : {corpus_stats.mean_tokens:.2f}")
    print(f"  Max tokens         : {corpus_stats.max_tokens}")
    print(f"  Exceeds 8192 token : {corpus_stats.exceeds_8192_count}")


if __name__ == "__main__":
    main()
