"""
token_stats.py
================
Tinh toan chi so token: theo tung dong (RowTokenStats) va tong hop
toan bo tap du lieu (CorpusStats). Day la phan logic "loi" cua tool,
tach rieng de de viet unit test doc lap voi I/O (doc CSV, ghi Markdown).
"""

import sys
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
from tqdm import tqdm

from config import (
    CATEGORY_COLUMN,
    CONTEXT_THRESHOLDS,
    ID_COLUMN,
    MAX_CONTEXT_TOKENS,
    TEXT_COLUMN,
)
from text_cleaning import clean_text


@dataclass
class RowTokenStats:
    """Ket qua tinh toan token cho 1 dong du lieu CV."""

    id: str
    category: str
    char_count_raw: int
    char_count_clean: int
    word_count: int
    token_count: int
    compression_ratio: float  # char_count_clean / token_count
    exceeds_context: bool


@dataclass
class CorpusStats:
    """Thong ke tong hop cho toan bo tap du lieu."""

    total_rows: int
    total_tokens: int
    mean_tokens: float
    min_tokens: int
    max_tokens: int
    median_tokens: float
    p95_tokens: float
    p99_tokens: float
    threshold_counts: dict = field(default_factory=dict)
    exceeds_8192_count: int = 0


def compute_row_stats(row: pd.Series, tokenizer) -> Optional[RowTokenStats]:
    """
    Tinh cac chi so token cho 1 dong du lieu.
    Tra ve None neu dong khong co van ban hop le (NaN/rong) sau khi lam sach,
    de loai bo khoi thong ke ma khong lam crash chuong trinh.
    """
    raw_text = row.get(TEXT_COLUMN)
    cleaned = clean_text(raw_text)

    if not cleaned:
        return None

    char_count_raw = len(str(raw_text)) if pd.notna(raw_text) else 0
    char_count_clean = len(cleaned)
    word_count = len(cleaned.split())

    # add_special_tokens=True de tinh dung so token thuc te se duoc dua vao
    # model embedding (bao gom cac token dac biet nhu [CLS]/[SEP])
    token_ids = tokenizer.encode(cleaned, add_special_tokens=True)
    token_count = len(token_ids)

    compression_ratio = char_count_clean / token_count if token_count > 0 else 0.0
    exceeds_context = token_count > MAX_CONTEXT_TOKENS

    category = str(row.get(CATEGORY_COLUMN, "UNKNOWN"))
    record_id = str(row.get(ID_COLUMN, "UNKNOWN"))

    return RowTokenStats(
        id=record_id,
        category=category,
        char_count_raw=char_count_raw,
        char_count_clean=char_count_clean,
        word_count=word_count,
        token_count=token_count,
        compression_ratio=compression_ratio,
        exceeds_context=exceeds_context,
    )


def process_dataframe(df: pd.DataFrame, tokenizer) -> list[RowTokenStats]:
    """Lap qua toan bo dataframe va tinh token stats cho tung dong."""
    results: list[RowTokenStats] = []
    skipped = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Tokenizing CVs"):
        try:
            stats = compute_row_stats(row, tokenizer)
            if stats is None:
                skipped += 1
                continue
            results.append(stats)
        except Exception as exc:  # bao ve pipeline khoi 1 dong loi lam sap toan bo
            skipped += 1
            print(f"[WARN] Bo qua ID={row.get(ID_COLUMN, '?')} do loi: {exc}", file=sys.stderr)

    if skipped:
        print(f"[INFO] Da bo qua {skipped} dong (rong/NaN/loi xu ly).")

    return results


def compute_corpus_stats(results: list[RowTokenStats]) -> CorpusStats:
    """Tong hop thong ke phan phoi token tren toan bo ket qua tung dong."""
    token_counts = pd.Series([r.token_count for r in results])

    threshold_counts = {
        threshold: int((token_counts <= threshold).sum()) for threshold in CONTEXT_THRESHOLDS
    }
    exceeds_8192_count = int((token_counts > MAX_CONTEXT_TOKENS).sum())

    return CorpusStats(
        total_rows=len(results),
        total_tokens=int(token_counts.sum()),
        mean_tokens=float(token_counts.mean()),
        min_tokens=int(token_counts.min()),
        max_tokens=int(token_counts.max()),
        median_tokens=float(token_counts.median()),
        p95_tokens=float(token_counts.quantile(0.95)),
        p99_tokens=float(token_counts.quantile(0.99)),
        threshold_counts=threshold_counts,
        exceeds_8192_count=exceeds_8192_count,
    )
