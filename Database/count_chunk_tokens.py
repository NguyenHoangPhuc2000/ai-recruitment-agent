"""
count_chunk_tokens.py
========================
Dem token THAT (dung tokenizer cua bge-m3) tren tung CHUNK - sau khi da
chay ca 2 lop phong thu cua pipeline:
    LOP 1: RecursiveCharacterTextSplitter (separators da dieu chinh)
    LOP 2: merge_small_chunks() (gop cac chunk mo coi < 50 token)

Ban truoc cua script nay chi dem token SAU LOP 1 (truoc khi merge), nen
khong phan anh dung so chunk/token se thuc su duoc embed vao Qdrant. Ban
nay dem token o dung buoc CUOI CUNG truoc khi embed - giong het thu tu
xu ly trong main() cua build_resume_vectorstore.py - de bao cao phan anh
chinh xac nhung gi se duoc dua vao vector store.

Tai su dung truc tiep tu build_resume_vectorstore.py:
    load_dataframe, build_documents, chunk_documents,
    merge_small_chunks, load_merge_tokenizer
de dam bao khong bi lech logic giua 2 script.

Cai dat:
    pip install pandas transformers torch tqdm langchain langchain-text-splitters

Chay:
    python count_chunk_tokens.py --input Resume.csv --output chunk_token_report.md
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from build_resume_vectorstore import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    MAX_MERGED_CHUNK_TOKENS,
    MIN_CHUNK_TOKENS,
    build_documents,
    chunk_documents,
    load_dataframe,
    load_merge_tokenizer,
    merge_small_chunks,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MAX_CONTEXT_TOKENS = 8192
# Nguong tham khao cho CHUNK (khong phai nguong context window).
CHUNK_THRESHOLDS = [128, 256, 512, 1024]


def count_tokens_per_chunk(chunks: list, tokenizer) -> pd.DataFrame:
    """Dem token that cho tung chunk (page_content) bang tokenizer bge-m3."""
    rows = []
    for chunk in tqdm(chunks, desc="Counting tokens per chunk"):
        char_count = len(chunk.page_content)
        token_ids = tokenizer.encode(chunk.page_content, add_special_tokens=True)
        token_count = len(token_ids)
        rows.append(
            {
                "id": chunk.metadata.get("id"),
                "category": chunk.metadata.get("category"),
                "char_count": char_count,
                "token_count": token_count,
                "compression_ratio": char_count / token_count if token_count else 0.0,
                "exceeds_context": token_count > MAX_CONTEXT_TOKENS,
                "below_min": token_count < MIN_CHUNK_TOKENS,
            }
        )
    return pd.DataFrame(rows)


def render_overview_table(df: pd.DataFrame) -> str:
    tokens = df["token_count"]
    rows = [
        ("Tong so chunk (sau khi merge)", f"{len(df):,}"),
        ("Tong so token (tat ca chunk)", f"{int(tokens.sum()):,}"),
        ("Token trung binh / chunk (Mean)", f"{tokens.mean():.2f}"),
        ("Token nho nhat (Min)", f"{int(tokens.min()):,}"),
        ("Token lon nhat (Max)", f"{int(tokens.max()):,}"),
        ("Trung vi (Median)", f"{tokens.median():.2f}"),
        ("Phan vi P95", f"{tokens.quantile(0.95):.2f}"),
        ("Phan vi P99", f"{tokens.quantile(0.99):.2f}"),
        ("Ty le nen ky tu/token trung binh", f"{df['compression_ratio'].mean():.2f}"),
    ]
    header = "| Chi so | Gia tri |\n|---|---|\n"
    return header + "\n".join(f"| {k} | {v} |" for k, v in rows)


def render_threshold_table(df: pd.DataFrame) -> str:
    total = len(df)
    header = "| Nguong token / chunk | So luong chunk <= nguong | Ty le (%) |\n|---|---|---|\n"
    rows = []
    for threshold in CHUNK_THRESHOLDS:
        count = int((df["token_count"] <= threshold).sum())
        pct = 100 * count / total if total else 0
        rows.append(f"| <= {threshold} token | {count:,} | {pct:.1f}% |")
    exceeds = int(df["exceeds_context"].sum())
    exceed_pct = 100 * exceeds / total if total else 0
    rows.append(
        f"| **> {MAX_CONTEXT_TOKENS:,} token (vuot context bge-m3)** | "
        f"**{exceeds:,}** | **{exceed_pct:.1f}%** |"
    )
    return header + "\n".join(rows)


def render_merge_validation(df: pd.DataFrame) -> str:
    """
    Kiem tra rieng ket qua cua buoc merge_small_chunks(): con bao nhieu
    chunk van duoi MIN_CHUNK_TOKENS (le ra phai gan ve 0 hoac rat it -
    chi con sot lai trong truong hop dac biet, vi du 1 CV chi co dung 1
    chunk duy nhat va no von da nho), va co chunk nao vuot
    MAX_MERGED_CHUNK_TOKENS do gop qua tay khong (le ra khong bao gio xay
    ra, vi ham merge_small_chunks() luon kiem tra truoc khi gop).
    """
    total = len(df)
    below_min = int(df["below_min"].sum())
    below_min_pct = 100 * below_min / total if total else 0
    over_max_merge = int((df["token_count"] > MAX_MERGED_CHUNK_TOKENS).sum())

    lines = [
        f"- Nguong merge dang dung: `MIN_CHUNK_TOKENS={MIN_CHUNK_TOKENS}`, "
        f"`MAX_MERGED_CHUNK_TOKENS={MAX_MERGED_CHUNK_TOKENS}`.",
        f"- Con **{below_min:,} chunk ({below_min_pct:.1f}%)** van duoi nguong "
        f"{MIN_CHUNK_TOKENS} token sau khi merge.",
    ]

    if below_min == 0:
        lines.append("  → Tot: khong con chunk mo coi nao sot lai.")
    else:
        lines.append(
            "  → Cac chunk nay thuong la truong hop 1 CV chi tach ra DUY NHAT "
            "1 chunk (khong co chunk lien ke nao trong cung CV de gop vao), "
            "hoac gop se vuot MAX_MERGED_CHUNK_TOKENS nen bi giu rieng - "
            "chap nhan duoc, khong con cach nao gop an toan hon."
        )

    lines.append(
        f"- So chunk vuot {MAX_MERGED_CHUNK_TOKENS} token (do merge tao ra): "
        f"**{over_max_merge:,}** (ky vong = 0, vi ham merge luon kiem tra "
        f"nguong nay truoc khi gop)."
    )

    return "\n".join(lines)


def render_preview_table(df: pd.DataFrame, n: int = 10) -> str:
    header = (
        "| ID | Category | Char Count | Token Count | Compression Ratio |\n"
        "|---|---|---|---|---|\n"
    )
    rows = []
    for _, r in df.head(n).iterrows():
        rows.append(
            f"| {r['id']} | {r['category']} | {int(r['char_count']):,} | "
            f"{int(r['token_count']):,} | {r['compression_ratio']:.2f} |"
        )
    return header + "\n".join(rows)


def build_sizing_note(df: pd.DataFrame) -> str:
    mean_ratio = df["compression_ratio"].mean()
    mean_tokens = df["token_count"].mean()
    max_tokens = df["token_count"].max()

    lines = [
        f"- `chunk_size` hien tai = **{CHUNK_SIZE} ky tu**, `chunk_overlap` = "
        f"**{CHUNK_OVERLAP} ky tu** (buoc chunk ban dau, truoc merge).",
        f"- Ty le nen ky tu/token thuc te do duoc tren toan bo chunk sau merge: "
        f"**{mean_ratio:.2f} ky tu/token**.",
        f"- Mean token/chunk sau merge: **{mean_tokens:.0f} token/chunk**.",
    ]

    if max_tokens > MAX_CONTEXT_TOKENS:
        lines.append(
            f"- ⚠️ Phat hien chunk co **{int(max_tokens):,} token**, VUOT nguong "
            f"context {MAX_CONTEXT_TOKENS:,} cua bge-m3."
        )
    else:
        lines.append(
            f"- Khong co chunk nao vuot nguong context {MAX_CONTEXT_TOKENS:,} "
            f"cua bge-m3 - an toan de embed."
        )

    return "\n".join(lines)


def write_report(df: pd.DataFrame, output_path: str) -> None:
    report = f"""# Phan tich Token tren tung Chunk (SAU KHI merge_small_chunks) - `{EMBEDDING_MODEL_NAME}`

Bao cao nay dem token bang tokenizer that cua bge-m3 tren tung chunk, o
DUNG buoc cuoi cung truoc khi embed (tuc la SAU CA 2 lop phong thu:
chunking voi separators moi + merge_small_chunks()) - phan anh chinh
xac nhung gi se thuc su duoc nap vao Qdrant.

## 1. Bang Thong ke Tong quan (theo Chunk, sau merge)

{render_overview_table(df)}

## 2. Phan phoi Token theo Nguong (theo Chunk)

{render_threshold_table(df)}

## 3. Kiem tra ket qua buoc merge_small_chunks()

{render_merge_validation(df)}

## 4. Bang Preview 10 chunk dau tien

{render_preview_table(df, n=10)}

## 5. Danh gia cau hinh chunk_size / chunk_overlap

{build_sizing_note(df)}
"""
    Path(output_path).write_text(report, encoding="utf-8")
    logger.info("Da ghi bao cao ra: %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dem token tren tung chunk (sau chunking + merge) cua Resume.csv"
    )
    parser.add_argument("--input", default="Resume.csv", help="Duong dan file Resume.csv")
    parser.add_argument(
        "--output", default="chunk_token_report.md", help="Duong dan file bao cao Markdown"
    )
    args = parser.parse_args()

    if not Path(args.input).exists():
        raise FileNotFoundError(f"Khong tim thay file: {args.input}")

    # Chay dung y het thu tu trong main() cua build_resume_vectorstore.py,
    # CHI TRU buoc embedding/Qdrant (khong can thiet cho muc dich dem token).
    df_raw = load_dataframe(args.input)
    documents = build_documents(df_raw)
    chunks = chunk_documents(documents)  # LOP 1
    logger.info("Sau chunking (LOP 1): %d chunk", len(chunks))

    tokenizer = load_merge_tokenizer()  # dung chung 1 tokenizer cho merge va dem token

    chunks = merge_small_chunks(chunks, tokenizer)  # LOP 2
    logger.info("Sau merge_small_chunks (LOP 2): %d chunk", len(chunks))

    chunk_stats_df = count_tokens_per_chunk(chunks, tokenizer)
    write_report(chunk_stats_df, args.output)

    print("\n[SUMMARY]")
    print(f"  Total chunks (sau merge) : {len(chunk_stats_df)}")
    print(f"  Mean tokens/chunk         : {chunk_stats_df['token_count'].mean():.2f}")
    print(f"  Max tokens/chunk          : {chunk_stats_df['token_count'].max()}")
    print(f"  Chunk con duoi {MIN_CHUNK_TOKENS} token    : {int(chunk_stats_df['below_min'].sum())}")
    print(f"  Exceeds 8192 token        : {int(chunk_stats_df['exceeds_context'].sum())}")


if __name__ == "__main__":
    main()
