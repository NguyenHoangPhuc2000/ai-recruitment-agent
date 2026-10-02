"""
report.py
==========
Sinh noi dung bao cao Markdown (bang thong ke, bang nguong ngu canh,
bang preview, va de xuat ky thuat) tu ket qua da tinh trong token_stats.py.
Tach rieng ra file nay vi day thuan tuy la logic "trinh bay" (presentation) -
neu sau nay muon doi sang xuat HTML/PDF thay vi Markdown, chi can them
1 file moi kieu report_html.py ma khong dong den logic tinh toan.
"""

from pathlib import Path

from config import MAX_CONTEXT_TOKENS, MODEL_NAME, CONTEXT_THRESHOLDS
from token_stats import CorpusStats, RowTokenStats


def build_chunking_recommendation(corpus: CorpusStats) -> str:
    """
    Tao loi khuyen ky thuat cho Chunking/Embedding dua tren phan phoi token
    thuc te vua tinh duoc (khong hardcode, phu thuoc du lieu dau vao).
    """
    lines = []

    if corpus.p95_tokens <= 512:
        lines.append(
            "- Phan lon CV (P95 <= 512 token) du ngan de embed nguyen van "
            "**khong can chunking**, hoac chi can 1 chunk duy nhat moi CV."
        )
        chunk_size = 512
    elif corpus.p95_tokens <= 2048:
        lines.append(
            "- Phan phoi token o muc trung binh (P95 <= 2048). De xuat "
            "**chunk_size ~ 512-768 token**, **chunk_overlap ~ 10-15%** "
            "(khoang 50-100 token) de giu ngu canh giua cac muc CV (Education, "
            "Experience, Skills) ma khong lam mat thong tin o ranh gioi chunk."
        )
        chunk_size = 640
    else:
        lines.append(
            "- Ton tai nhieu CV co do dai lon (P95 > 2048 token). De xuat "
            "**chunk_size ~ 800-1000 token**, **chunk_overlap ~ 100-150 token**, "
            "va uu tien chia theo ranh gioi muc (section) cua CV (Summary, "
            "Experience, Education, Skills) truoc khi chia theo ky tu/cau."
        )
        chunk_size = 900

    if corpus.exceeds_8192_count > 0:
        lines.append(
            f"- Co **{corpus.exceeds_8192_count} CV vuot qua nguong 8192 token** "
            "cua bge-m3. Bat buoc phai chunking cho cac ban ghi nay truoc khi "
            "embed, neu khong tokenizer/model se cat bot (truncate) noi dung "
            "va lam mat thong tin quan trong o cuoi CV."
        )
    else:
        lines.append(
            "- Khong co CV nao vuot qua nguong 8192 token cua bge-m3, nen ve ly "
            "thuyet co the embed nguyen van 1 CV/vector neu muon giu ngu canh "
            "toan cuc; tuy nhien chunking theo section van duoc khuyen nghi de "
            "tang do chinh xac khi tim kiem ngu nghia (semantic search) o muc "
            "chi tiet (vi du: tim ung vien theo 1 ky nang cu the)."
        )

    lines.append(
        f"- **Goi y cau hinh:** `chunk_size = {chunk_size}`, "
        f"`chunk_overlap = {int(chunk_size * 0.15)}` (~15%), uu tien tach theo "
        "ranh gioi doan/section truoc, roi moi den cau, cuoi cung moi tach theo "
        "ky tu (giong logic `RecursiveCharacterTextSplitter` cua LangChain)."
    )

    return "\n".join(lines)


def render_overview_table(corpus: CorpusStats) -> str:
    rows = [
        ("Tong so dong du lieu (CV hop le)", f"{corpus.total_rows:,}"),
        ("Tong so token toan bo tap du lieu", f"{corpus.total_tokens:,}"),
        ("Token trung binh (Mean)", f"{corpus.mean_tokens:.2f}"),
        ("Token nho nhat (Min)", f"{corpus.min_tokens:,}"),
        ("Token lon nhat (Max)", f"{corpus.max_tokens:,}"),
        ("Trung vi (Median)", f"{corpus.median_tokens:.2f}"),
        ("Phan vi P95", f"{corpus.p95_tokens:.2f}"),
        ("Phan vi P99", f"{corpus.p99_tokens:.2f}"),
    ]
    header = "| Chi so | Gia tri |\n|---|---|\n"
    body = "\n".join(f"| {label} | {value} |" for label, value in rows)
    return header + body


def render_threshold_table(corpus: CorpusStats) -> str:
    header = "| Nguong token | So luong CV <= nguong | Ty le (%) |\n|---|---|---|\n"
    rows = []
    for threshold in CONTEXT_THRESHOLDS:
        count = corpus.threshold_counts[threshold]
        pct = 100 * count / corpus.total_rows if corpus.total_rows else 0
        rows.append(f"| <= {threshold:,} token | {count:,} | {pct:.1f}% |")
    if corpus.total_rows:
        exceed_pct = 100 * corpus.exceeds_8192_count / corpus.total_rows
        rows.append(
            f"| **> {MAX_CONTEXT_TOKENS:,} token (vuot nguong bge-m3)** | "
            f"**{corpus.exceeds_8192_count:,}** | **{exceed_pct:.1f}%** |"
        )
    else:
        rows.append(f"| > {MAX_CONTEXT_TOKENS:,} token | 0 | 0% |")
    return header + "\n".join(rows)


def render_preview_table(results: list[RowTokenStats], n: int = 10) -> str:
    header = (
        "| ID | Category | Char Count (Clean) | Word Count | Token Count | "
        "Exceeds 8192? |\n|---|---|---|---|---|---|\n"
    )
    rows = []
    for r in results[:n]:
        rows.append(
            f"| {r.id} | {r.category} | {r.char_count_clean:,} | "
            f"{r.word_count:,} | {r.token_count:,} | "
            f"{'Co' if r.exceeds_context else 'Khong'} |"
        )
    return header + "\n".join(rows)


def write_markdown_report(
    output_path: str,
    corpus: CorpusStats,
    results: list[RowTokenStats],
) -> None:
    report = f"""# Phan tich Thong ke Token Input - Dataset Resume (`{MODEL_NAME}`)

## 1. Bang Thong ke Tong quan

{render_overview_table(corpus)}

## 2. Danh gia Nguong Ngu canh (Context Window Thresholds)

Tokenizer cua `{MODEL_NAME}` ho tro toi da **{MAX_CONTEXT_TOKENS:,} token**.

{render_threshold_table(corpus)}

## 3. Bang Preview 10 dong dau tien

{render_preview_table(results, n=10)}

## 4. De xuat ky thuat cho khau Chunking/Embedding

{build_chunking_recommendation(corpus)}
"""

    Path(output_path).write_text(report, encoding="utf-8")
    print(f"[INFO] Da ghi bao cao ra: {output_path}")
