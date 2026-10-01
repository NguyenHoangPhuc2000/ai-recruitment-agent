"""
real_data_loader.py
----------------------
Dựng RetrievalGroup từ DATA THẬT (thay cho data_loader.py vốn cần dataset
dạng (resume_text, job_description_text, label) có sẵn cặp và nhãn).

Bài toán ở đây KHÁC bài toán dataset HuggingFace gốc:
  - 100 CV thật (PDF) không được ghép cặp sẵn với JD nào, không có nhãn fit.
  - JD thật lấy từ Postgres (bảng job_postings) — không có cột category.
  - => Coi là retrieval KHÔNG GIÁM SÁT: mỗi CV là 1 query, pool candidate là
    JD lấy mẫu từ Postgres, relevance nhị phân suy ra bằng cách khớp keyword
    ngành nghề (tên thư mục CV) với title của JD ("weak/proxy label").

GIỚI HẠN CẦN GHI RÕ TRONG BÁO CÁO (đã thống nhất với người dùng):
  "Relevance là proxy theo category (suy từ keyword trong title JD, không
   phải nhãn fit thật). Chỉ dùng để so sánh TƯƠNG ĐỐI giữa Baseline 1 và
   Baseline 2 trên cùng 1 pool JD — không phản ánh chất lượng match tuyệt
   đối, và không nên dùng để báo cáo 'hệ thống đạt Precision@5 = X%' như một
   con số tuyệt đối đáng tin."

Cách dùng:
    from real_data_loader import build_real_retrieval_groups

    groups = build_real_retrieval_groups()
"""

from __future__ import annotations

import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pdfplumber

import real_config as rconfig
from data_loader import RetrievalGroup

# Cho phép import src/embeddings/config.py (settings.database_url) mà không
# cần cài lại package — thêm thư mục embeddings/ vào sys.path.
_EMBEDDINGS_DIR = rconfig.SRC_DIR / "embeddings"
if str(_EMBEDDINGS_DIR) not in sys.path:
    sys.path.insert(0, str(_EMBEDDINGS_DIR))


@dataclass
class RealCV:
    """1 CV thật đã đọc từ PDF."""

    pdf_path: Path
    category: str  # tên thư mục ngành, VD: "ACCOUNTANT"
    text: str


@dataclass
class RealJD:
    """1 JD thật lấy từ Postgres."""

    job_id: str
    title: str
    description: str

    @property
    def text(self) -> str:
        # Ghép title + description làm văn bản JD đầy đủ, khớp với cách
        # trigger FTS trong db.py cũng ghép title (weight A) + description (B).
        return f"{self.title}\n\n{self.description}"


# ---------------------------------------------------------------------------
# 1. Đọc 100 CV thật (PDF), rải đều theo ngành — tái dùng đúng logic đã có
#    trong cv_processing_pipeline notebook (stratified sampling).
# ---------------------------------------------------------------------------

def _find_pdf_files(folder_path: Path) -> List[Path]:
    return sorted(folder_path.rglob("*.pdf"))


def _sample_cv_paths_stratified(
    data_dir: Path,
    sample_size: int = rconfig.CV_SAMPLE_SIZE,
    seed: int = rconfig.RANDOM_SEED,
) -> List[Path]:
    """Lấy mẫu CV rải đều theo từng thư mục ngành (giống notebook gốc)."""
    if not data_dir.is_dir():
        raise NotADirectoryError(
            f"Không tìm thấy thư mục CV thật: {data_dir}. "
            f"Kiểm tra lại src/db/data/data/ có đủ các thư mục ngành không."
        )

    rng = random.Random(seed)
    groups: Dict[str, List[Path]] = {}
    for entry in sorted(os.listdir(data_dir)):
        entry_path = data_dir / entry
        if entry_path.is_dir():
            pdfs = _find_pdf_files(entry_path)
            if pdfs:
                groups[entry] = pdfs

    if not groups:
        raise FileNotFoundError(f"Không tìm thấy file PDF nào trong {data_dir}")

    all_pdfs = [p for pdfs in groups.values() for p in pdfs]
    if sample_size >= len(all_pdfs):
        return sorted(all_pdfs)

    n_groups = len(groups)
    quota_per_group = -(-sample_size // n_groups)  # ceil division

    selected: List[Path] = []
    for pdfs in groups.values():
        take = min(quota_per_group, len(pdfs))
        selected.extend(rng.sample(pdfs, take))

    if len(selected) < sample_size:
        remaining = [p for p in all_pdfs if p not in set(selected)]
        need = sample_size - len(selected)
        selected.extend(rng.sample(remaining, min(need, len(remaining))))

    if len(selected) > sample_size:
        selected = rng.sample(selected, sample_size)

    return sorted(selected)


def _read_pdf_text(pdf_path: Path) -> str:
    with pdfplumber.open(str(pdf_path)) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n".join(pages).strip()


def load_real_cvs(
    data_dir: Path = rconfig.CV_DATA_DIR,
    sample_size: int = rconfig.CV_SAMPLE_SIZE,
    seed: int = rconfig.RANDOM_SEED,
) -> List[RealCV]:
    """Đọc mẫu 100 CV thật (PDF), rải đều theo ngành, trả về text đã extract.

    File PDF lỗi/không đọc được text sẽ bị bỏ qua (in cảnh báo), KHÔNG làm
    dừng cả batch — giống chiến lược trong notebook gốc.
    """
    pdf_paths = _sample_cv_paths_stratified(data_dir, sample_size, seed)
    print(f"Đã lấy mẫu {len(pdf_paths)} CV thật (rải đều theo ngành) từ {data_dir}")

    cvs: List[RealCV] = []
    for i, pdf_path in enumerate(pdf_paths, start=1):
        category = pdf_path.parent.name
        try:
            text = _read_pdf_text(pdf_path)
            if not text:
                print(f"  [{i}/{len(pdf_paths)}] Bỏ qua (không đọc được text): {pdf_path.name}")
                continue
            cvs.append(RealCV(pdf_path=pdf_path, category=category, text=text))
        except Exception as e:
            print(f"  [{i}/{len(pdf_paths)}] Lỗi đọc PDF {pdf_path.name}: {e}")

    print(f"Đã đọc thành công {len(cvs)}/{len(pdf_paths)} CV thật.")
    return cvs


# ---------------------------------------------------------------------------
# 2. Lấy JD thật từ Postgres (bảng job_postings)
# ---------------------------------------------------------------------------

def load_real_jds(pool_size: int = rconfig.JD_POOL_SIZE, seed: int = rconfig.RANDOM_SEED) -> List[RealJD]:
    """Lấy mẫu ngẫu nhiên `pool_size` JD từ bảng job_postings trong Postgres.

    Dùng psycopg2 trực tiếp (không qua embeddings/db.py) vì ta chỉ cần đọc
    title/description thô — không cần các hàm quản lý index/table ở đó.
    ORDER BY random() với seed cố định qua setseed() để có thể tái lập kết
    quả giữa các lần chạy (yêu cầu tường minh vì tránh baseline "may rủi").
    """
    import importlib.util

    import psycopg2

    _embeddings_config_path = _EMBEDDINGS_DIR / 'config.py'
    _spec = importlib.util.spec_from_file_location('embeddings_db_config', str(_embeddings_config_path))
    _embeddings_config = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_embeddings_config)
    settings = _embeddings_config.settings

    conn = psycopg2.connect(settings.database_url, connect_timeout=10)
    try:
        cur = conn.cursor()
        # setseed() nhận giá trị trong [-1, 1] — chuẩn hoá seed int về khoảng đó.
        normalized_seed = (seed % 1000) / 1000.0
        cur.execute("SELECT setseed(%s);", (normalized_seed,))
        cur.execute(
            """
            SELECT job_id, title, description
            FROM job_postings
            WHERE title IS NOT NULL AND description IS NOT NULL
            ORDER BY random()
            LIMIT %s;
            """,
            (pool_size,),
        )
        rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()

    jds = [RealJD(job_id=r[0], title=r[1], description=r[2]) for r in rows]
    print(f"Đã lấy {len(jds)} JD thật từ Postgres (bảng job_postings).")
    return jds


# ---------------------------------------------------------------------------
# 3. Relevance = weak label theo keyword ngành (title JD chứa keyword ngành CV)
# ---------------------------------------------------------------------------

def _is_relevant_by_category(jd_title: str, category: str) -> bool:
    keywords = rconfig.CATEGORY_KEYWORDS.get(category, [])
    title_lower = jd_title.lower()
    return any(kw in title_lower for kw in keywords)


# ---------------------------------------------------------------------------
# 4. Build RetrievalGroup: mỗi CV = 1 query, pool = TOÀN BỘ JD đã lấy mẫu
# ---------------------------------------------------------------------------

def build_real_retrieval_groups(
    cv_sample_size: int = rconfig.CV_SAMPLE_SIZE,
    jd_pool_size: int = rconfig.JD_POOL_SIZE,
    seed: int = rconfig.RANDOM_SEED,
) -> List[RetrievalGroup]:
    """Dựng list RetrievalGroup từ 100 CV thật (query) x pool JD thật (candidate).

    Khác với data_loader.build_retrieval_groups() (mỗi query chỉ có 1 JD
    "đúng" + N JD nhiễu): ở đây KHÔNG có JD "đúng" nào được biết trước, nên
    toàn bộ pool JD (jd_pool_size dòng) được dùng làm candidate chung cho
    MỌI CV — mỗi baseline tự xếp hạng lại pool này theo từng query.
    """
    cvs = load_real_cvs(sample_size=cv_sample_size, seed=seed)
    jds = load_real_jds(pool_size=jd_pool_size, seed=seed)

    if not jds:
        raise RuntimeError(
            "Không lấy được JD nào từ Postgres — kiểm tra kết nối DB "
            "(.env: DB_HOST/DB_PORT/DB_NAME) và bảng job_postings có dữ liệu chưa."
        )

    candidate_texts = [jd.text for jd in jds]

    groups: List[RetrievalGroup] = []
    relevant_counts: List[int] = []
    for cv in cvs:
        relevance = [
            1 if _is_relevant_by_category(jd.title, cv.category) else 0
            for jd in jds
        ]
        relevant_counts.append(sum(relevance))
        groups.append(
            RetrievalGroup(
                query_text=cv.text,
                candidate_texts=candidate_texts,
                relevance=relevance,
            )
        )

    # Cảnh báo sớm nếu 1 CV không có JD relevant nào trong pool (Recall/HitRate
    # của nó sẽ luôn = 0 — không phải lỗi baseline, mà do pool JD không có
    # ngành đó / keyword không khớp title).
    zero_relevant = sum(1 for c in relevant_counts if c == 0)
    if zero_relevant:
        print(
            f"[Cảnh báo] {zero_relevant}/{len(groups)} CV không có JD nào "
            f"'relevant' (cùng ngành theo keyword) trong pool {jd_pool_size} JD đã lấy mẫu. "
            f"Recall/HitRate của các CV này sẽ luôn = 0 — không phải lỗi baseline."
        )

    avg_relevant = sum(relevant_counts) / len(relevant_counts) if relevant_counts else 0
    print(
        f"Đã dựng {len(groups)} retrieval group thật "
        f"(trung bình {avg_relevant:.1f} JD relevant / {jd_pool_size} JD trong pool mỗi query)."
    )
    return groups


if __name__ == "__main__":
    # Smoke test nhỏ: chỉ lấy 5 CV + 50 JD để kiểm tra nhanh pipeline chạy được,
    # không cần chờ encode toàn bộ 100 CV x 500 JD.
    groups = build_real_retrieval_groups(cv_sample_size=5, jd_pool_size=50)
    for g in groups[:2]:
        print("\n--- Query CV (300 ký tự đầu) ---")
        print(g.query_text[:300])
        print(f"Số candidate: {len(g.candidate_texts)}, số relevant: {sum(g.relevance)}")
