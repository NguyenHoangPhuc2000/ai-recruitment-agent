"""
data_loader.py
---------------
Load dataset gốc (resume_text, job_description_text, label) và dựng lại thành
bài toán Retrieval: mỗi CV (query) được ghép với 1 pool candidate JD gồm:
  - JD "đúng" (ghép cùng dòng trong dataset gốc)  -> relevance = label gốc (0/1/2)
  - N JD "nhiễu" (negative) lấy random từ các dòng khác -> relevance = 0

Dùng chung cho baseline1_lexical.py, baseline2_semantic.py, run_compare.py.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd

import config


@dataclass
class RetrievalGroup:
    """1 query CV cùng pool candidate JD của nó (candidate_texts[i] <-> relevance[i])."""

    query_text: str
    candidate_texts: List[str]
    relevance: List[int]


def load_dataset(
    csv_path: Optional[str] = None,
    hf_dataset_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Đọc dataset (resume_text, job_description_text, label) từ:
      - file CSV/parquet cục bộ (csv_path), hoặc
      - HuggingFace Hub (hf_dataset_name) - cần internet + `pip install datasets`.
    """
    if csv_path:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {path}")
        df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    elif hf_dataset_name:
        try:
            from datasets import load_dataset as hf_load_dataset
        except ImportError as e:
            raise ImportError(
                "Cần cài `pip install datasets` để tải dataset từ HuggingFace."
            ) from e
        ds = hf_load_dataset(hf_dataset_name, split="train")
        df = ds.to_pandas()
    else:
        raise ValueError("Phải truyền csv_path hoặc hf_dataset_name.")

    required_cols = [config.COLUMN_RESUME, config.COLUMN_JD, config.COLUMN_LABEL]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Dataset thiếu cột {missing}. Cột hiện có: {list(df.columns)}. "
            f"Chỉnh COLUMN_RESUME / COLUMN_JD / COLUMN_LABEL trong config.py cho khớp."
        )

    df = df[required_cols].dropna().reset_index(drop=True)
    return df


def make_synthetic_dataset(n: int = 200) -> pd.DataFrame:
    """Sinh dataset giả lập (không cần mạng/GPU) để smoke-test pipeline."""
    rng = random.Random(config.RANDOM_SEED)
    skills = [
        "Python", "SQL", "Java", "React", "kế toán", "marketing", "bán hàng",
        "thiết kế đồ họa", "quản lý dự án", "phân tích dữ liệu", "tiếng Anh", "logistics",
    ]

    rows = []
    for i in range(n):
        cv_skills = rng.sample(skills, k=rng.randint(2, 4))
        jd_skills = rng.sample(skills, k=rng.randint(2, 4))
        overlap = len(set(cv_skills) & set(jd_skills))
        label = 2 if overlap >= 2 else (1 if overlap == 1 else 0)
        rows.append(
            {
                config.COLUMN_RESUME: f"Ứng viên {i} có kinh nghiệm: {', '.join(cv_skills)}.",
                config.COLUMN_JD: f"Job {i} yêu cầu kỹ năng: {', '.join(jd_skills)}.",
                config.COLUMN_LABEL: label,
            }
        )
    return pd.DataFrame(rows)


def build_retrieval_groups(
    df: pd.DataFrame,
    num_negatives: int = config.NUM_NEGATIVES_PER_QUERY,
) -> List[RetrievalGroup]:
    """
    Với mỗi dòng (CV, JD_đúng, label) trong df, dựng 1 RetrievalGroup:
      - candidate JD "đúng" cùng dòng   -> relevance = label gốc
      - num_negatives JD random từ các dòng KHÁC -> relevance = 0
    Thứ tự candidate được shuffle để tránh bias vị trí (baseline không được
    "ăn gian" nhờ JD đúng luôn ở vị trí đầu).
    """
    rng = random.Random(config.RANDOM_SEED)
    n = len(df)
    resumes = df[config.COLUMN_RESUME].tolist()
    jds = df[config.COLUMN_JD].tolist()
    labels = df[config.COLUMN_LABEL].tolist()

    groups: List[RetrievalGroup] = []
    for i in range(n):
        other_idx = [j for j in range(n) if j != i]
        k = min(num_negatives, len(other_idx))
        negative_idx = rng.sample(other_idx, k=k) if k > 0 else []

        candidate_texts = [jds[i]] + [jds[j] for j in negative_idx]
        relevance = [int(labels[i])] + [0] * len(negative_idx)

        order = list(range(len(candidate_texts)))
        rng.shuffle(order)
        candidate_texts = [candidate_texts[o] for o in order]
        relevance = [relevance[o] for o in order]

        groups.append(
            RetrievalGroup(
                query_text=resumes[i],
                candidate_texts=candidate_texts,
                relevance=relevance,
            )
        )

    return groups
