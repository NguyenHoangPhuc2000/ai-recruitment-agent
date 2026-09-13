"""
preprocessing.py
------------------
Làm sạch dữ liệu thô (HTML stripping, chuẩn hóa khoảng trắng) và ghép
các trường liên quan (mô tả, lương, địa điểm, loại hình làm việc)
thành một đoạn văn bản duy nhất dùng để tạo embedding.
"""

import re
import warnings

import pandas as pd
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)


def clean_text(text) -> str:
    """Tương đương hàm clean_text() ở cell 9: bóc tách HTML tag và
    chuẩn hóa khoảng trắng thừa."""
    if pd.isna(text):
        return ""
    soup = BeautifulSoup(text, "html.parser")
    text = soup.get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()


def clean_job_postings(df: pd.DataFrame) -> pd.DataFrame:
    """Tương đương phần còn lại của cell 9: loại bỏ các dòng thiếu
    experience level quan trọng, áp dụng clean_text() cho description,
    và loại bỏ các dòng có mô tả rỗng sau khi làm sạch."""
    processed_df = df.dropna(subset=["formatted_experience_level"]).copy()
    processed_df["cleaned_description"] = processed_df["description"].apply(clean_text)
    processed_df = processed_df[processed_df["cleaned_description"] != ""].reset_index(
        drop=True
    )
    print(f"Kích thước dữ liệu sau khi làm sạch: {len(processed_df)}")
    return processed_df


def create_combined_text(row: pd.Series) -> str:
    """Tương đương hàm create_combined_text() ở cell 11: ghép mô tả
    công việc cùng lương/địa điểm/loại hình làm việc (nếu có) thành
    một đoạn văn bản duy nhất — đây là văn bản thực sự được đưa vào
    mô hình embedding, không phải chỉ riêng mô tả công việc."""
    parts = [row["cleaned_description"]]
    if pd.notna(row["normalized_salary"]):
        parts.append(f"Mức lương: {row['normalized_salary']} {row['currency']} ({row['pay_period']})")
    if pd.notna(row["location"]):
        parts.append(f"Địa điểm: {row['location']}")
    if pd.notna(row["formatted_work_type"]):
        parts.append(f"Loại hình làm việc: {row['formatted_work_type']}")
    return ". ".join(parts)


def add_combined_text_column(df: pd.DataFrame) -> pd.DataFrame:
    """Tương đương phần apply() ở cell 11."""
    df = df.copy()
    df["combined_text_for_embedding"] = df.apply(create_combined_text, axis=1)
    return df
