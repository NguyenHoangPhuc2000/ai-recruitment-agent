"""
data_loader.py
---------------
Tải dataset job postings thô từ Kaggle. Tách riêng khỏi bước làm sạch
(preprocessing.py) để có thể cache/tái sử dụng dữ liệu thô mà không
cần tải lại mỗi lần chạy.
"""

import os

import kagglehub
import pandas as pd

from config import settings


def load_raw_job_postings() -> pd.DataFrame:
    """Tương đương cell 8 của notebook gốc: tải dataset LinkedIn Job
    Postings (hoặc dataset khác cấu hình qua KAGGLE_DATASET_SLUG) và
    đọc file postings.csv thành DataFrame."""
    path = kagglehub.dataset_download(settings.kaggle_dataset_slug)
    df = pd.read_csv(os.path.join(path, "postings.csv"))
    print(f"Đã tải dữ liệu thành công. Kích thước ban đầu: {df.shape}")
    return df
