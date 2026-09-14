"""
ingestion.py
-------------
Nạp dữ liệu job postings (đã làm sạch + có combined_text_for_embedding)
vào PostgreSQL theo từng batch, kèm embedding sinh ra tại chỗ. Hỗ trợ
"resume": nếu quá trình bị gián đoạn giữa chừng, lần chạy sau sẽ tự
động bỏ qua các job_id đã có trong DB thay vì nạp lại từ đầu.

Đã cập nhật theo notebook mới nhất (cell 15):
- Dùng `execute_values()` (insert hàng loạt theo batch) thay vì loop
  `execute()` từng dòng — nhanh hơn đáng kể với batch lớn.
- Dùng `encode_documents()` (embedding.py) — tự động normalize_embeddings
  để khớp với cosine distance dùng ở search.py.
"""

import gc

import pandas as pd
import torch
from psycopg2.extras import execute_values
from tqdm import tqdm

from db import get_db_connection, get_existing_job_ids
from embedding import encode_documents, get_device


def insert_jobs_into_postgres_batches(
    df_full: pd.DataFrame,
    batch_size: int = 16,
    limit_records: int | None = None,
) -> None:
    """Tương đương hàm insert_jobs_into_postgres_batches() ở cell 15
    của notebook mới nhất: lọc bỏ job_id đã tồn tại, encode theo batch
    (BGE-M3, normalize_embeddings=True), INSERT hàng loạt bằng
    execute_values() với ON CONFLICT DO UPDATE, giải phóng bộ nhớ GPU
    định kỳ."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    conn = get_db_connection()
    if not conn:
        return

    cur = conn.cursor()

    print("Đang kiểm tra tiến độ nạp dữ liệu hiện tại từ Database...")
    existing_ids = get_existing_job_ids(conn)

    df_full = df_full.copy()
    df_full["job_id_str"] = df_full["job_id"].astype(str)
    df_to_insert = df_full[~df_full["job_id_str"].isin(existing_ids)].copy()

    if len(df_to_insert) == 0:
        print("Tất cả dữ liệu đã được nạp đầy đủ vào PostgreSQL! Không cần nạp thêm.")
        cur.close()
        conn.close()
        return

    insert_query = """
        INSERT INTO job_postings (job_id, title, company, experience, description, embedding)
        VALUES %s
        ON CONFLICT (job_id) DO UPDATE SET
            title = EXCLUDED.title,
            company = EXCLUDED.company,
            experience = EXCLUDED.experience,
            description = EXCLUDED.description,
            embedding = EXCLUDED.embedding;
    """

    df_subset = df_to_insert.head(limit_records) if limit_records else df_to_insert
    total_rows = len(df_subset)
    device = get_device()
    print(
        f"Còn lại {total_rows} bản ghi cần xử lý. Bắt đầu nạp vào PostgreSQL "
        f"theo từng lô {batch_size} dòng (Sử dụng {device.upper()})..."
    )

    try:
        for i in tqdm(range(0, total_rows, batch_size), desc="Tiến trình nạp DB"):
            batch_df = df_subset.iloc[i : i + batch_size]
            descriptions = batch_df["combined_text_for_embedding"].astype(str).tolist()

            embeddings = encode_documents(descriptions, batch_size=batch_size).tolist()

            data_tuples = []
            for idx, (_, row) in enumerate(batch_df.iterrows()):
                data_tuples.append(
                    (
                        str(row["job_id"]),
                        str(row["title"]),
                        str(row["company_name"]),
                        str(row["formatted_experience_level"]),
                        str(row["cleaned_description"]),
                        embeddings[idx],
                    )
                )

            execute_values(
                cur,
                insert_query,
                data_tuples,
                template="(%s, %s, %s, %s, %s, %s::vector)",
            )
            conn.commit()

            if i % (batch_size * 10) == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        print("Quá trình nạp dữ liệu bổ sung vào PostgreSQL đã hoàn tất thành công!")
    except Exception as e:
        print(f"Lỗi trong quá trình nạp dữ liệu: {e}")
        conn.rollback()
    finally:
        cur.close()
        conn.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
