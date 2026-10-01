"""
check_embedding_compat.py
----------------------------
Script kiểm tra NHANH (chỉ đọc, không sửa gì) xem embedding JD có sẵn
trong Postgres có thể tái sử dụng an toàn cho Baseline 2 (semantic) hay
không, thay vì phải tự encode lại JD mỗi lần chạy run_compare.py --real-data.

Kiểm tra 3 điều kiện bắt buộc phải khớp để dùng thẳng được:
  1. Dimension của vector lưu trong DB phải = 1024 (đúng BGE-M3, đã tự
     khớp qua schema VECTOR(1024) nên chỉ xác nhận lại).
  2. Vector đã được NORMALIZE (độ dài L2 ≈ 1.0) hay chưa — vì search.py
     dùng khoảng cách COSINE (<=>) và code encode CV mới (SentenceTransformer)
     trong baseline2_semantic.py cũng tự chuẩn hoá cosine thủ công, nên
     2 phía cosine similarity chỉ so sánh đúng nếu CÙNG kiểu chuẩn hoá.
  3. Encode lại đúng title+description của 1 vài JD bằng CÙNG model/instruction
     như lúc ingest (xem embedding.py) và so sánh cosine similarity với vector
     đã lưu trong DB — nếu ~1.0 (rất gần nhau) thì cấu hình khớp, dùng thẳng
     được. Nếu lệch nhiều (< 0.9) thì KHÔNG nên dùng thẳng — cấu hình encode
     đã đổi giữa lúc ingest và bây giờ (đổi model, đổi instruction, đổi cách
     ghép text...).

Cách chạy (từ thư mục gốc project, đã activate đúng virtualenv có sẵn
psycopg2 + sentence-transformers):
    cd src/baselinemodel
    python check_embedding_compat.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR.parent
EMBEDDINGS_DIR = SRC_DIR / "embeddings"

if str(EMBEDDINGS_DIR) not in sys.path:
    sys.path.insert(0, str(EMBEDDINGS_DIR))


def _load_embeddings_module(name: str):
    """Nạp module trong src/embeddings/ theo đường dẫn file, tránh xung đột
    tên module 'config' giữa baselinemodel/config.py và embeddings/config.py
    (xem ghi chú tương tự trong real_data_loader.py)."""
    path = EMBEDDINGS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"check_compat_{name}", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    print("=" * 70)
    print("1. Kết nối Postgres và lấy 5 dòng job_postings mẫu (có embedding)...")
    print("=" * 70)

    emb_config = _load_embeddings_module("config")
    settings = emb_config.settings

    import psycopg2

    conn = psycopg2.connect(settings.database_url, connect_timeout=10)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT job_id, title, description, embedding
        FROM job_postings
        WHERE embedding IS NOT NULL
        ORDER BY random()
        LIMIT 5;
        """
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        print("[LỖI] Không lấy được dòng nào có embedding — kiểm tra lại bảng job_postings.")
        return

    print(f"Đã lấy {len(rows)} dòng mẫu.\n")

    print("=" * 70)
    print("2. Kiểm tra dimension + độ chuẩn hoá (L2 norm) của vector đã lưu...")
    print("=" * 70)
    for job_id, title, description, embedding in rows:
        # embedding trả về từ psycopg2 cho kiểu pgvector thường là string
        # dạng "[0.1,0.2,...]" hoặc list tuỳ driver/version — xử lý cả 2.
        if isinstance(embedding, str):
            vec = np.array([float(x) for x in embedding.strip("[]").split(",")])
        else:
            vec = np.array(embedding, dtype=float)
        norm = np.linalg.norm(vec)
        print(f"  job_id={job_id!r:15} dim={len(vec):5} L2_norm={norm:.6f}  title={title[:50]!r}")

    print(
        "\n  -> Nếu tất cả dim=1024 và L2_norm ≈ 1.0 (VD 0.999-1.001): "
        "vector đã được normalize, khớp với normalize_embeddings=True trong "
        "baseline2_semantic.py hiện tại (chuẩn hoá cosine thủ công cũng dựa "
        "trên giả định query/candidate cùng đã normalize)."
    )

    print("\n" + "=" * 70)
    print("3. Encode lại title+description bằng model hiện tại, so sánh cosine")
    print("   similarity với vector đã lưu trong DB (kỳ vọng ~1.0 nếu khớp)...")
    print("=" * 70)

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("[Bỏ qua bước 3] Chưa cài sentence-transformers ở môi trường này.")
        return

    model_name = emb_config.settings.embedding_model_name
    device = "cpu"  # ép CPU cho script kiểm tra nhanh, không cần GPU
    print(f"Đang tải model {model_name} (device={device})... (có thể mất chút thời gian)")
    model = SentenceTransformer(model_name, device=device)
    if emb_config.settings.max_seq_length:
        model.max_seq_length = emb_config.settings.max_seq_length

    for job_id, title, description, embedding in rows:
        if isinstance(embedding, str):
            stored_vec = np.array([float(x) for x in embedding.strip("[]").split(",")])
        else:
            stored_vec = np.array(embedding, dtype=float)

        # QUAN TRỌNG: ghép text đúng cách embedding.py/ingestion.py đã dùng lúc
        # ingest. Nếu bạn ingest theo cách khác (VD chỉ description, không có
        # title), SỬA dòng dưới đây cho khớp trước khi tin kết quả so sánh.
        text_to_encode = f"{title}\n\n{description}"
        fresh_vec = model.encode([text_to_encode], convert_to_numpy=True, normalize_embeddings=True)[0]

        cosine_sim = float(
            np.dot(stored_vec, fresh_vec)
            / (np.linalg.norm(stored_vec) * np.linalg.norm(fresh_vec) + 1e-12)
        )
        verdict = "KHỚP TỐT" if cosine_sim >= 0.95 else ("HƠI LỆCH" if cosine_sim >= 0.9 else "LỆCH NHIỀU — KHÔNG dùng thẳng")
        print(f"  job_id={job_id!r:15} cosine_sim={cosine_sim:.4f}  -> {verdict}")

    print(
        "\nKẾT LUẬN:\n"
        "  - Nếu TẤT CẢ dòng đều 'KHỚP TỐT' (cosine_sim >= 0.95): an toàn để\n"
        "    sửa Baseline 2 dùng thẳng cột embedding có sẵn cho JD, chỉ tự\n"
        "    encode CV mới -> nhanh hơn đáng kể.\n"
        "  - Nếu có dòng 'LỆCH NHIỀU': KHÔNG nên dùng thẳng -- cấu hình encode\n"
        "    lúc ingest (model cũ, cách ghép text khác, thiếu/thừa instruction\n"
        "    prefix...) đã khác với cấu hình hiện tại. Giữ nguyên cách tự encode\n"
        "    lại JD mỗi lần chạy như run_compare.py đang làm."
    )


if __name__ == "__main__":
    main()
