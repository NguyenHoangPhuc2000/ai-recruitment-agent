"""
embedding.py
-------------
Quản lý việc tải mô hình embedding (BAAI/bge-m3 qua sentence-transformers)
và tự động chọn thiết bị tính toán (GPU nếu có, CPU nếu không). Tách
riêng khỏi logic nạp database để có thể tái sử dụng cùng một model
instance cho cả bước index dữ liệu lẫn bước tìm kiếm (search).

Lưu ý quan trọng về BGE-M3 (khác với model Qwen2-0.5B dùng trước đây):
- Luôn dùng `normalize_embeddings=True` khi encode — bắt buộc vì hệ
  thống dùng khoảng cách cosine (`<=>` trong pgvector, xem search.py)
  thay vì khoảng cách L2 (`<->`). Quên normalize sẽ khiến kết quả tìm
  kiếm sai lệch.
- Câu TRUY VẤN (query) nên được thêm instruction prefix
  ("Given a job search query, retrieve relevant job postings: ") để
  cải thiện chất lượng retrieval — đây là khuyến nghị chính thức của
  BGE-M3 cho các tác vụ retrieval bất đối xứng (asymmetric: query ngắn
  tìm document dài). Văn bản JD lúc INDEX thì KHÔNG thêm prefix này.
"""

import torch
from sentence_transformers import SentenceTransformer

from config import settings

# Instance model dùng chung, được lazy-load lần đầu gọi get_model().
_model: SentenceTransformer | None = None
_device: str | None = None


def get_device() -> str:
    """Tương đương logic ở cell 14/15 của notebook gốc: tự động chọn
    CUDA nếu khả dụng, ngược lại dùng CPU và cảnh báo về tốc độ."""
    global _device
    if _device is not None:
        return _device

    if torch.cuda.is_available():
        _device = "cuda"
        print("Hệ thống phát hiện thấy GPU! Tiến hành cấu hình mô hình chạy trên CUDA để đạt tốc độ tối đa.")
    else:
        _device = "cpu"
        print("LƯU Ý: Không tìm thấy GPU (CUDA). Hệ thống sẽ tự động chuyển sang chạy bằng CPU (Tốc độ sẽ chậm hơn đáng kể).")
        print("Lời khuyên: Bạn nên bật GPU (VD: T4) nếu chạy trên Colab/cloud để tăng tốc.")
    return _device


def get_model() -> SentenceTransformer:
    """Lazy-load mô hình embedding một lần duy nhất và tái sử dụng
    cho các lần gọi sau (tương đương pattern 'if model not in globals()'
    trong notebook gốc, nhưng an toàn hơn vì không phụ thuộc biến toàn
    cục ở namespace notebook)."""
    global _model
    device = get_device()

    if _model is None:
        print(f"Đang tải mô hình trên thiết bị: {device.upper()}")
        _model = SentenceTransformer(settings.embedding_model_name, device=device)
        _model.max_seq_length = settings.max_seq_length

    return _model


def encode_documents(texts: list[str], batch_size: int | None = None):
    """Encode văn bản JD để LƯU VÀO DATABASE (không thêm instruction
    prefix — chỉ query mới cần prefix theo khuyến nghị BGE-M3).
    Luôn normalize_embeddings=True vì hệ thống dùng cosine distance."""
    model = get_model()
    batch_size = batch_size or settings.default_batch_size
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def encode_query(query: str):
    """Encode CÂU TRUY VẤN để tìm kiếm — tự động thêm instruction
    prefix theo khuyến nghị BGE-M3 cho tác vụ retrieval bất đối xứng.
    Trả về 1 vector duy nhất (không phải list) để dùng trực tiếp trong
    câu lệnh SQL search."""
    model = get_model()
    return model.encode(
        settings.embedding_instruction + query,
        normalize_embeddings=True,
    ).tolist()
