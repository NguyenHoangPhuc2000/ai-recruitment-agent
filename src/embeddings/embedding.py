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

VỀ VRAM (thêm sau khi phát hiện lỗi CUDA OOM khi chạy chung với JD
Parser): máy dev đang chạy BGE-M3 (embedding, baseline #2) VÀ Qwen2.5
qua Ollama (LLM, baseline #1) TRÊN CÙNG 1 GPU — nếu GPU nhỏ (vd. 4GB),
Ollama một mình có thể đã chiếm gần hết VRAM, không còn đủ chỗ cho
BGE-M3. Hai cơ chế xử lý:
    1. Ép chạy CPU cho riêng embedding bằng biến môi trường
       EMBEDDING_DEVICE=cpu (đặt trong .env) — khuyến nghị khi chạy
       cùng máy với Ollama, vì LLM sinh text lợi từ GPU nhiều hơn
       encode 1 câu query ngắn.
    2. Nếu không set EMBEDDING_DEVICE và CUDA out-of-memory xảy ra lúc
       tải hoặc lúc encode, get_model()/_encode_with_fallback() tự
       động dọn cache CUDA và chuyển hẳn sang CPU cho các lần gọi sau
       (không thử lại CUDA nữa trong cùng process, tránh lặp lỗi vô
       hạn như bug cũ: trước đây nếu SentenceTransformer(...) ném lỗi
       giữa chừng, biến _model không được gán, khiến lần gọi sau lại
       thử tải lên CUDA và OOM lại y hệt).
"""

from __future__ import annotations

import os
import time

from typing import TYPE_CHECKING

# torch / sentence_transformers import trong hàm: image api / ingestion (RETRIEVAL_URL) không cài torch
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from config import settings


def _debug_step(label: str) -> None:
    """In timestamp + nhan cho tung buoc de xac dinh CHINH XAC dong nao
    dang treo khi debug — bat/tat bang bien moi truong DEBUG_EMBED_STEPS
    (mac dinh BAT, set DEBUG_EMBED_STEPS=0 de tat sau khi debug xong)."""
    if os.getenv("DEBUG_EMBED_STEPS", "1") == "0":
        return
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] {label}", flush=True)

# Instance model dùng chung, được lazy-load lần đầu gọi get_model().
_model: SentenceTransformer | None = None
_device: str | None = None


def get_device() -> str:
    """Tương đương logic ở cell 14/15 của notebook gốc: tự động chọn
    CUDA nếu khả dụng, ngược lại dùng CPU và cảnh báo về tốc độ.
    Có thể ép cứng qua biến môi trường EMBEDDING_DEVICE=cpu|cuda."""
    global _device
    if _device is not None:
        return _device

    forced = os.getenv("EMBEDDING_DEVICE")
    if forced:
        _device = forced.strip().lower()
        print(f"EMBEDDING_DEVICE ép cấu hình chạy embedding trên: {_device.upper()}")
        return _device

    import torch

    if torch.cuda.is_available():
        _device = "cuda"
        print("Hệ thống phát hiện thấy GPU! Tiến hành cấu hình mô hình chạy trên CUDA để đạt tốc độ tối đa.")
    else:
        _device = "cpu"
        print("LƯU Ý: Không tìm thấy GPU (CUDA). Hệ thống sẽ tự động chuyển sang chạy bằng CPU (Tốc độ sẽ chậm hơn đáng kể).")
        print("Lời khuyên: Bạn nên bật GPU (VD: T4) nếu chạy trên Colab/cloud để tăng tốc.")
    return _device


def _is_cuda_oom(e: Exception) -> bool:
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def _load_model_on(device: str) -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    _debug_step(f"_load_model_on({device}) — BAT DAU goi SentenceTransformer(...)")
    model = SentenceTransformer(settings.embedding_model_name, device=device)
    _debug_step(f"_load_model_on({device}) — SentenceTransformer(...) DA XONG, dang set max_seq_length")
    model.max_seq_length = settings.max_seq_length
    _debug_step(f"_load_model_on({device}) — HOAN TAT (max_seq_length={settings.max_seq_length})")
    return model


def get_model() -> SentenceTransformer:
    """Lazy-load mô hình embedding một lần duy nhất và tái sử dụng
    cho các lần gọi sau. Nếu tải lên CUDA bị OOM, tự động dọn cache và
    chuyển hẳn sang CPU cho phần đời còn lại của process — tránh vòng
    lặp 'tải lại CUDA -> OOM lại' mỗi lần get_model() được gọi."""
    global _model, _device
    device = get_device()

    if _model is None:
        print(f"Đang tải mô hình trên thiết bị: {device.upper()}")
        _debug_step(f"get_model() — chuan bi goi _load_model_on({device})")
        try:
            _model = _load_model_on(device)
            _debug_step("get_model() — _load_model_on() da return, model san sang")
        except RuntimeError as e:
            if device == "cuda" and _is_cuda_oom(e):
                print(
                    f"CẢNH BÁO: GPU không đủ VRAM để tải BGE-M3 ({e}). "
                    "Có thể do Ollama (JD Parser) đang chiếm phần lớn VRAM trên "
                    "cùng GPU. Tự động chuyển hẳn sang CPU cho phần còn lại của "
                    "lần chạy này (chậm hơn nhưng ổn định) — muốn tránh cảnh báo "
                    "này, đặt EMBEDDING_DEVICE=cpu trong .env."
                )
                import torch

                torch.cuda.empty_cache()
                _device = "cpu"
                _model = _load_model_on("cpu")
            else:
                raise

    return _model


def _encode_with_oom_fallback(fn):
    """Chạy fn() (một lệnh model.encode(...)); nếu CUDA OOM xảy ra
    NGAY LÚC ENCODE (không phải lúc tải model — model đã tải xong
    nhưng forward pass vẫn có thể thiếu VRAM khi Ollama đang dùng
    chung GPU), dọn cache, chuyển hẳn model sang CPU rồi thử lại
    đúng 1 lần."""
    global _model, _device
    try:
        return fn()
    except RuntimeError as e:
        if _device == "cuda" and _is_cuda_oom(e):
            print(
                f"CẢNH BÁO: CUDA OOM lúc encode ({e}). Chuyển model embedding "
                "sang CPU và thử lại 1 lần."
            )
            import torch

            torch.cuda.empty_cache()
            _device = "cpu"
            _model = _load_model_on("cpu")
            return fn()
        raise


def encode_documents(texts: list[str], batch_size: int | None = None):
    """Encode văn bản JD để LƯU VÀO DATABASE (không thêm instruction
    prefix — chỉ query mới cần prefix theo khuyến nghị BGE-M3).
    Luôn normalize_embeddings=True vì hệ thống dùng cosine distance."""
    from retrieval_client import post, url

    if url():  # service retrieval giữ bge-m3 (retrieval_service.py)
        import numpy as np

        return np.asarray(post("/embed", {"texts": list(texts), "batch_size": batch_size})["vectors"], dtype=np.float32)
    get_model()
    batch_size = batch_size or settings.default_batch_size
    return _encode_with_oom_fallback(
        lambda: _model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    )


_last_query: tuple | None = None  # (query, vector): agent encode cùng CV 2 lần (retrieve_jobs, career_advice)


def encode_query(query: str):
    """Encode CÂU TRUY VẤN để tìm kiếm — tự động thêm instruction
    prefix theo khuyến nghị BGE-M3 cho tác vụ retrieval bất đối xứng.
    Trả về 1 vector duy nhất (không phải list) để dùng trực tiếp trong
    câu lệnh SQL search. Nhớ kết quả của câu gần nhất (~4 s/CV trên CPU)."""
    global _last_query
    if _last_query is not None and _last_query[0] == query:
        return list(_last_query[1])
    from retrieval_client import post, url

    if url():
        out = post("/embed", {"texts": [query], "query": True})["vectors"][0]
        _last_query = (query, out)
        return list(out)
    _debug_step(f"encode_query() — BAT DAU, chuan bi goi get_model() (do dai query={len(query)} ky tu)")
    get_model()
    _debug_step("encode_query() — get_model() xong, chuan bi goi model.encode()")
    result = _encode_with_oom_fallback(
        lambda: _model.encode(
            settings.embedding_instruction + query,
            normalize_embeddings=True,
        )
    )
    _debug_step("encode_query() — model.encode() DA XONG, dang convert sang list")
    out = result.tolist()
    _last_query = (query, out)
    _debug_step("encode_query() — HOAN TAT, chuan bi return")
    return list(out)
