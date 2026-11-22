"""
config.py
----------
Đọc toàn bộ cấu hình (database credentials, model name, các tham số
mặc định) từ biến môi trường / file .env. Không có giá trị nhạy cảm
nào được hardcode trong source code.

Cách dùng:
    from config import settings
    print(settings.DATABASE_URL)
"""

import os
from dataclasses import dataclass
from urllib.parse import quote_plus

from dotenv import load_dotenv

# Nạp file .env ở thư mục gốc project (nếu có). Trong môi trường
# production (Docker, CI/CD...), biến môi trường có thể được set
# trực tiếp mà không cần file .env.
load_dotenv()


def _require_env(key: str) -> str:
    """Lấy biến môi trường bắt buộc; báo lỗi rõ ràng nếu thiếu thay vì
    để lỗi kết nối database mơ hồ ở bước sau."""
    value = os.getenv(key)
    if value is None or value == "":
        raise RuntimeError(
            f"Thiếu biến môi trường bắt buộc: {key}. "
            f"Hãy copy '.env.example' thành '.env' và điền giá trị thật."
        )
    return value


def _get_env_int(key: str, default: int) -> int:
    value = os.getenv(key)
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    # ---- PostgreSQL (Docker cá nhân, expose qua ngrok tunnel) ----
    db_user: str
    db_password: str
    db_host: str
    db_port: str
    db_name: str

    # ---- Embedding model ----
    embedding_model_name: str
    embedding_dimension: int
    max_seq_length: int
    embedding_instruction: str

    # ---- Data source ----
    kaggle_dataset_slug: str

    # ---- Runtime defaults ----
    default_batch_size: int
    default_top_k: int

    # ---- Hybrid search weights ----
    semantic_weight: float
    keyword_weight: float
    # Số cụm ivfflat quét mỗi truy vấn (pgvector mặc định 1). lists=94: probes=1 chỉ quét ~1% bảng,
    # recall@100 so với tìm chính xác 0,16–0,93 (8 CV mẫu); probes=10 -> 0,94–1,00, ~0,5 s. Nhãn fit (20 CV, +37 cặp
    # gán bổ sung): P@5 0,83 -> 0,84, MRR 0,835 -> 0,875 (CI chứa 0) -> dùng 10 (agent/Eval/eval_search_speed.py --rescore).
    ivfflat_probes: int

    @property
    def database_url(self) -> str:
        """Chuỗi kết nối SQLAlchemy/psycopg2, tự động mã hóa ký tự đặc
        biệt trong mật khẩu (giữ đúng hành vi notebook gốc)."""
        return (
            f"postgresql://{self.db_user}:{quote_plus(self.db_password)}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )


def _get_env_float(key: str, default: float) -> float:
    value = os.getenv(key)
    return float(value) if value else default


def load_settings() -> Settings:
    return Settings(
        db_user=_require_env("DB_USER"),
        db_password=_require_env("DB_PASSWORD"),
        db_host=_require_env("DB_HOST"),
        db_port=os.getenv("DB_PORT", "5432"),
        # Docker cá nhân đặt tên database là "cv_matching" (khác với
        # Supabase mặc định dùng "postgres").
        db_name=os.getenv("DB_NAME", "cv_matching"),
        embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3"),
        embedding_dimension=_get_env_int("EMBEDDING_DIMENSION", 1024),
        max_seq_length=_get_env_int("MAX_SEQ_LENGTH", 1024),
        # BGE-M3 khuyến nghị thêm instruction prefix cho truy vấn (query)
        # để cải thiện chất lượng retrieval — không cần thêm prefix này
        # cho văn bản JD lúc index (chỉ query mới cần). Dùng .rstrip()
        # rồi tự thêm 1 khoảng trắng, vì hầu hết trình đọc .env (kể cả
        # python-dotenv) tự động cắt khoảng trắng cuối dòng khi parse.
        embedding_instruction=os.getenv(
            "EMBEDDING_INSTRUCTION",
            "Given a job search query, retrieve relevant job postings: ",
        ).rstrip() + " ",
        kaggle_dataset_slug=os.getenv(
            "KAGGLE_DATASET_SLUG", "arshkon/linkedin-job-postings"
        ),
        default_batch_size=_get_env_int("DEFAULT_BATCH_SIZE", 32),
        default_top_k=_get_env_int("DEFAULT_TOP_K", 5),
        semantic_weight=_get_env_float("SEMANTIC_WEIGHT", 0.9),
        keyword_weight=_get_env_float("KEYWORD_WEIGHT", 0.1),
        ivfflat_probes=_get_env_int("IVFFLAT_PROBES", 10),
    )


# Instance dùng chung toàn bộ project — import cái này ở nơi khác.
settings = load_settings()
