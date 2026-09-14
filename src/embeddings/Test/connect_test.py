"""
connect_test.py
-----------------
Test KẾT NỐI THẬT tới PostgreSQL chạy trong Docker LOCAL (không mock,
không qua tunnel/ngrok/Supabase). Script này gọi trực tiếp vào
config.py / db.py y hệt cách main.py dùng, nên nếu nó pass tức là
toàn bộ pipeline có thể kết nối DB bình thường.

Yêu cầu trước khi chạy:
    - Container Postgres (pgvector/pgvector:pg16) đang chạy, port
      5432 đã map ra ngoài (`docker ps` phải thấy
      "0.0.0.0:5432->5432/tcp").
    - File .env cùng thư mục config.py (hoặc biến môi trường) có:
          DB_USER=postgres
          DB_PASSWORD=<password thật của container>
          DB_HOST=localhost
          DB_PORT=5432
          DB_NAME=cv_matching
      (DB_HOST PHẢI là "localhost" hoặc "127.0.0.1" — không phải
      domain Supabase hay ngrok — vì ta kết nối thẳng vào Docker trên
      chính máy đang chạy script này.)
    - Đã chạy `python main.py setup-db` ít nhất 1 lần (hoặc đã
      pg_restore từ file dump có sẵn) để bảng job_postings +
      fts_tokens + trigger + index tồn tại.

Cách chạy:
    python connect_test.py

Exit code: 0 nếu tất cả test pass, 1 nếu có ít nhất 1 test fail.
Không dùng framework test nào (không pytest/unittest) — chỉ là script
tuần tự, in kết quả trực tiếp ra console, dễ chạy tay.
"""

import sys
import time
from pathlib import Path

# connect_test.py nằm ở src/embeddings/Test/connect_test.py, còn
# config.py/db.py nằm ở src/embeddings/ (thư mục cha). Thêm thư mục
# cha vào sys.path để import phẳng (from config import settings) chạy
# được dù bạn chạy file trực tiếp bằng đường dẫn (không qua -m).
_EMBEDDINGS_DIR = Path(__file__).resolve().parent.parent
if str(_EMBEDDINGS_DIR) not in sys.path:
    sys.path.insert(0, str(_EMBEDDINGS_DIR))

from sqlalchemy import create_engine, text

from config import settings
from db import get_db_connection, test_connection


PASSED = []
FAILED = []


def _check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    line = f"[{status}] {name}"
    if detail:
        line += f" -- {detail}"
    print(line)
    (PASSED if condition else FAILED).append(name)


def test_01_env_config_loaded():
    """Kiểm tra config.py đã đọc được biến môi trường bắt buộc, và
    database_url được build đúng định dạng (không rỗng, có scheme
    postgresql://)."""
    print("\n--- Test 1: Config / biến môi trường ---")
    try:
        url = settings.database_url
        ok = isinstance(url, str) and url.startswith("postgresql://") and settings.db_name in url
        _check(
            "database_url hợp lệ",
            ok,
            f"host={settings.db_host} port={settings.db_port} db={settings.db_name}",
        )
    except Exception as e:
        _check("database_url hợp lệ", False, f"Exception: {e}")


def test_01b_host_is_local_docker():
    """Xác nhận DB_HOST đang trỏ tới Docker LOCAL (localhost/127.0.0.1),
    không phải Supabase hay domain tunnel (ngrok/cloudflare...). Test
    này chỉ CẢNH BÁO (không làm fail toàn bộ script) vì một số người
    vẫn cố tình muốn test kết nối Supabase -- nhưng nếu mục tiêu là
    "kết nối thẳng Docker", DB_HOST bắt buộc phải là localhost."""
    print("\n--- Test 1b: DB_HOST trỏ tới Docker local ---")
    host = settings.db_host.lower()
    is_local = host in ("localhost", "127.0.0.1", "0.0.0.0")
    if is_local:
        _check("DB_HOST là Docker local (localhost)", True, f"DB_HOST={settings.db_host}")
    else:
        looks_like_cloud = "supabase" in host or "ngrok" in host or "trycloudflare" in host
        detail = f"DB_HOST={settings.db_host}"
        if looks_like_cloud:
            detail += " (trông giống Supabase/tunnel, không phải Docker local)"
        _check("DB_HOST là Docker local (localhost)", False, detail)


def test_02_raw_psycopg2_connection():
    """Kết nối thật bằng psycopg2 qua db.get_db_connection() -- đây là
    connection dùng thật trong ingestion.py/search.py."""
    print("\n--- Test 2: Kết nối psycopg2 (get_db_connection) ---")
    conn = None
    try:
        start = time.perf_counter()
        conn = get_db_connection()
        elapsed = time.perf_counter() - start
        ok = conn is not None and conn.closed == 0
        _check("psycopg2 connect thành công", ok, f"{elapsed:.3f}s")
    except Exception as e:
        _check("psycopg2 connect thành công", False, f"Exception: {e}")
    finally:
        if conn is not None:
            conn.close()


def test_03_sqlalchemy_connection_and_version():
    """Kết nối thật bằng SQLAlchemy (như db.test_connection()) và in
    version PostgreSQL thật trả về từ server."""
    print("\n--- Test 3: Kết nối SQLAlchemy + SELECT version() ---")
    try:
        ok = test_connection()  # in ra version bên trong hàm gốc
        _check("db.test_connection() trả về True", ok)
    except Exception as e:
        _check("db.test_connection() trả về True", False, f"Exception: {e}")


def test_04_pgvector_extension_enabled():
    """Kiểm tra extension 'vector' (pgvector) đã được bật trên DB
    thật -- bắt buộc để cột embedding hoạt động."""
    print("\n--- Test 4: Extension pgvector đã bật ---")
    try:
        engine = create_engine(settings.database_url)
        with engine.connect() as conn:
            result = conn.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector';")
            )
            ok = result.fetchone() is not None
        _check("Extension 'vector' tồn tại", ok)
    except Exception as e:
        _check("Extension 'vector' tồn tại", False, f"Exception: {e}")


def test_05_job_postings_table_exists():
    """Kiểm tra bảng job_postings tồn tại thật trong DB (đã chạy
    setup-db trước đó)."""
    print("\n--- Test 5: Bảng job_postings tồn tại ---")
    try:
        engine = create_engine(settings.database_url)
        with engine.connect() as conn:
            result = conn.execute(
                text(
                    "SELECT EXISTS (SELECT FROM information_schema.tables "
                    "WHERE table_name = 'job_postings');"
                )
            )
            ok = bool(result.fetchone()[0])
        _check("Bảng 'job_postings' tồn tại", ok)
    except Exception as e:
        _check("Bảng 'job_postings' tồn tại", False, f"Exception: {e}")


def test_06_required_columns_exist():
    """Kiểm tra các cột bắt buộc (bao gồm fts_tokens cho hybrid search)
    có mặt thật trong schema bảng job_postings."""
    print("\n--- Test 6: Schema cột bảng job_postings ---")
    expected_columns = {
        "id", "job_id", "title", "company", "experience",
        "description", "embedding", "fts_tokens",
    }
    try:
        engine = create_engine(settings.database_url)
        with engine.connect() as conn:
            result = conn.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'job_postings';"
                )
            )
            actual_columns = {row[0] for row in result.fetchall()}
        missing = expected_columns - actual_columns
        ok = len(missing) == 0
        _check(
            "Đầy đủ cột bắt buộc",
            ok,
            "OK" if ok else f"Thiếu cột: {missing}",
        )
    except Exception as e:
        _check("Đầy đủ cột bắt buộc", False, f"Exception: {e}")


def test_07_embedding_dimension_matches_config():
    """So khớp chiều vector embedding thật trong DB (atttypmod của cột
    embedding) với settings.embedding_dimension trong config.py."""
    print("\n--- Test 7: Chiều embedding khớp config ---")
    try:
        engine = create_engine(settings.database_url)
        with engine.connect() as conn:
            result = conn.execute(
                text(
                    """
                    SELECT atttypmod
                    FROM pg_attribute
                    WHERE attrelid = 'job_postings'::regclass
                      AND attname = 'embedding';
                    """
                )
            )
            row = result.fetchone()
        actual_dim = row[0] if row else None
        ok = actual_dim == settings.embedding_dimension
        _check(
            "Chiều vector khớp EMBEDDING_DIMENSION",
            ok,
            f"DB={actual_dim} vs config={settings.embedding_dimension}",
        )
    except Exception as e:
        _check("Chiều vector khớp EMBEDDING_DIMENSION", False, f"Exception: {e}")


def test_08_fts_trigger_exists():
    """Kiểm tra trigger tự động cập nhật fts_tokens (dùng cho sparse
    search) đã được tạo thật trên bảng."""
    print("\n--- Test 8: Trigger fts_tokens tồn tại ---")
    try:
        engine = create_engine(settings.database_url)
        with engine.connect() as conn:
            result = conn.execute(
                text(
                    "SELECT 1 FROM pg_trigger "
                    "WHERE tgname = 'trg_job_postings_fts_tokens';"
                )
            )
            ok = result.fetchone() is not None
        _check("Trigger 'trg_job_postings_fts_tokens' tồn tại", ok)
    except Exception as e:
        _check("Trigger 'trg_job_postings_fts_tokens' tồn tại", False, f"Exception: {e}")


def main():
    print("=" * 60)
    print("CONNECT TEST -- kết nối thật tới PostgreSQL, không mock")
    print(f"Target: {settings.db_host}:{settings.db_port}/{settings.db_name}")
    print("=" * 60)

    test_01_env_config_loaded()
    test_01b_host_is_local_docker()
    test_02_raw_psycopg2_connection()
    test_03_sqlalchemy_connection_and_version()
    test_04_pgvector_extension_enabled()
    test_05_job_postings_table_exists()
    test_06_required_columns_exist()
    test_07_embedding_dimension_matches_config()
    test_08_fts_trigger_exists()

    print("\n" + "=" * 60)
    print(f"KẾT QUẢ: {len(PASSED)} PASS / {len(FAILED)} FAIL (tổng {len(PASSED) + len(FAILED)})")
    if FAILED:
        print("Các test FAIL:")
        for name in FAILED:
            print(f"  - {name}")
    print("=" * 60)

    sys.exit(0 if not FAILED else 1)


if __name__ == "__main__":
    main()