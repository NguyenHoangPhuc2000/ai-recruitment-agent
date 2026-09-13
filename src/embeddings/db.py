"""
db.py
------
Toàn bộ logic liên quan trực tiếp đến kết nối PostgreSQL/Supabase và
quản lý bảng `job_postings` (pgvector). Tách riêng khỏi phần xử lý dữ
liệu và phần embedding để mỗi module chỉ có một trách nhiệm.
"""

import psycopg2
from psycopg2 import sql
from sqlalchemy import create_engine, text

from config import settings


def test_connection() -> bool:
    """Tương đương cell 4 của notebook gốc: thử kết nối và in version
    PostgreSQL để xác nhận credentials đúng."""
    try:
        engine = create_engine(settings.database_url)
        with engine.connect() as connection:
            result = connection.execute(text("SELECT version();"))
            print("Kết nối thành công!")
            print(result.fetchone()[0])
        return True
    except Exception as e:
        print("Lỗi kết nối:", e)
        return False


def create_job_postings_table() -> None:
    """Tương đương cell 8 + cell 26 (setup_fts, bản mới nhất/đúng nhất)
    của notebook gốc, MỞ RỘNG thêm phần Sparse Search (full-text) để
    hỗ trợ Hybrid Search:

    1. Tạo extension pgvector (cho Dense search).
    2. Tạo bảng job_postings nếu chưa tồn tại (giữ nguyên schema cũ,
       không bao giờ DROP TABLE) — VECTOR_DIMENSION lấy từ config,
       hiện là 1024 cho BGE-M3.
    3. Thêm cột `fts_tokens TSVECTOR` nếu chưa có — cột này lưu biểu
       diễn full-text (tương đương vai trò BM25/sparse) của title +
       description, dùng ADD COLUMN IF NOT EXISTS nên chạy lại trên
       bảng cũ (đã có dữ liệu) vẫn an toàn, không mất dữ liệu.
    4. Tạo trigger tự động cập nhật fts_tokens mỗi khi title/description
       được INSERT/UPDATE, để không phải nhớ gọi setup_fts() thủ công
       mỗi lần nạp dữ liệu mới.
    5. Tạo GIN index trên fts_tokens để full-text search nhanh.

    LƯU Ý QUAN TRỌNG — sửa lỗi phát hiện trong notebook gốc: notebook
    có 2 phiên bản setup FTS khác nhau (một dùng dictionary 'english',
    một dùng 'simple'), trong khi hàm hybrid_search() query bằng
    to_tsquery('simple', ...). Nếu index dùng 'english' mà query dùng
    'simple', kết quả full-text search có thể sai lệch do 'english'
    dictionary áp dụng stemming (rút gọn từ) còn 'simple' thì không.
    Hàm dưới đây CHỈ dùng 'simple' cho cả index lẫn (ngầm định) cho
    phía query trong sparse_search.py/search.py, đảm bảo nhất quán.
    """
    try:
        engine = create_engine(settings.database_url)
        with engine.connect() as connection:
            # ---- Phần Dense (pgvector) ----
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            connection.execute(
                text(
                    f"""
                    CREATE TABLE IF NOT EXISTS job_postings (
                        id SERIAL PRIMARY KEY,
                        job_id VARCHAR(255) UNIQUE NOT NULL,
                        title TEXT NOT NULL,
                        company TEXT NOT NULL,
                        experience TEXT,
                        description TEXT NOT NULL,
                        embedding VECTOR({settings.embedding_dimension})
                    );
                    """
                )
            )

            # ---- Phần Sparse / Hybrid Search ----
            connection.execute(
                text(
                    "ALTER TABLE job_postings "
                    "ADD COLUMN IF NOT EXISTS fts_tokens TSVECTOR;"
                )
            )

            connection.execute(
                text(
                    """
                    CREATE OR REPLACE FUNCTION job_postings_fts_tokens_update()
                    RETURNS TRIGGER AS $$
                    BEGIN
                        NEW.fts_tokens :=
                            setweight(to_tsvector('simple', COALESCE(NEW.title, '')), 'A') ||
                            setweight(to_tsvector('simple', COALESCE(NEW.description, '')), 'B');
                        RETURN NEW;
                    END
                    $$ LANGUAGE plpgsql;
                    """
                )
            )

            connection.execute(
                text(
                    """
                    DROP TRIGGER IF EXISTS trg_job_postings_fts_tokens ON job_postings;
                    CREATE TRIGGER trg_job_postings_fts_tokens
                        BEFORE INSERT OR UPDATE ON job_postings
                        FOR EACH ROW
                        EXECUTE FUNCTION job_postings_fts_tokens_update();
                    """
                )
            )

            connection.execute(
                text(
                    "DROP INDEX IF EXISTS job_postings_fts_idx;"
                    "CREATE INDEX job_postings_fts_idx "
                    "ON job_postings USING GIN (fts_tokens);"
                )
            )

            # Backfill fts_tokens cho các dòng đã tồn tại từ trước khi
            # trigger được tạo. An toàn để chạy lại nhiều lần.
            connection.execute(
                text(
                    """
                    UPDATE job_postings
                    SET fts_tokens =
                        setweight(to_tsvector('simple', COALESCE(title, '')), 'A') ||
                        setweight(to_tsvector('simple', COALESCE(description, '')), 'B')
                    WHERE fts_tokens IS NULL;
                    """
                )
            )

            connection.commit()
        print(
            "Đã kiểm tra bảng 'job_postings' (bao gồm cột fts_tokens, "
            "trigger, và GIN index cho Hybrid/Sparse Search — dùng nhất "
            "quán dictionary 'simple'). Bảng đã sẵn sàng (giữ nguyên dữ "
            "liệu nếu đã tồn tại trước đó)."
        )
    except Exception as e:
        print(f"Lỗi khi cấu hình bảng: {e}")


def build_ivfflat_index_optimized() -> None:
    """Tương đương hàm build_ivfflat_index_optimized() ở cell 20 của
    notebook gốc: tạo index ivfflat trên cột embedding để tăng tốc độ
    Dense search khi lượng dữ liệu lớn.

    Được tối ưu cho VPS RAM nhỏ (VD: t3.nano, 512MB):
    - Giới hạn maintenance_work_mem = 64MB để tránh Out-Of-Memory khi
      build index.
    - Chạy CHECKPOINT trước khi build để dọn WAL log tạm thời.
    - Dùng vector_cosine_ops (khớp với toán tử `<=>` dùng ở search.py
      — KHÔNG dùng vector_l2_ops, vì embedding đã được normalize và hệ
      thống tính khoảng cách bằng cosine, không phải L2).

    Nên gọi hàm này SAU KHI đã nạp phần lớn dữ liệu (ivfflat cần dữ
    liệu mẫu để chia cluster hợp lý); gọi lại được nhiều lần an toàn
    (tự DROP INDEX cũ trước khi tạo lại).
    """
    conn = get_db_connection()
    if not conn:
        print("Không thể kết nối đến database.")
        return

    # Bật autocommit để các lệnh SET/DROP/CREATE chạy độc lập, hạn chế
    # phình transaction log.
    conn.autocommit = True
    cur = conn.cursor()

    try:
        cur.execute("SELECT COUNT(*) FROM job_postings WHERE embedding IS NOT NULL;")
        num_records = cur.fetchone()[0]
        print(f"Tổng số bản ghi: {num_records}")

        # Tính toán lists tối ưu: ~100 lists cho gần 100k bản ghi.
        lists_param = max(10, min(100, int(num_records / 1000)))

        print("Cấu hình maintenance_work_mem = 64MB...")
        cur.execute("SET maintenance_work_mem = '64MB';")

        print("Đang xóa index cũ (nếu có) để lấy lại dung lượng...")
        cur.execute("DROP INDEX IF EXISTS job_postings_embedding_idx;")

        print("Thực hiện checkpoint giải phóng WAL...")
        cur.execute("CHECKPOINT;")

        print(f"Đang tạo index IVFFlat với lists = {lists_param}...")
        query = sql.SQL(
            """
            CREATE INDEX job_postings_embedding_idx
            ON job_postings
            USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = {});
            """
        ).format(sql.Literal(lists_param))
        cur.execute(query)

        print("Tạo chỉ mục 'job_postings_embedding_idx' thành công!")
    except Exception as e:
        print(f"Lỗi trong quá trình tạo index: {e}")
    finally:
        cur.close()
        conn.close()


def get_db_connection():
    """Tương đương hàm get_db_connection() trong notebook gốc (cell 13)."""
    try:
        conn = psycopg2.connect(settings.database_url)
        return conn
    except Exception as e:
        print("Lỗi kết nối db:", e)
        return None


def get_existing_job_ids(conn) -> set:
    """Lấy danh sách job_id đã có trong DB, phục vụ chức năng resume
    (tiếp tục nạp dở dang thay vì nạp lại từ đầu)."""
    cur = conn.cursor()
    try:
        cur.execute("SELECT job_id FROM job_postings;")
        existing_ids = set(row[0] for row in cur.fetchall())
        print(f"Đã tìm thấy {len(existing_ids)} bản ghi đã được nạp trước đó.")
        return existing_ids
    except Exception as e:
        print("Không thể lấy danh sách job_id cũ, tiến hành nạp mới hoàn toàn:", e)
        return set()
    finally:
        cur.close()


def count_job_postings():
    """Tương đương cell 15/16: đếm số bản ghi hiện có trong job_postings."""
    conn = get_db_connection()
    if not conn:
        return None
    cur = conn.cursor()
    try:
        cur.execute("SELECT COUNT(*) FROM job_postings;")
        count = cur.fetchone()[0]
        print(f"Số lượng bản ghi hiện tại trong bảng 'job_postings': {count}")
        return count
    except Exception as e:
        print("Lỗi truy vấn database:", e)
        return None
    finally:
        cur.close()
        conn.close()
