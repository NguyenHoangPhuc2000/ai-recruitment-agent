"""
db.py
------
Toàn bộ logic liên quan trực tiếp đến kết nối PostgreSQL/Supabase và
quản lý bảng `job_postings` (pgvector). Tách riêng khỏi phần xử lý dữ
liệu và phần embedding để mỗi module chỉ có một trách nhiệm.
"""

import threading
import time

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


_FTS_EXPR = ("setweight(to_tsvector('simple', COALESCE(title, '')), 'A') || "
             "setweight(to_tsvector('simple', COALESCE(description, '')), 'B')")


def fts_dictionary_mismatch(sample: int = 200) -> int:
    """Số dòng (trong `sample` dòng đầu) có fts_tokens KHÁC biểu diễn 'simple' mà code mong đợi.
    > 0 nghĩa là cột được tạo bằng cách khác (vd notebook cũ dùng 'english' có stemming: 'nurse' -> 'nurs'),
    khiến to_tsquery('simple', 'nurse') không khớp gì."""
    conn = get_db_connection()
    if not conn:
        return -1
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM (SELECT fts_tokens IS DISTINCT FROM {_FTS_EXPR} AS diff "
                        "FROM job_postings LIMIT %s) t WHERE diff;", (sample,))
            return cur.fetchone()[0]
    finally:
        conn.close()


def rebuild_fts_tokens() -> None:
    """Build lại TOÀN BỘ fts_tokens bằng dictionary 'simple' (không stemming — dùng được cho cả CV/JD
    tiếng Việt về sau), khớp với trigger và mọi truy vấn trong sparse_search.py / search.py.
    Backfill trong create_job_postings_table() chỉ điền dòng NULL nên không sửa được dữ liệu cũ nạp bằng
    'english'. Bỏ GIN index trước khi UPDATE (nhanh hơn nhiều) rồi tạo lại, cuối cùng ANALYZE."""
    create_job_postings_table()  # đảm bảo function + trigger 'simple' tồn tại cho các lần ingest sau
    conn = get_db_connection()
    if not conn:
        return
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            t0 = time.perf_counter()
            cur.execute("DROP INDEX IF EXISTS job_postings_fts_idx;")
            cur.execute(f"UPDATE job_postings SET fts_tokens = {_FTS_EXPR};")
            print(f"Đã cập nhật {cur.rowcount} dòng fts_tokens ({time.perf_counter() - t0:.0f}s), đang tạo lại GIN index...")
            cur.execute("CREATE INDEX job_postings_fts_idx ON job_postings USING GIN (fts_tokens);")
            cur.execute("ANALYZE job_postings;")
            print(f"Xong sau {time.perf_counter() - t0:.0f}s.")
    finally:
        conn.close()
    rebuild_term_df()


def rebuild_term_df() -> None:
    """Bảng fts_term_df(word, ndoc): mỗi từ trong fts_tokens xuất hiện ở bao nhiêu job. Nhánh keyword dùng nó để
    chọn từ HIẾM của query (IDF) — chọn theo tần suất trong query thì toàn từ phổ biến ("management"),
    OR khớp ~98% bảng và ts_rank_cd phải chấm gần hết 94k dòng (30 s khi cache lạnh). Dựng lại sau mỗi lần ingest."""
    conn = get_db_connection()
    if not conn:
        return
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            t0 = time.perf_counter()
            cur.execute("DROP TABLE IF EXISTS fts_term_df;")
            cur.execute("CREATE TABLE fts_term_df AS SELECT word, ndoc FROM ts_stat('SELECT fts_tokens FROM job_postings');")
            cur.execute("ALTER TABLE fts_term_df ADD PRIMARY KEY (word);")
            cur.execute("SELECT count(*) FROM fts_term_df;")
            print(f"fts_term_df: {cur.fetchone()[0]} từ ({time.perf_counter() - t0:.0f}s).")
    finally:
        conn.close()


def fetch_term_df(words: list) -> tuple:
    """({word: ndoc}, tổng số job). Bảng chưa dựng -> ({}, 0) để nơi gọi rơi về cách chọn từ cũ."""
    conn = get_db_connection()
    if not conn:
        return {}, 0
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('fts_term_df');")
            if cur.fetchone()[0] is None:
                return {}, 0
            cur.execute("SELECT word, ndoc FROM fts_term_df WHERE word = ANY(%s);", (list(words),))
            df = dict(cur.fetchall())
            cur.execute("SELECT reltuples::bigint FROM pg_class WHERE relname = 'job_postings';")
            return df, int(cur.fetchone()[0])
    finally:
        conn.close()


# --------------------------------------------------------------------------
# Kỹ năng job do LLM trích (agent/explain.py) — lưu cạnh job để mỗi job chỉ trích MỘT lần
# --------------------------------------------------------------------------
def ensure_job_skills_columns() -> None:
    """Thêm cột job_skills (JSONB: danh sách kỹ năng) + job_skills_model (model đã trích) nếu chưa có.
    Tách riêng khỏi create_job_postings_table() vì hàm đó dựng lại GIN index (chậm)."""
    conn = get_db_connection()
    if not conn:
        return
    try:
        with conn, conn.cursor() as cur:
            cur.execute("ALTER TABLE job_postings ADD COLUMN IF NOT EXISTS job_skills JSONB;")
            cur.execute("ALTER TABLE job_postings ADD COLUMN IF NOT EXISTS job_skills_model TEXT;")
    finally:
        conn.close()


def fetch_job_skills(job_ids: list, model: str) -> dict:
    """{job_id: [kỹ năng]} cho các job đã trích bằng đúng `model` (một truy vấn cho cả lô)."""
    if not job_ids:
        return {}
    conn = get_db_connection()
    if not conn:
        return {}
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT job_id, job_skills FROM job_postings "
                        "WHERE job_id = ANY(%s) AND job_skills IS NOT NULL AND job_skills_model = %s;",
                        ([str(j) for j in job_ids], model))
            return {str(r[0]): list(r[1]) for r in cur.fetchall()}
    except psycopg2.Error:  # cột chưa tồn tại (chưa chạy ensure_job_skills_columns) -> coi như chưa có
        return {}
    finally:
        conn.close()


def store_job_skills(rows: list, model: str) -> int:
    """rows = [(job_id, [kỹ năng])]. Trả số dòng đã ghi."""
    from psycopg2.extras import Json, execute_batch

    if not rows:
        return 0
    conn = get_db_connection()
    if not conn:
        return 0
    try:
        with conn, conn.cursor() as cur:
            execute_batch(cur, "UPDATE job_postings SET job_skills = %s, job_skills_model = %s WHERE job_id = %s;",
                          [(Json(skills), model, str(jid)) for jid, skills in rows])
        return len(rows)
    finally:
        conn.close()


def fetch_phrase_vectors(phrases: list, model: str) -> dict:
    """{cụm: bytes float32} đã encode bằng `model` (bảng skill_phrase_emb, một truy vấn cho cả lô).
    Bảng chưa có -> {} (store_phrase_vectors tự tạo)."""
    if not phrases:
        return {}
    conn = get_db_connection()
    if not conn:
        return {}
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT phrase, emb FROM skill_phrase_emb WHERE model = %s AND phrase = ANY(%s);",
                        (model, list(phrases)))
            return {r[0]: bytes(r[1]) for r in cur.fetchall()}
    except psycopg2.Error:
        return {}
    finally:
        conn.close()


def store_phrase_vectors(rows: list, model: str) -> int:
    """rows = [(cụm, bytes float32)] — vector bge-m3 của cụm kỹ năng (agent/explain.SkillMatcher), dùng lại giữa
    các lượt: encode trên CPU ~50 ms/cụm, kỹ năng job lặp lại nhiều ("Customer service", "Microsoft Excel")."""
    from psycopg2.extras import execute_values

    if not rows:
        return 0
    conn = get_db_connection()
    if not conn:
        return 0
    try:
        with conn, conn.cursor() as cur:
            cur.execute("CREATE TABLE IF NOT EXISTS skill_phrase_emb (model TEXT NOT NULL, phrase TEXT NOT NULL, "
                        "emb BYTEA NOT NULL, PRIMARY KEY (model, phrase));")
            execute_values(cur, "INSERT INTO skill_phrase_emb (model, phrase, emb) VALUES %s ON CONFLICT DO NOTHING;",
                           [(model, p, psycopg2.Binary(b)) for p, b in rows])
        return len(rows)
    finally:
        conn.close()


def jobs_missing_skills(model: str, limit: int, vn_only: bool = False) -> list:
    """Job chưa có kỹ năng của `model` (theo id tăng dần — chạy lại tiếp từ chỗ dừng). vn_only: chỉ tin ITviec / VietnamWorks."""
    conn = get_db_connection()
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT job_id, title, description FROM job_postings "
                        "WHERE (job_skills IS NULL OR job_skills_model IS DISTINCT FROM %s)"
                        + (" AND source IN ('itviec', 'vietnamworks')" if vn_only else "") + " ORDER BY id LIMIT %s;",
                        (model, limit))
            return [{"job_id": str(r[0]), "title": r[1], "description": r[2]} for r in cur.fetchall()]
    finally:
        conn.close()


def count_job_skills(model: str) -> tuple:
    """(số job đã có kỹ năng của model, tổng số job)."""
    conn = get_db_connection()
    if not conn:
        return (0, 0)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FILTER (WHERE job_skills_model = %s), count(*) FROM job_postings;", (model,))
            return tuple(cur.fetchone())
    finally:
        conn.close()


# Cac phase ma pg_stat_progress_create_index co the tra ve, dich sang
# tieng Viet de log de doc hon. Danh sach nay lay tu tai lieu chinh
# thuc cua PostgreSQL (khong day du 100% moi phien ban, nhung du cho
# cac phase pho bien khi build ivfflat).
_PHASE_LABELS = {
    "initializing": "Khởi tạo",
    "waiting for writers before build": "Chờ các writer khác",
    "building index": "Đang xây dựng index (quét + phân cụm vector)",
    "waiting for parallel workers": "Chờ worker song song",
    "loading tuples in tree": "Đang nạp tuple vào cây index",
}


def _watch_index_progress(stop_event: threading.Event, poll_interval: float = 1.5) -> None:
    """Chạy trong 1 thread riêng SONG SONG với thread đang thực thi
    CREATE INDEX: mở một connection RIÊNG (bắt buộc, vì connection đang
    chạy CREATE INDEX bị block, không thể tự poll chính nó), rồi định kỳ
    đọc view hệ thống pg_stat_progress_create_index để in tiến độ dạng
    "phase hiện tại + số tuple đã xử lý / tổng số".

    View này chỉ có dữ liệu trong lúc CREATE INDEX đang chạy trên CÙNG
    session/backend tạo ra nó — nên ta lọc theo tương quan với bảng
    'job_postings' qua JOIN pg_class, không cần biết chính xác PID.

    Nếu phiên bản PostgreSQL quá cũ (không có view này, cần PG >= 12),
    hàm tự bắt lỗi và im lặng dừng poll — không làm crash quá trình
    build index chính.
    """
    progress_conn = None
    try:
        progress_conn = get_db_connection()
        if not progress_conn:
            print("[build-index] Không mở được connection riêng để theo dõi tiến độ — bỏ qua phần progress bar.")
            return

        progress_conn.autocommit = True
        pcur = progress_conn.cursor()
        last_line_len = 0

        while not stop_event.is_set():
            try:
                pcur.execute(
                    """
                    SELECT phase, blocks_done, blocks_total, tuples_done, tuples_total
                    FROM pg_stat_progress_create_index p
                    JOIN pg_class c ON c.oid = p.index_relid OR c.oid = p.relid
                    WHERE c.relname IN ('job_postings', 'job_postings_embedding_idx')
                    LIMIT 1;
                    """
                )
                row = pcur.fetchone()
            except Exception:
                # View co the chua san sang ngay khi CREATE INDEX moi
                # bat dau, hoac PG version qua cu khong co view nay.
                row = None

            if row:
                phase, blocks_done, blocks_total, tuples_done, tuples_total = row
                phase_label = _PHASE_LABELS.get(phase, phase or "?")

                # Uu tien hien thi theo tuple (dung nhat voi buoc phan
                # cum vector cua ivfflat), fallback ve block neu tuple
                # chua co so lieu (VD dang o phase khoi tao).
                if tuples_total and tuples_total > 0:
                    pct = 100.0 * tuples_done / tuples_total
                    detail = f"{tuples_done}/{tuples_total} tuples ({pct:.1f}%)"
                elif blocks_total and blocks_total > 0:
                    pct = 100.0 * blocks_done / blocks_total
                    detail = f"{blocks_done}/{blocks_total} blocks ({pct:.1f}%)"
                else:
                    detail = "đang khởi tạo..."

                line = f"[build-index] {phase_label} — {detail}"
                # Ghi de dong hien tai (giong progress bar 1 dong) thay
                # vi in nhieu dong lien tiep gay roi log.
                padding = max(0, last_line_len - len(line))
                print("\r" + line + (" " * padding), end="", flush=True)
                last_line_len = len(line)

            time.sleep(poll_interval)
    except Exception as e:
        print(f"\n[build-index] Dừng theo dõi tiến độ do lỗi: {e}")
    finally:
        if progress_conn:
            try:
                progress_conn.close()
            except Exception:
                pass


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

    TIẾN ĐỘ: bước CREATE INDEX (thường là bước lâu nhất, có thể mất
    vài phút với dataset lớn) chạy trong 1 thread, song song một thread
    khác định kỳ poll view pg_stat_progress_create_index (PostgreSQL
    >= 12) qua MỘT connection riêng và in tiến độ dạng 1 dòng cập nhật
    liên tục (phase hiện tại + số tuple đã xử lý/tổng số + %). Nếu
    server không hỗ trợ view này, phần progress tự tắt mà không ảnh
    hưởng tới việc build index chính.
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

        # Khoi dong thread theo doi tien do TRUOC khi goi CREATE INDEX,
        # vi CREATE INDEX se block thread chinh cho toi khi xong.
        stop_event = threading.Event()
        progress_thread = threading.Thread(
            target=_watch_index_progress,
            args=(stop_event,),
            daemon=True,
        )
        progress_thread.start()

        try:
            query = sql.SQL(
                """
                CREATE INDEX job_postings_embedding_idx
                ON job_postings
                USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = {});
                """
            ).format(sql.Literal(lists_param))
            cur.execute(query)
        finally:
            # Dung thread theo doi ngay khi CREATE INDEX xong (thanh
            # cong hay loi deu can dung), roi xoa dong progress cuoi
            # cung de in thong bao ket qua tren dong sach.
            stop_event.set()
            progress_thread.join(timeout=5)
            print()  # xuong dong sau dong progress dang ghi de

        print("Tạo chỉ mục 'job_postings_embedding_idx' thành công!")
    except Exception as e:
        print(f"Lỗi trong quá trình tạo index: {e}")
    finally:
        cur.close()
        conn.close()


def get_db_connection():
    """Tương đương hàm get_db_connection() trong notebook gốc (cell 13).

    THÊM connect_timeout=10: bản gốc không set timeout nào, nên khi
    Postgres đi qua ngrok tunnel bị nghẽn/rớt ngầm (không reject, chỉ
    im lặng), psycopg2.connect() sẽ treo VÔ HẠN mà không báo lỗi — đây
    rất có thể là nguyên nhân "treo 15 phút không rõ lý do" quan sát
    được (mỗi vòng lặp mở 1 connection MỚI hoàn toàn, không pooling).
    Với connect_timeout=10, nếu tunnel có vấn đề, sẽ thấy exception rõ
    ràng sau tối đa 10s thay vì treo vô thời hạn."""
    try:
        conn = psycopg2.connect(settings.database_url, connect_timeout=10)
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
