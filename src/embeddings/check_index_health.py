"""
check_index_health.py
-----------------------
Kiem tra xem index job_postings_embedding_idx co dang o trang thai
INVALID khong - dieu nay co the xay ra neu qua trinh CREATE INDEX bi
ngat giua chung (Ctrl+C, hoac bi pg_terminate_backend() giet session
dang chay no). Mot index INVALID van "ton tai" va co the duoc Postgres
dung trong query plan, nhung du lieu ben trong co the khong day du/sai,
gay ra hanh vi bat thuong (bao gom co the la vong lap cham/khong bao
gio ket thuc trong mot so truong hop).
"""

from db import get_db_connection

conn = get_db_connection()
conn.autocommit = True
cur = conn.cursor()

cur.execute("""
    SELECT
        i.relname AS index_name,
        idx.indisvalid AS is_valid,
        idx.indisready AS is_ready,
        idx.indislive AS is_live
    FROM pg_index idx
    JOIN pg_class i ON i.oid = idx.indexrelid
    WHERE i.relname = 'job_postings_embedding_idx';
""")
row = cur.fetchone()
if row is None:
    print("Index 'job_postings_embedding_idx' KHONG TON TAI.")
else:
    print(f"Index: {row[0]}")
    print(f"  is_valid = {row[1]}  (False = index HONG/dang dang, KHONG nen dung)")
    print(f"  is_ready = {row[2]}")
    print(f"  is_live  = {row[3]}")

cur.close()
conn.close()
