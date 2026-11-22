"""
check_locks.py
---------------
Kiem tra xem co session/lock nao dang "ket dinh" tren bang job_postings
khong - vi cac lan chay build-index truoc bi Ctrl+C giua chung co the
de lai session/transaction "mo cua" (idle in transaction) giu lock,
khien cau lenh SELECT COUNT(*) don gian cung bi block vo han.
"""

from db import get_db_connection

conn = get_db_connection()
conn.autocommit = True
cur = conn.cursor()

print("=== CAC SESSION DANG KET NOI TOI DATABASE NAY ===")
cur.execute("""
    SELECT pid, state, query_start, state_change, wait_event_type, wait_event,
           left(query, 100) as query_preview
    FROM pg_stat_activity
    WHERE datname = current_database()
    ORDER BY query_start;
""")
for row in cur.fetchall():
    print(row)

print()
print("=== CAC LOCK DANG GIU TREN BANG job_postings ===")
cur.execute("""
    SELECT l.pid, l.mode, l.granted, a.state, a.query_start,
           left(a.query, 100) as query_preview
    FROM pg_locks l
    JOIN pg_stat_activity a ON a.pid = l.pid
    JOIN pg_class c ON c.oid = l.relation
    WHERE c.relname = 'job_postings';
""")
for row in cur.fetchall():
    print(row)

cur.close()
conn.close()
