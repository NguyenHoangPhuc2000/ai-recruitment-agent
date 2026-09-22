"""
kill_stuck_sessions.py
------------------------
Kill toan bo cac session dang "active" tren database nhung KHONG PHAI
la session hien tai cua chinh script nay - day la cach don gian nhat
de don sach cac connection bi bo roi tu nhung lan Ctrl+C truoc (Ctrl+C
kill duoc process Python nhung KHONG kill duoc session phia
PostgreSQL, session do van song va giu lock vo han).

CAN THAN: se kill CA CAC QUERY DANG CHAY THAT (khong chi cac session
bi bo roi) neu ban dang co ai khac dung chung database cung luc. Vi
day la Docker Postgres ca nhan cho 1 nguoi dung nen an toan de chay.
"""

from db import get_db_connection

conn = get_db_connection()
conn.autocommit = True
cur = conn.cursor()

my_pid = conn.get_backend_pid()
print(f"PID cua chinh script nay (se KHONG bi kill): {my_pid}")

cur.execute("""
    SELECT pid, state, query_start, left(query, 80) as query_preview
    FROM pg_stat_activity
    WHERE datname = current_database()
      AND pid <> pg_backend_pid();
""")
rows = cur.fetchall()

if not rows:
    print("Khong co session nao khac dang mo. Sach se.")
else:
    print(f"Tim thay {len(rows)} session khac. Dang kill tung cai...")
    for row in rows:
        pid = row[0]
        try:
            cur.execute("SELECT pg_terminate_backend(%s);", (pid,))
            result = cur.fetchone()[0]
            print(f"  PID {pid}: terminate={'thanh cong' if result else 'that bai'} "
                  f"(query: {row[3]})")
        except Exception as e:
            print(f"  PID {pid}: LOI khi kill - {e}")

cur.close()
conn.close()
print("XONG.")
