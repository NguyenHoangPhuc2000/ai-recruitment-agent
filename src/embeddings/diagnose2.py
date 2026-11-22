import sys
import time

print("BUOC 1: import config...", flush=True)
t0 = time.perf_counter()
from config import settings
print(f"  OK ({time.perf_counter()-t0:.2f}s)", flush=True)
print(f"  database_url = {settings.database_url}", flush=True)

print("BUOC 2: import psycopg2 truc tiep (khong qua db.py)...", flush=True)
import psycopg2
print("  OK", flush=True)

print("BUOC 3: psycopg2.connect() TRUC TIEP, co connect_timeout=5s...", flush=True)
t0 = time.perf_counter()
try:
    conn = psycopg2.connect(
        settings.database_url,
        connect_timeout=5,
    )
    print(f"  KET NOI THANH CONG ({time.perf_counter()-t0:.2f}s)", flush=True)
    cur = conn.cursor()
    cur.execute("SELECT 1;")
    print(f"  SELECT 1 -> {cur.fetchone()}", flush=True)
    cur.close()
    conn.close()
except Exception as e:
    print(f"  LOI sau {time.perf_counter()-t0:.2f}s: {type(e).__name__}: {e}", flush=True)
    sys.exit(1)

print("BUOC 4: goi db.get_db_connection() (ham that trong code)...", flush=True)
t0 = time.perf_counter()
from db import get_db_connection
conn2 = get_db_connection()
print(f"  Ket qua: {conn2} ({time.perf_counter()-t0:.2f}s)", flush=True)
if conn2:
    conn2.close()

print("XONG - khong bi treo o buoc nao ca.", flush=True)
