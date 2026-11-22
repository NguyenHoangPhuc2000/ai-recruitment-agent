from db import get_db_connection

conn = get_db_connection()
cur = conn.cursor()
cur.execute("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'job_postings';")
for row in cur.fetchall():
    print(row[0])
    print(row[1])
    print('---')
cur.close()
conn.close()
