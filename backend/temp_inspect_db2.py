import sqlite3
import os
path = os.path.abspath('trident_fallback.db')
conn = sqlite3.connect(path)
cur = conn.cursor()
cur.execute("PRAGMA table_info('analysis_requests');")
print('schema', cur.fetchall())
cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
print('tables', cur.fetchall())
cur.execute("SELECT * FROM analysis_requests LIMIT 10;")
rows = cur.fetchall()
print('row count', len(rows))
for row in rows:
    print(row)
conn.close()
