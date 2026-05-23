import sqlite3
import os
path = os.path.abspath('trident_fallback.db')
print('db path', path, 'exists', os.path.exists(path))
conn = sqlite3.connect(path)
cur = conn.cursor()
cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
print('tables', cur.fetchall())
for table in ['analysis_request','analysisrequests','request','requests','analysis','analysisrequest']:
    try:
        cur.execute(f'SELECT count(*) FROM {table}')
        print(table, cur.fetchone()[0])
    except Exception as e:
        print('skip', table, type(e).__name__)
conn.close()
