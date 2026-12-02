"""SQLite WAL ledger: each worker appends a transaction; no shared mutable JSON files."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from threading import RLock
from uuid import uuid4


def now():
    return datetime.now(timezone.utc).isoformat()


class Ledger:
    def __init__(self, root: Path):
        # One server owns this ledger. Serialize its SQLite connections, including
        # read transactions, to avoid NFS lock contention with page progress writes.
        self._lock = RLock()
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / 'ledger.sqlite3'
        with self.connection() as db:
            mode = os.getenv('CANOPY_SQLITE_JOURNAL_MODE', 'WAL').upper()
            if mode not in ('WAL', 'DELETE'):
                raise ValueError('Unsupported SQLite journal mode')
            db.execute(f'PRAGMA journal_mode={mode}')
            db.executescript('''
            CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pages(project TEXT, number INTEGER, body TEXT NOT NULL, PRIMARY KEY(project,number));
            CREATE TABLE IF NOT EXISTS evidence(project TEXT, number INTEGER, body TEXT NOT NULL, PRIMARY KEY(project,number));
            CREATE TABLE IF NOT EXISTS systems(project TEXT, id TEXT, body TEXT NOT NULL, PRIMARY KEY(project,id));
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT, at TEXT, kind TEXT, body TEXT);
            CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, body TEXT NOT NULL);
            ''')

    @contextmanager
    def connection(self):
        with self._lock:
            db = sqlite3.connect(self.path, timeout=30)
            db.row_factory = sqlite3.Row
            try:
                yield db
                db.commit()
            finally:
                db.close()

    def create(self, name, digest):
        project = dict(id=uuid4().hex, name=name, digest=digest, created=now(),
                       status='indexing', stage='Indexing PDF', warnings=[], options={})
        with self.connection() as db:
            db.execute('INSERT INTO projects VALUES (?,?)', (project['id'], json.dumps(project)))
        return project

    def project(self, pid):
        with self.connection() as db:
            row = db.execute('SELECT body FROM projects WHERE id=?', (pid,)).fetchone()
        return json.loads(row['body']) if row else None

    def projects(self):
        with self.connection() as db:
            return [json.loads(r[0]) for r in db.execute('SELECT body FROM projects ORDER BY rowid DESC')]

    def update(self, pid, **fields):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            p = json.loads(db.execute('SELECT body FROM projects WHERE id=?', (pid,)).fetchone()[0])
            p.update(fields)
            db.execute('UPDATE projects SET body=? WHERE id=?', (json.dumps(p), pid))
        return p

    def put(self, table, pid, key, body):
        if table not in ('pages', 'evidence', 'systems'):
            raise ValueError('Unknown ledger table')
        with self.connection() as db:
            db.execute(f'INSERT OR REPLACE INTO {table} VALUES (?,?,?)', (pid, key, json.dumps(body)))

    def rows(self, table, pid):
        if table not in ('pages', 'evidence', 'systems'):
            raise ValueError('Unknown ledger table')
        order = 'id' if table == 'systems' else 'number'
        with self.connection() as db:
            return [json.loads(r[0]) for r in db.execute(f'SELECT body FROM {table} WHERE project=? ORDER BY {order}', (pid,))]

    def clear_systems(self, pid):
        with self.connection() as db:
            db.execute('DELETE FROM systems WHERE project=?', (pid,))

    def event(self, pid, kind, body):
        with self.connection() as db:
            db.execute('INSERT INTO events(project,at,kind,body) VALUES (?,?,?,?)', (pid, now(), kind, json.dumps(body)))

    def events(self, pid):
        with self.connection() as db:
            return [dict(seq=r['seq'], at=r['at'], kind=r['kind'], **json.loads(r['body']))
                    for r in db.execute('SELECT * FROM events WHERE project=? ORDER BY seq', (pid,))]

    def cached(self, key):
        with self.connection() as db:
            r = db.execute('SELECT body FROM cache WHERE key=?', (key,)).fetchone()
        return json.loads(r[0]) if r else None

    def cache(self, key, body):
        with self.connection() as db:
            db.execute('INSERT OR REPLACE INTO cache VALUES (?,?)', (key, json.dumps(body)))
