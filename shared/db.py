"""SQLite access (TLD-0002): one connect() for every connection, forward-only migrations keyed by user_version."""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DATA = Path(os.environ.get("RICARDOVSKY_DATA", "data"))  # videos + DB; /srv/data in the container
DB = DATA / "ricardovsky.db"
HEARTBEAT = DATA / ".worker"  # touched by worker.py every 2 s; the API reads its age (TLD-0007)
MIGRATIONS = [(Path(__file__).parent / f).read_text() for f in ("schema.sql", "schema-2-jobs.sql")]  # index i -> user_version i+1


def connect(path=None):
    con = sqlite3.connect(path or DB, timeout=5)  # = busy_timeout: wait up to 5 s for the other process's write lock
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")  # off by default, per connection
    con.execute("PRAGMA journal_mode = WAL")
    return con


@contextmanager
def session():
    """One connection per request; commits on success, rolls back on exception."""
    con = connect()
    try:
        with con:
            yield con
    finally:
        con.close()


def migrate():
    DATA.mkdir(parents=True, exist_ok=True)
    con = connect()
    try:
        v = con.execute("PRAGMA user_version").fetchone()[0]
        for i, sql in enumerate(MIGRATIONS[v:], start=v + 1):
            con.executescript(f"BEGIN; {sql}\nPRAGMA user_version = {i}; COMMIT;")  # i is an int
    finally:
        con.close()
