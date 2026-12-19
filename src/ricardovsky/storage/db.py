"""SQLite access (TLD-0002): one connect() for every connection, forward-only migrations keyed by user_version."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from ricardovsky.storage import files

DB = files.DATA / "ricardovsky.db"
STEPS = ("schema.sql", "schema-2-jobs.sql", "schema-3-stroke-types.sql", "schema-4-stroke-sets.sql", "schema-5-court.sql", "schema-6-objects.sql")
MIGRATIONS = [(Path(__file__).parent / "migrations" / f).read_text() for f in STEPS]  # index i -> user_version i+1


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
    files.DATA.mkdir(parents=True, exist_ok=True)
    con = connect()
    try:
        v = con.execute("PRAGMA user_version").fetchone()[0]
        for i, sql in enumerate(MIGRATIONS[v:], start=v + 1):
            con.executescript(f"BEGIN; {sql}\nPRAGMA user_version = {i}; COMMIT;")  # i is an int
    finally:
        con.close()
