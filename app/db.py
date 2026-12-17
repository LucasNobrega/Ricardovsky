"""SQLite access (TLD-0002): one connect() for every connection, forward-only migrations keyed by user_version."""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DATA = Path(os.environ.get("RICARDOVSKY_DATA", "data"))  # videos + DB; /srv/data in the container
DB = DATA / "ricardovsky.db"
MIGRATIONS = [(Path(__file__).parent / "schema.sql").read_text()]  # index i -> user_version i+1


def connect(path=None):
    con = sqlite3.connect(path or DB)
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
