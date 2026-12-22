"""SQLite access (TLD-0002): one connect() for every connection, forward-only migrations keyed by user_version."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from ricardovsky.domain.errors import Invalid

STEPS = ("schema.sql", "schema-2-jobs.sql", "schema-3-stroke-types.sql", "schema-4-stroke-sets.sql", "schema-5-court.sql",
         "schema-6-objects.sql", "schema-7-picks.sql", "schema-8-labels.sql",
         "schema-9-camera.sql", "schema-10-player-person.sql", "schema-11-feedback.sql",
         "schema-12-stroke-reviews.sql")
MIGRATIONS = [(Path(__file__).parent / "migrations" / f).read_text() for f in STEPS]  # index i -> user_version i+1


class Database:
    """One SQLite file: its connections, its transactions and its migrations. Only storage/ sees sqlite3."""

    def __init__(self, path, migrations=MIGRATIONS):
        self.path, self.migrations = Path(path), migrations

    def connect(self, read_only=False):
        if read_only:
            con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            return con
        con = sqlite3.connect(self.path, timeout=5)  # = busy_timeout: wait up to 5 s for the other process's write lock
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")  # off by default, per connection
        con.execute("PRAGMA journal_mode = WAL")
        return con

    @contextmanager
    def session(self, read_only=False):
        """One connection and one transaction, for a request or a worker write: commits on success, rolls back on
        an exception. Yields the Repos over it. A constraint the DB refused (a CHECK, a foreign key, a UNIQUE name)
        comes out as Invalid, with SQLite's message."""
        from ricardovsky.storage.repos import Repos

        con = self.connect(read_only)
        try:
            with con:
                yield Repos(con)
        except sqlite3.IntegrityError as e:
            raise Invalid(str(e)) from None
        finally:
            con.close()

    def migrate(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = self.connect()
        try:
            v = con.execute("PRAGMA user_version").fetchone()[0]
            for i, sql in enumerate(self.migrations[v:], start=v + 1):
                con.executescript(f"BEGIN; {sql}\nPRAGMA user_version = {i}; COMMIT;")  # i is an int
        finally:
            con.close()

    def version(self):
        con = self.connect()
        try:
            return con.execute("PRAGMA user_version").fetchone()[0]
        finally:
            con.close()
