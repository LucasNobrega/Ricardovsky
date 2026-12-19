"""The composition root (TLD-0015): the one place that reads the environment and builds the shared objects.
The API, the worker and the CLI take what they need from App.get(); nothing else constructs them."""
import functools
import os

from ricardovsky import config
from ricardovsky.storage.data_dir import DataDir
from ricardovsky.storage.database import Database


class App:
    def __init__(self, data):
        self.data = data
        self.db = Database(data.db)

    @functools.cached_property
    def api(self):
        """The API's services (built on first use: the worker never needs them)."""
        from ricardovsky.api.services import Services

        return Services(self)

    @property
    def settings(self):
        return config.load()  # cached per process; tests clear the cache to change it

    @classmethod
    @functools.cache
    def get(cls):
        return cls(DataDir(os.environ.get("RICARDOVSKY_DATA", "data")))
