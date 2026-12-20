"""Local experiment artifacts. No queue, database, or model imports."""
import fcntl
import hashlib
import json
import os
import re
import secrets
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ricardovsky.storage.data_dir import DataDir


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


class ExperimentReader:
    """Manifest-only view shared with the API. No checkpoint reads or release operations."""

    def __init__(self, data, family, filename):
        self.root = data.root / "experiments" / family
        self.active = data.models / filename

    @property
    def pending(self):
        return self.active.with_suffix(".pending.json")

    def read(self, run_id):
        if not re.fullmatch(r"\d{8}T\d{6}Z-[a-f0-9]{8}", run_id):
            raise ValueError(f"invalid run ID: {run_id}")
        folder = self.root / run_id
        manifest = folder / "manifest.json"
        if folder.is_symlink() or manifest.is_symlink():
            raise ValueError("expected a local run directory and manifest")
        record = json.loads(manifest.read_text())
        if not isinstance(record, dict) or record.get("schema") != 1 or record.get("run_id") != run_id:
            raise ValueError(f"invalid experiment: {run_id}")
        return record

    def records(self):
        for path in sorted(self.root.glob("*/manifest.json"), reverse=True):
            try:
                yield self.read(path.parent.name)
            except (OSError, ValueError):
                yield {"run_id": path.parent.name, "status": "unreadable"}

    def legacy_report(self, record):
        """Only for an already validated run. Legacy reports can be large, so bound the dashboard read."""
        path = self.root / record["run_id"] / "report.md"
        try:
            if path.is_symlink() or not path.is_file():
                return ""
            with path.open() as source:
                return source.read(128 * 1024)
        except (OSError, UnicodeError):
            return ""

    def active_id(self):
        if self.pending.exists():
            return "release pending recovery"
        if not self.active.is_file():
            return "none"
        try:
            return json.loads(self.active.with_suffix(".json").read_text()).get("run_id") or "legacy"
        except (OSError, ValueError, AttributeError):
            return "legacy"


class Experiments(ExperimentReader):
    """One directory per run. Only a completed manifest makes a checkpoint eligible for promotion."""

    def __init__(self, data, family, filename, validate):
        super().__init__(data, family, filename)
        self.validate = validate

    @contextmanager
    def run(self, record):
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        folder = self.root / f"{stamp}-{secrets.token_hex(4)}"
        folder.mkdir(parents=True)
        record.update(schema=1, run_id=folder.name, started=now(), status="running")
        manifest = folder / "manifest.json"
        DataDir.write_atomic(manifest, json.dumps(record, indent=2))
        try:
            yield folder
            pending = folder / (self.active.name + ".part")
            checkpoint = pending.read_bytes()
            if not checkpoint:
                raise ValueError("empty checkpoint")
            pending.replace(folder / self.active.name)
            record.update(sha256=digest(checkpoint), status="completed")
        except BaseException as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            record["finished"] = now()
            DataDir.write_atomic(manifest, json.dumps(record, indent=2))

    def check_export(self, path):
        if path.suffix != ".pt":
            raise ValueError("--out must end in .pt")
        if path.resolve().is_relative_to(self.active.parent.resolve()) or path.resolve().is_relative_to(self.root.parent.resolve()):
            raise ValueError("--out cannot point into managed models or runs")
        for file in (path, path.with_suffix(".json")):
            if file.exists() or file.is_symlink():
                raise ValueError(f"refusing to overwrite {file}")

    def export(self, run_id, path):
        self.check_export(path)
        weights, metadata = self.candidate(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Hard-link completed files so a concurrent export cannot overwrite an existing destination.
        with TemporaryDirectory(dir=path.parent) as folder:
            checkpoint, info = Path(folder) / "checkpoint", Path(folder) / "metadata"
            checkpoint.write_bytes(weights)
            info.write_bytes(metadata)
            sidecar = path.with_suffix(".json")
            os.link(info, sidecar)
            try:
                os.link(checkpoint, path)
            except OSError:
                sidecar.unlink()
                raise

    def candidate(self, run_id):
        record = self.read(run_id)
        if record.get("status") != "completed":
            raise ValueError(f"{run_id} is not complete")
        path = self.root / run_id / self.active.name
        if path.is_symlink():
            raise ValueError("expected a local checkpoint")
        weights = path.read_bytes()
        if not weights or digest(weights) != record.get("sha256"):
            raise ValueError(f"{run_id}: checkpoint checksum mismatch")
        return weights, json.dumps(record, indent=2).encode()

    def promote(self, run_id):
        weights, metadata = self.candidate(run_id)
        self.validate(weights, json.loads(metadata))
        self._activate((weights, metadata))

    def rollback(self):
        self._activate(None)

    def _activate(self, candidate):
        """Serialize switches. Save the previous pair (including legacy files) before changing either.
        Replace the checkpoint last, in one rename. The worker only reads the checkpoint."""
        models = self.active.parent
        models.mkdir(parents=True, exist_ok=True)
        with (models / f".{self.active.name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._recover()
            self._switch(candidate)

    @property
    def previous(self):
        return self.active.with_suffix(".previous.json")

    def _recover(self):
        """The atomic checkpoint rename is the commit point. Repair a crash on either side of it."""
        if not self.pending.exists():
            return
        transition = json.loads(self.pending.read_text())
        current = checksum(self.active.read_bytes()) if self.active.exists() else None
        before, after = transition["before"], transition["after"]
        if current == after[0]:
            DataDir.write_atomic(self.previous, json.dumps(transition))
        elif current == before[0]:
            replace(self.active.with_suffix(".json"), self._restore(before[1]))
        else:
            raise ValueError("checkpoint changed during an interrupted release")
        self.pending.unlink()

    def _switch(self, candidate):
        files = (self.active, self.active.with_suffix(".json"))
        current = tuple(path.read_bytes() if path.exists() else None for path in files)
        if candidate is None:
            if not self.previous.exists():
                raise ValueError("no previous model to restore")
            backup = json.loads(self.previous.read_text())
            if backup["after"] != list(map(checksum, current)):
                raise ValueError("active files changed since promotion")
            weights, metadata = backup["before"]
            candidate = self._restore(weights), self._restore(metadata)
        if current[0] == candidate[0]:
            if current != candidate:
                raise ValueError("same checkpoint with different metadata")
            return
        transition = {"before": [self._snapshot(content) for content in current], "after": list(map(checksum, candidate))}
        DataDir.write_atomic(self.pending, json.dumps(transition))
        try:
            replace(files[1], candidate[1])
            replace(files[0], candidate[0])
        finally:
            self._recover()

    def _snapshot(self, content):
        if content is None:
            return None
        key = digest(content)
        folder = self.active.parent / ".history"
        folder.mkdir(exist_ok=True)
        path = folder / key
        if not path.exists() or digest(path.read_bytes()) != key:
            replace(path, content)
        return key

    def _restore(self, key):
        if key is None:
            return None
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("invalid backup key")
        data = (self.active.parent / ".history" / key).read_bytes()
        if digest(data) != key:
            raise ValueError("backup checksum mismatch")
        return data


def checksum(content):
    return digest(content) if content is not None else None


def replace(path, content):
    if content is None:
        path.unlink(missing_ok=True)
        return
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        staged.write_bytes(content)
        os.replace(staged, path)
