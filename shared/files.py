"""The data/ directory: its root and layout, which the backend and the worker must agree on (stdlib only)."""
import os
from pathlib import Path

DATA = Path(os.environ.get("RICARDOVSKY_DATA", "data"))  # videos + DB; /srv/data in the container
POSES = DATA / "poses"
HEARTBEAT = DATA / ".worker"  # touched by the worker every 2 s; the API reads its age (TLD-0007)


def video_path(filename):
    return DATA / filename


def pose_path(filename):
    """The pose file (contract v1) of a video in data/."""
    return POSES / f"{filename}.json"


def write_atomic(path, text, before_replace=None):
    """path.part, then os.replace: a reader never sees half a file, and a failure keeps the previous one.
    before_replace() runs once the .part is written; an exception it raises cancels the replace."""
    part = path.with_name(path.name + ".part")
    try:
        part.write_text(text)
        if before_replace:
            before_replace()
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
