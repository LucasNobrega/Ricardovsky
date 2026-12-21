"""Stage reviewed intervals before split planning, then edit the draft until freeze."""
import fcntl
import json
from contextlib import contextmanager

from ricardovsky.domain.errors import Conflict, Invalid
from ricardovsky.domain.splits import ranges, reviewed_labels
from ricardovsky.storage.data_dir import DataDir
from ricardovsky.storage.experiments import fingerprint
from ricardovsky.storage.splits import check_library, load


@contextmanager
def editing(data):
    root = data.root / "splits"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".edit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def staged(data):
    path = data.root / "splits" / "reviewed.json"
    return json.loads(path.read_text()) if path.exists() else {}


def source(data, library):
    root = data.root / "splits"
    draft = root / "recordings.json"
    if (root / "frozen.json").exists():
        plan = load(data)
        check_library(plan["recordings"], library)
        return "frozen", None, plan["recordings"]
    if draft.exists():
        return "draft", draft, json.loads(draft.read_text())
    return "staged", root / "reviewed.json", staged(data)


def review(ctx, vid, change=None):
    try:
        if change is None:
            return intervals(ctx, vid, None)
        with editing(ctx.data):
            return intervals(ctx, vid, change)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise Invalid("Check the recording inventory and review intervals. " + str(exc)) from exc


def intervals(ctx, vid, change):
    with ctx.db.session(read_only=True) as session:
        video = session.videos.get(vid)
        name, duration = video["filename"], video["duration_s"]
        state, path, rows = source(ctx.data, session.videos.recordings())
        row = rows.get(name)
        if state != "staged" and (row is None or (state == "frozen" and row["split"] == "test")):
            if change:
                raise Conflict("Recording unavailable for review")
            return {"state": "unavailable", "reviewed": []}
        if row is None:
            row = {"duration_s": duration, "reviewed": []}
        if row["duration_s"] != duration:
            raise Conflict("Recording duration changed. Check the inventory.")
        saved = ranges(row["reviewed"], duration)
        if change is not None:
            if state == "frozen" or change.version != fingerprint([state, name, duration, saved]):
                raise Conflict("Coverage changed or was frozen. Reload before editing.")
            saved = ranges(change.reviewed, duration)
            reviewed_labels(session.strokes.labelled({name})[0]["labels"], saved)
            rows[name] = {**row, "reviewed": saved}
            DataDir.write_atomic(path, json.dumps(rows, indent=2, sort_keys=True))
        return {"state": state, "reviewed": saved, "version": fingerprint([state, name, duration, saved])}
