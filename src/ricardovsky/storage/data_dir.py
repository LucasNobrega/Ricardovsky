"""The data/ directory and the videos folder: their layout, which the app and the worker must agree on (stdlib only)."""
import os
import secrets
from pathlib import Path


class DataDir:
    """data/: the DB, the pose and objects files, the models, the worker's heartbeat; and the videos folder (data/
    itself unless RICARDOVSKY_VIDEOS names another, e.g. a big disk), where uploads land too."""

    def __init__(self, root, videos=None):
        self.root = Path(root)  # /srv/data in the container
        self.videos = Path(videos) if videos else self.root  # /srv/videos in the container
        self.db = self.root / "ricardovsky.db"
        self.poses = self.root / "poses"
        self.objects = self.root / "objects"  # ball and racket per video (TLD-0011)
        self.models = self.root / "models"
        self.heartbeat = self.root / ".worker"  # touched by the worker every 2 s; the API reads its age (TLD-0007)

    def video_path(self, filename):
        return self.videos / filename

    def pose_path(self, filename):
        """The pose file (contract v1) of a video in data/."""
        return self.poses / f"{filename}.json"

    def objects_path(self, filename):
        """The objects file (ball and racket, TLD-0011) of a video in data/."""
        return self.objects / f"{filename}.json"

    def inside(self, path, folder):
        """path, resolved, if it stays inside folder (a name from the DB must never leave it), else None."""
        path = path.resolve()
        return path if path.is_relative_to(folder.resolve()) else None

    def new_upload(self):
        """A hidden upload file without a video suffix, so the library scan skips it; in the videos folder, so it can
        be linked into place (same file system)."""
        return self.videos / f".upload-{secrets.token_hex(8)}.part"

    def remove_uploads(self):
        """The .upload-*.part a restart mid-upload left behind: up to 1 GB each, hidden."""
        for p in self.videos.glob(".upload-*.part"):
            p.unlink(missing_ok=True)

    def remove_parts(self):
        """The half-written pose and objects files of a killed worker."""
        for p in [*self.poses.glob("*.json.part"), *self.objects.glob("*.json.part")]:
            p.unlink(missing_ok=True)

    @staticmethod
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
