"""The API's rules, one service per resource, without HTTP: the routers parse the request, call one method and send
its result back; a broken rule raises a domain error (domain/errors.py) that the app maps to its status code."""
import errno
import json
import logging
import math
import os
import random
import time
from pathlib import Path

import anyio
import cv2

from ricardovsky.domain import court as model
from ricardovsky.domain.errors import Conflict, Invalid, NoSpace, NotFound, TooLarge
from ricardovsky.domain.geometry import Court, CourtCameras, Net, framing, glides
from ricardovsky.domain.labelling import (
    TASKS,
    candidates,
    check,
    guess,
    priority,
    task,
    windows,
)
from ricardovsky.domain.motion import stroke_motion
from ricardovsky.domain.movement import ankles, stroke_stats, track_of, video_stats
from ricardovsky.domain.splits import racket_split
from ricardovsky.storage import splits

log = logging.getLogger("uvicorn.error")
WORKER_TIMEOUT_S = 10  # the worker touches its heartbeat file every 2 s


class Service:
    def __init__(self, app):
        self.app = app  # the composition root: its db, data dir and settings

    def session(self):
        return self.app.db.session()


class VideoService(Service):
    """The library (TLD-0002): the videos in data/, their metadata and their files."""

    def view(self, video):
        """A video as the pages get it. has_pose: a pose file exists, from a pipeline run or from make pose; has_objects:
        a ball and racket file does."""
        data = self.app.data
        return {**video, "exists": data.video_path(video["filename"]).is_file(),
                "has_pose": data.pose_path(video["filename"]).is_file(),
                "has_objects": data.objects_path(video["filename"]).is_file()}

    def suffixes(self):
        return {e.lower() for e in self.app.settings.upload.extensions}  # [upload] extensions (TLD-0008)

    @staticmethod
    def probe(path):
        """(fps, duration_s, width, height), or None if OpenCV can't read the file."""
        cap = cv2.VideoCapture(str(path))
        try:
            fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
        return (fps, frames / fps, w, h) if fps > 0 and frames > 0 and w > 0 and h > 0 else None

    def library(self):
        """Every video, the ones dropped into the videos folder since the last call added first. A missing folder (a
        disk not mounted) adds none, and every video shows as missing."""
        with self.session() as s:
            known, exts = s.videos.filenames(), self.suffixes()
            folder = self.app.data.videos
            if not folder.is_dir():
                log.warning("the videos folder %s is missing: is its disk mounted?", folder)
            for f in sorted(folder.iterdir()) if folder.is_dir() else []:
                if f.suffix.lower() in exts and f.name not in known and f.is_file():
                    self.add_new(s, f)
            return [self.view(v) for v in s.videos.all()]

    def add_new(self, s, f):
        meta = self.probe(f)
        if meta is None:  # ponytail: re-probed on every list call; store a status if files pile up
            log.warning("skipping %s: OpenCV can't read fps/duration/size", f.name)
        else:
            s.videos.add(f.name, meta)

    def update(self, vid, f):
        """Metadata: the player by name (created if new), the hand on the player, the date and tournament."""
        with self.session() as s:
            pid = s.videos.player_id(vid)
            if "player" in f:
                pid = f["player"] and s.videos.player(f["player"])
            if f.get("hand") and pid is None:
                raise Invalid("hand belongs to the player: set a player first")
            if "hand" in f and pid is not None:
                s.videos.set_hand(pid, f["hand"])
            s.videos.update(vid, {k: f[k] for k in ("played_on", "tournament", "camera", "player_person", "viewpoint", "recording", "slowdown") if k in f} | {"player_id": pid})
            return self.view(s.videos.get(vid))

    def set_picks(self, vid, picks):
        """The picked players (#49), each click inside the video's frames and picture; the pose step reads them."""
        with self.session() as s:
            v = s.videos.get(vid)
            frames = round(v["duration_s"] * v["fps"])
            for half, clicks in picks.items():
                for f, x, y in clicks:
                    if not (0 <= f < frames and 0 <= x < v["width"] and 0 <= y < v["height"]):
                        raise Invalid(f"{half} pick ({f}, {x}, {y}) is outside the video's {frames} frames or "
                                      f"{v['width']} x {v['height']} picture")
            s.videos.set_picks(vid, {half: [list(c) for c in clicks] for half, clicks in picks.items()})
            return self.view(s.videos.get(vid))

    def filename(self, vid):
        with self.session() as s:
            return s.videos.get(vid)["filename"]

    def refresh(self, vid):
        """The video's fps, duration and size read again from its file. The row keeps the values of the file first seen
        under that name, so a file replaced since (a shorter cut) is believed longer than it is; called when a frame
        fails to decode. True when they changed."""
        meta = self.probe(self.file(vid))
        with self.session() as s:
            v = s.videos.get(vid)
            if meta is None or (v["fps"], v["duration_s"], v["width"], v["height"]) == meta:
                return False
            s.videos.set_meta(vid, meta)
        log.warning("%s changed since it was added: now %.3f fps, %.2f s, %dx%d", v["filename"], *meta)
        return True

    def file(self, vid):
        path = self.app.data.video_path(self.filename(vid))
        if not path.is_file():
            raise NotFound(f"{path.name} is no longer in data/")
        return path

    def pose_file(self, vid):
        """The pose file the pose engine wrote (TLD-0006, contract v1); its presence is the state."""
        name, data = self.filename(vid), self.app.data
        path = data.inside(data.pose_path(name), data.poses)  # the filename comes from the DB: never leave poses/
        if path is None or not path.is_file():
            raise NotFound(f"no pose yet: make pose VIDEO=data/{name}")
        return path

    def objects_file(self, vid):
        """The ball and racket file the objects step wrote (TLD-0011)."""
        name, data = self.filename(vid), self.app.data
        path = data.inside(data.objects_path(name), data.objects)  # never leave objects/
        if path is None or not path.is_file():
            raise NotFound("no ball track yet: run Ball and racket in the Pipeline panel")
        return path


class UploadService(Service):
    """An upload (TLD-0005): streamed to a hidden .part file, then linked to data/<filename> and probed."""

    def destination(self, filename, length):
        """data/<filename>, once the name, the size announced and the library allow it."""
        upload, videos = self.app.settings.upload, self.app.api.videos
        if (os.path.basename(filename) != filename or filename.startswith(".") or "\x00" in filename
                or len(filename.encode()) > 255 or Path(filename).suffix.lower() not in videos.suffixes()):
            raise Invalid("the name must be a plain file name (at most 255 bytes) ending in " + ", ".join(upload.extensions))
        dest = self.app.data.video_path(filename)
        # a row whose file is gone ("Missing" on Home) may be uploaded again: that restores the file
        if dest.exists():
            raise Conflict(f"{filename} is already in data/")
        if length > self.max_bytes():
            raise self.too_big()
        return dest

    def max_bytes(self):
        return self.app.settings.upload.max_mb << 20  # [upload] max_mb

    def too_big(self):
        return TooLarge(f"the upload limit is {self.app.settings.upload.max_mb} MB")

    async def store(self, filename, length, chunks):
        """The new video, from the body's chunks (an async iterator of bytes)."""
        dest = self.destination(filename, length)
        await self.write(dest, chunks)
        meta = await anyio.to_thread.run_sync(self.app.api.videos.probe, dest)
        if meta is None:
            dest.unlink()
            raise Invalid(f"OpenCV can't read {filename}: not a video, or a codec it doesn't know")
        with self.session() as s:
            return self.app.api.videos.view(s.videos.get(s.videos.add(filename, meta)))

    async def write(self, dest, chunks):
        part = self.app.data.new_upload()
        try:
            await self.stream(part, chunks)
            os.link(part, dest)  # unlike os.replace, never overwrites a file that appeared meanwhile
        except FileExistsError:
            raise Conflict(f"{dest.name} is already in data/") from None
        except OSError as e:
            if e.errno == errno.ENOSPC:  # the disk is 90 % full and uploads go up to 1 GB
                raise NoSpace("the disk is full: free space in data/ and upload again") from None
            raise
        finally:
            part.unlink(missing_ok=True)  # also on 413 and on a dropped connection

    async def stream(self, part, chunks):
        size, limit = 0, self.max_bytes()
        async with await anyio.open_file(part, "wb") as f:  # writes in a thread: the event loop keeps serving
            async for chunk in chunks:
                size += len(chunk)
                if size > limit:  # a chunked body has no Content-Length: count while streaming
                    raise self.too_big()
                await f.write(chunk)


class StrokeService(Service):
    """A video's stroke sets, each a whole set of strokes by hand or from an automatic run (TLD-0002, 0004, 0012)."""

    def sets(self, vid):
        with self.session() as s:
            s.videos.get(vid)
            return s.strokes.sets(vid)

    def create_set(self, vid, name, copy_from=None):
        """A manual set (the video's best if it has none), with a copy of another set's strokes."""
        with self.session() as s:
            s.videos.get(vid)
            if copy_from is not None and s.strokes.get_set(copy_from)["video_id"] != vid:
                raise Invalid(f"stroke set {copy_from} belongs to another video")
            set_id = s.strokes.add_manual_set(vid, name.strip())
            if copy_from is not None:
                s.strokes.copy_strokes(set_id, copy_from)
            return s.strokes.get_set(set_id)

    def update_set(self, set_id, f):
        """Rename, or make it the best: one transaction clears the old best and sets the new one."""
        with self.session() as s:
            vid = s.strokes.get_set(set_id)["video_id"]
            if "name" in f:
                f["name"] = f["name"].strip()
            if f.get("is_best"):
                s.strokes.clear_best(vid)
            s.strokes.update_set(set_id, f)
            return s.strokes.get_set(set_id)

    def delete_set(self, set_id):
        with self.session() as s:
            s.strokes.get_set(set_id)
            s.strokes.delete_set(set_id)

    def strokes(self, set_id):
        with self.session() as s:
            s.strokes.get_set(set_id)
            return s.strokes.strokes(set_id)

    def add_stroke(self, set_id, f):
        with self.session() as s:
            s.strokes.get_set(set_id)
            return s.strokes.get(s.strokes.add(set_id, f))

    def update_stroke(self, sid, f):
        with self.session() as s:
            s.strokes.get(sid)
            s.strokes.update(sid, f)
            return s.strokes.get(sid)

    def delete_stroke(self, sid):
        with self.session() as s:
            s.strokes.get(sid)
            s.strokes.delete(sid)

    def motion(self, set_id):
        """Each stroke of the set as movement of the body chain (TLD-0029), computed on request from the pose and
        objects files, so a corrected stroke shows at once. 404 without a pose; without the objects file, no racket."""
        with self.session() as s:
            vid = s.strokes.get_set(set_id)["video_id"]
            strokes, hand = s.strokes.strokes(set_id), s.videos.get(vid)["hand"]
        videos = self.app.api.videos
        pose = json.loads(videos.pose_file(vid).read_text())
        try:
            objects = json.loads(videos.objects_file(vid).read_text())
        except NotFound:
            objects = None
        return stroke_motion(pose, objects, hand, strokes)


class CourtService(Service):
    """The court found in each camera shot, and the owner's corrections (TLD-0014). Every edit re-fits a homography
    from the court model, so what is stored is always a whole court."""

    N = len(model.POINTS)

    @staticmethod
    def view(shot):
        """A stored shot as the page gets it: with the net drawn through its court, without the video's size."""
        width, height = shot.pop("width"), shot.pop("height")
        return {**shot, "net": Net.drawing(shot["keypoints"] and Court(shot["keypoints"]), width, height)}

    def court(self, vid):
        """The court model (point names, lines) and the video's shots in frame order, each with `glide`: its court
        glides into the next shot's (a camera move, #23); none until the court step ran."""
        with self.session() as s:
            s.videos.get(vid)
            stored = s.court.shots(vid)
        link = glides([(x["start_frame"], x["end_frame"], x["keypoints"]) for x in stored])
        shots = [{**self.view(shot), "glide": g} for shot, g in zip(stored, link)]
        return {"points": [name for name, _, _ in model.POINTS], "lines": model.LINES, "shots": shots}

    def track(self, vid):
        """The near player's feet in court metres per pose frame (TLD-0017), the court model in metres to draw them on,
        and the video's movement stats (TLD-0018); computed on request, so a court correction shows at once."""
        pose, a, shot, _ = self.ankles(vid)
        return {"fps": pose["fps"], "track": track_of(a),
                "points": model.METRES, "lines": model.LINES, "stats": video_stats(a, shot, pose["fps"])}

    def movement(self, set_id):
        """Each stroke of the set: where the player hit from, their stance, how they got there (TLD-0018)."""
        with self.session() as s:
            vid = s.strokes.get_set(set_id)["video_id"]
            strokes = s.strokes.strokes(set_id)
        pose, a, shot, hand = self.ankles(vid)
        return stroke_stats(a, shot, pose["smooth"], pose["fps"], strokes, hand or "right")

    def framing(self, vid, n=5):
        """The camera check (#50): the court fitted on n frames, and what to change; a few seconds, as it decodes."""
        path = self.app.api.videos.file(vid)
        fits, (_, height) = self.app.engines("court")["detector"].sample(path, model.METRES, model.LINES, n)
        verdict, message = framing(fits, height or 1)
        return {"verdict": verdict, "message": message, "found": sum(k is not None for k in fits), "frames": len(fits)}

    def ankles(self, vid):
        """(the pose file, its ankles in court metres, each frame's shot, the player's hand); 404 without a pose."""
        pose = json.loads(self.app.api.videos.pose_file(vid).read_text())
        with self.session() as s:
            video = s.videos.get(vid)
            shots = s.court.shots_of(video["filename"])
        return pose, *ankles(pose, shots), video["hand"]

    def edit(self, sid, keypoints, pinned):
        """The court through the points the owner placed (pinned), or no court (keypoints None)."""
        if any(not 0 <= i < self.N for i in pinned):
            raise Invalid(f"pinned: keypoint indices are 0 to {self.N - 1}")
        pinned = sorted(set(pinned))
        keypoints = None if keypoints is None else Court.through(keypoints, pinned).keypoints
        with self.session() as s:
            s.court.get(sid)
            s.court.edit(sid, keypoints, pinned if keypoints else [])
            return self.view(s.court.get(sid))

    def reset(self, sid):
        """Back to the court step's fit; where it found none, a default court to drag into place (an edit, then)."""
        with self.session() as s:
            shot = s.court.get(sid)
            if shot["auto"] is None:
                s.court.edit(sid, Court.default(shot["width"], shot["height"]).keypoints, [])
            else:
                s.court.reset(sid)
            return self.view(s.court.get(sid))


class JobService(Service):
    """Pipeline runs (TLD-0007): the API queues and cancels, the worker claims, runs and finishes."""

    NEEDS_POSE = frozenset({"objects"})  # steps that read the pose file (the strokes step fails in the worker instead, TLD-0012)

    ALL = ("court", "pose", "objects", "strokes")  # Run all (TLD-0043): each step after the ones whose result it reads

    def add(self, s, vid, step):
        """The new job's id. A pose job still to finish is as good as its file: if it fails, the DB cancels this one too."""
        video = s.videos.get(vid)
        if (step in self.NEEDS_POSE and not self.app.data.pose_path(video["filename"]).is_file()
                and s.jobs.latest(vid).get("pose", {}).get("status") not in ("queued", "running")):
            raise Conflict(f"{step} needs the body pose: run Body pose first")
        return s.jobs.add(vid, step)

    def queue(self, vid, step):
        with self.session() as s:
            return s.jobs.get(self.add(s, vid, step))

    def queue_all(self, vids, court):
        """Every step of each video, one video after the other. A video with a job still active is skipped: its new
        steps would run after the old ones, in the wrong order."""
        queued, skipped = 0, []
        with self.session() as s:
            busy = {j["video_id"] for j in s.jobs.active()}
            for vid in dict.fromkeys(vids):
                if vid in busy:
                    skipped.append(vid)
                    continue
                for step in self.ALL if court else self.ALL[1:]:
                    self.add(s, vid, step)
                    queued += 1
        return {"queued": queued, "skipped": skipped}

    def active(self):
        with self.session() as s:
            return {"worker_online": self.online(), "jobs": s.jobs.active(), "pace": s.jobs.pace()}

    def cancel_queued(self):
        with self.session() as s:
            return {"cancelled": s.jobs.cancel_queued()}

    def online(self):
        """Whether the worker's heartbeat is fresh."""
        try:
            return time.time() - self.app.data.heartbeat.stat().st_mtime < WORKER_TIMEOUT_S
        except FileNotFoundError:
            return False

    def status(self, vid):
        """The latest job of each step ({step: job}), and whether the worker is online."""
        with self.session() as s:
            s.videos.get(vid)
            return {"worker_online": self.online(), "jobs": s.jobs.latest(vid)}

    def cancel(self, jid):
        """queued -> cancelled at once; running -> cancelling, and the worker stops it at its next progress write."""
        with self.session() as s:
            s.jobs.get(jid)
            done = s.jobs.cancel(jid)
            job = s.jobs.get(jid)
        if not done:
            raise Conflict(f"job {jid} is already {job['status']}")
        return job


class LabelService(Service):
    """Training data (TLD-0026): frames of the videos labelled per task, the frame images, and which frame next."""

    @staticmethod
    def tasks():
        return {k: {"label": t.label, "points": t.points, "point_labels": t.point_labels} for k, t in TASKS.items()}

    @staticmethod
    def inside(video, n):
        frames = round(video["fps"] * video["duration_s"])
        if not 0 <= n < frames:
            raise Invalid(f"frame {n}: the video has frames 0 to {frames - 1}")

    def image(self, vid, n):
        """Frame n as a JPEG (quality 90, source pixels), decoded with OpenCV: the decode the export uses, so the label
        describes the picture the model is trained on. A <video> seek can land a frame off."""
        with self.session() as s:
            self.inside(s.videos.get(vid), n)
        cap = cv2.VideoCapture(str(self.app.api.videos.file(vid)))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, img = cap.read()
        finally:
            cap.release()
        if not ok:
            self.app.api.videos.refresh(vid)  # a file replaced by a shorter one: frames past its end were offered
            raise NotFound(f"frame {n} could not be decoded")
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    def timeline(self, name, vid):
        task(name)
        with self.session() as s:
            s.videos.get(vid)
            return s.labels.timeline(name, vid)

    def frame(self, name, vid, n, suggestion=None):
        """The frame to label: the video's size and fps, the frame's label if any, and the model's guess."""
        task(name)
        with self.session() as s:
            video = s.videos.get(vid)
            self.inside(video, n)
            label = s.labels.get(name, vid, n)
            shots = s.court.shots_of(video["filename"])
        court = next((kp for start, end, kp in shots if start <= n < end), None)
        camera = CourtCameras([], video["width"], video["height"]).fit(court) if court else None
        focal = None
        if camera:
            # First row of K R after subtracting the principal point term.
            focal = round(math.hypot(*(camera.p[0, :3] - video["width"]/2 * camera.p[2, :3])), 1)
        return {"court_focal_px": focal, "video_id": vid, "filename": video["filename"], "frame": n, "fps": video["fps"],
                "width": video["width"], "height": video["height"], "label": label,
                "guess": self.guess(name, video, n) if suggestion is None else suggestion}

    def guess(self, name, video, n):
        """The near racket the objects step found at that frame; [] for another task or without an objects file.
        ponytail: the objects file is read for every frame; keep it by mtime if that shows."""
        if name != "racket":
            return []
        try:
            racket = json.loads(self.app.api.videos.objects_file(video["id"]).read_text()).get("racket") or []
        except NotFound:
            return []
        return guess(racket[n] if n < len(racket) else None, video["width"], video["height"])

    def training_pool(self, session):
        try:
            plan = splits.load(self.app.data)
            library = session.videos.recordings()
            if plan:
                splits.check_library(plan["recordings"], library)
                return {n for n, row in plan["recordings"].items() if row["split"] == "train"}
            reserved = self.app.settings.labelling.racket_test
            return {n for n in library if racket_split(n, reserved) == "train"}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise Conflict("Check the dataset split before using active sampling.") from exc

    def pool(self, session, vid, mode):
        videos = [session.videos.get(vid)] if vid is not None else session.videos.all()
        if mode != "active":
            return videos
        pool = self.training_pool(session)
        return [v for v in videos if v["filename"] in pool and self.app.data.objects_path(v["filename"]).is_file()]

    def active(self, name, choices, rng):
        """Sample a lightly labelled training video first. Inspect only its existing track."""
        while choices:
            i = rng.choices(range(len(choices)), [w for *_, w in choices])[0]
            video, eligible, _ = choices.pop(i)
            try:
                path = self.app.api.videos.objects_file(video["id"])
                track = json.loads(path.read_text()).get("racket") or []
                pick = priority(track, eligible)
                if pick:
                    n, reason = pick
                    suggestion = guess(track[n], video["width"], video["height"])
            except (NotFound, OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
                continue
            if pick:
                return {**self.frame(name, video["id"], n, suggestion), "reason": reason}
        raise NotFound("No eligible training frames with saved racket tracks. Try Anywhere or another training video.")

    def next(self, name, vid=None, mode="random", pending=None):
        """A random frame still to label (domain/labelling.candidates); mode "strokes": near a stroke. Without a video,
        the video is drawn first, weighted towards the least labelled. pending: (video, frame) shown but not saved
        yet, counted as labelled (the page fetches the next frame while you label). 404 when none is left."""
        task(name)
        if mode == "sequential" and vid is None:
            raise Invalid("Choose a video to label frame by frame.")
        choices = []
        with self.session() as s:
            for v in self.pool(s, vid, mode):
                if not self.app.data.video_path(v["filename"]).is_file():
                    continue
                taken = s.labels.frames(name, v["id"])
                if pending and pending[0] == v["id"]:
                    taken[pending[1]] = "done"
                if mode == "sequential":
                    total = round(v["fps"] * v["duration_s"])
                    start = pending[1] + 1 if pending and pending[0] == vid else 0
                    order = ((start + offset) % total for offset in range(total))
                    first = next((n for n in order if n not in taken), None)
                    if first is None:
                        raise NotFound("All frames reviewed.")
                    # During prefetch the preceding frame may still be open in the editor.
                    prev = s.labels.get(name, vid, first - 1) if first else None
                    previous = prev["objects"] if prev and prev["status"] == "done" else []
                    return {**self.frame(name, vid, first), "total_frames": total, "previous": previous}
                wins = windows(s.strokes.of_video(v["id"]), v["fps"]) if mode == "strokes" else None
                c = candidates(round(v["fps"] * v["duration_s"]), v["fps"], taken, wins)
                if len(c):
                    choices.append((v, c, 1 / (1 + sum(x == "done" for x in taken.values()))))
        if mode == "active":
            return self.active(name, choices, random.SystemRandom())
        if not choices:
            raise NotFound("no frame left to label" + (" near a stroke" if mode == "strokes" else ""))
        rng = random.SystemRandom()
        v, c, _ = rng.choices(choices, [w for *_, w in choices])[0]
        return self.frame(name, v["id"], int(rng.choice(c)))

    def put(self, name, vid, n, status, objects, source):
        """The frame's label, replacing any: done with its objects (none: nothing to label), or skipped (unsure)."""
        task(name)
        objects = objects if status == "done" else []
        with self.session() as s:
            video = s.videos.get(vid)
            self.inside(video, n)
            check(name, objects, video["width"], video["height"])
            s.labels.put(name, vid, n, status, objects, source)
            return s.labels.get(name, vid, n)

    def stats(self, name):
        """Per video with labels: {video_id, filename, done, empty, skipped, objects}."""
        task(name)
        with self.session() as s:
            names = {v["id"]: v["filename"] for v in s.videos.all()}
            return [{**r, "filename": names[r["video_id"]]} for r in s.labels.stats(name)]


class Services:
    """The API's services over one App."""

    def __init__(self, app):
        self.videos, self.uploads, self.strokes = VideoService(app), UploadService(app), StrokeService(app)
        self.court, self.jobs, self.labels = CourtService(app), JobService(app), LabelService(app)
