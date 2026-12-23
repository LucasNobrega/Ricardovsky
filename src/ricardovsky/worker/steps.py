"""The pipeline's steps (TLD-0007, 0010, 0011, 0014, 0017, 0019): each reads a video in data/ and writes its result (a file or DB
rows), reporting progress; progress() raises Cancelled once the job is cancelled. Each gets its algorithms from the
composition root (App.steps)."""
import json
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ricardovsky.domain import court as model
from ricardovsky.domain.geometry import Court, CourtCameras, courts, follow
from ricardovsky.domain.movement import court_track, near_only, on_court, the_players
from ricardovsky.engines.pose.contract import gaps, has_player, unfollowed


class Cancelled(Exception):
    pass


class Step(ABC):
    name = None  # jobs.step (its CHECK constraint lists them)
    needs = frozenset()  # the files it reads besides the video (the API refuses to queue it without them)

    def __init__(self, app):
        self.app, self.data = app, app.data

    def session(self):
        return self.app.db.session()

    def video(self, filename):
        path = self.data.video_path(filename)
        if not path.is_file():
            raise FileNotFoundError(f"{filename} is no longer in data/")
        return path

    def pose(self, filename):
        path = self.data.pose_path(filename)
        if not path.is_file():
            raise FileNotFoundError("no pose file yet: run Body pose first")
        doc = json.loads(path.read_text())
        if not has_player(doc):  # a file from before the pose run refused to write one
            raise ValueError("the pose file has no player in any frame: select the player, then run Body pose again")
        return doc

    def objects(self, filename):
        """The objects file (the ball and the near racket), or None before the Ball step ran."""
        path = self.data.objects_path(filename)
        return json.loads(path.read_text()) if path.is_file() else None

    def write(self, path, doc, progress):
        path.parent.mkdir(exist_ok=True)
        self.data.write_atomic(path, json.dumps(doc), lambda: progress(1.0))  # last chance to cancel: the previous file stays

    @abstractmethod
    def run(self, filename, progress):
        """The step on data/<filename>; returns the job's summary message."""


class PoseStep(Step):
    """The players' bodies (TLD-0006): the pose file, contract v1. With the video's court (TLD-0019, #18), nobody
    standing on the far half is the near player, and the far player is a second track (TLD-0022, [pose] players). The
    owner's picks (TLD-0023, #49) seed each player instead of the stitcher's own choice."""

    name = "pose"

    def __init__(self, app, pipeline):
        super().__init__(app)
        self.pipeline = pipeline

    def run(self, filename, progress):
        video = self.video(filename)
        with self.session() as s:
            shots, picks = s.court.shots_of(filename), s.videos.picks_of(filename)
        court = any(kp for _, _, kp in shots)
        doc, raw, _, _ = self.pipeline.run(str(video), progress=progress, ground=on_court(shots) if court else None,
                                           picks=picks)
        doc["params"]["court"], doc["params"]["picks"] = court, picks
        self.write(self.data.pose_path(filename), doc, progress)
        k = doc["params"]["stride"]
        seen = int((~np.isnan(raw[::k, 0, 0])).sum())  # posed frames with the stitched player, as make pose prints
        far = doc["far"] and sum(any(p is not None for p in f) for f in doc["far"]["raw"][::k])
        n = len(picks["near"]) + len(picks["far"])
        missed = unfollowed(doc)
        return (f"{seen}/{len(raw[::k])} frames ({seen / len(raw[::k]):.0%}{f', posed 1 in {k}, the rest filled in' * (k > 1)}), "
                f"{len(doc['id_switches'])} id switches"
                + (f", from {n} pick{'s' * (n != 1)}" if n else "")
                + (f"; NOT followed: {missed}" if missed else "") + gap_note(doc, picks["near"])
                + (f"; far player in {far} frames" if doc["far"] else "")
                + (f"; near half: person 1 in {share(doc['people']):.0%} of frames (TLD-0035)" if doc.get("people") else "")
                + court_note(shots))


def gap_note(doc, picked):
    """Where the player is missing for a second or more. A selection is followed to the next camera cut and no further
    (TLD-0023), so there it says what to do. Without one it does not: selecting someone turns the automatic choice off."""
    lost, fps = gaps(doc, doc["fps"]), doc["fps"]
    if not lost:
        return ""
    first, _ = max(lost, key=lambda g: g[1] - g[0])
    return (f"; {'player lost' if picked else 'no player'} for {sum(b - a + 1 for a, b in lost) / fps:.0f} s in {len(lost)} "
            f"place{'s' * (len(lost) != 1)}, the longest from {first / fps:.2f} s"
            + (": if they are in the picture, select them again (Go to next gap) or use Back to automatic" if picked else ""))


def share(people):
    """The share of a track's frames that are person 1."""
    n = [b - a + 1 for a, b, _ in people]
    return sum(m for m, (*_, p) in zip(n, people) if p) / max(sum(n), 1)


def court_note(shots):
    """The pose step's word on the court, which is optional: a hint only when Court never ran on the video. Run and
    found nothing (a side view, a close-up) is said once, by the Court step."""
    return "" if shots else "; Court not run (optional: Court, then Body pose, tells the near player from the far one)"


class StrokesStep(Step):
    """Stroke spotting (TLD-0010) on the pose file, and the objects file when there is one (the fusion spotter reads it,
    TLD-0016), saved as a new auto stroke set (TLD-0012); none is overwritten. A stroke with its contact on the far half
    of the court is the far player's, and is dropped (TLD-0017); so is one made on the near half by the person Details says
is not the player, after a changeover (TLD-0035)."""

    name = "strokes"

    def __init__(self, app, spotter, pipeline):
        super().__init__(app)
        self.spotter, self.pipeline = spotter, pipeline

    def run(self, filename, progress):
        pose = self.pose(filename)
        pose["smooth"] = self.pipeline.coordinates(pose)
        with self.session() as s:
            vid, hand = s.videos.by_filename(filename)
            info = s.videos.get(vid)
            shots, person = s.court.shots_of(filename), info["player_person"]
            pose.update(camera=info.get("camera"), viewpoint=info.get("viewpoint"))
        from ricardovsky.engines.strokes.relative import dominant_hand

        objects = self.objects(filename)
        hand = dominant_hand(hand, objects)
        pred, far = near_only(self.spotter.detect(pose, hand, objects), court_track(pose, shots), pose["fps"])
        other = 0
        if person is not None and pose.get("people"):  # the opponent on the near half after a changeover (TLD-0035)
            pred, other = the_players(pred, pose["people"], person, pose["fps"])
        progress(1.0)  # last chance to cancel: nothing is written yet
        name = f"Auto {time.strftime('%Y-%m-%d %H:%M:%S')}"  # ponytail: two runs in one second clash (UNIQUE, the job fails)
        with self.session() as s:  # the set and its strokes land together
            s.strokes.add_auto_set(vid, name, {"spotter": self.spotter.name, **asdict(self.spotter.params)}, pred)
        return (f"{len(pred)} stroke{'s' * (len(pred) != 1)} in {name}" + (f", {far} on the far half dropped" if far else "")
                + (f", {other} by the opponent dropped" if other else ""))


class CourtStep(Step):
    """The court in each camera shot (TLD-0014). A re-run replaces the shots the owner never edited and keeps the rest."""

    name = "court"

    def __init__(self, app, detector):
        super().__init__(app)
        self.detector = detector

    def run(self, filename, progress):
        doc = self.detector.run(self.video(filename), model.METRES, model.LINES, progress=progress)
        progress(1.0)  # last chance to cancel: nothing is written yet
        with self.session() as s:  # the old shots go and the new ones land together
            kept = s.court.replace_auto(s.videos.by_filename(filename)[0], doc["shots"])
        found = sum(s["keypoints"] is not None for s in doc["shots"])
        return f"court in {found}/{len(doc['shots'])} shots" + (f", {kept} edited kept" if kept else "")


class ObjectsStep(Step):
    """The ball and the near racket (TLD-0011): the ball detected on every frame, cleaned into flights, bounces placed
    on the court; the racket nearest the racket hand, when make train-racket has made its weights."""

    name = "objects"
    needs = frozenset({"pose"})

    def __init__(self, app, ball, track, racket, pipeline):
        super().__init__(app)
        self.pipeline = pipeline
        self.ball, self.track, self.racket = ball, track, racket  # {detector, picker}, BallTrack, {detector, selector}

    def run(self, filename, progress):
        video = self.video(filename)
        doc = self.pose(filename)
        pose = self.pipeline.coordinates(doc)
        with self.session() as s:
            shots = s.court.shots_of(filename)
            _, hand = s.videos.by_filename(filename)
        racket_weights = self.racket["detector"].weights(self.data.models)
        share = 0.6 if racket_weights.is_file() else 1.0  # of the progress bar: the ball pass, then the racket pass
        k = self.pipeline.stride(doc["fps"])
        ball = self.ball_track(video, shots, pose, lambda x: progress(x * share), k)
        rackets = None  # no racket model yet: the page says so
        if racket_weights.is_file():
            rackets = self.rackets(video, racket_weights, pose, hand, ball, sorted({*ball["cuts"], *doc["id_switches"]}),
                                   lambda x: progress(share + x * (1 - share)))
            if doc.get("hands"):
                from ricardovsky.engines.pose.grip import grips

                for f, row in enumerate(rackets):
                    hands = {side: pts[f] for side, pts in doc["hands"].items() if f < len(pts)}
                    if contact := grips(row, hands):
                        row["grips"] = contact
        self.write(self.data.objects_path(filename), self.document(filename, ball, rackets, racket_weights), progress)
        return self.summary(ball, rackets)

    def ball_track(self, video, shots, pose, progress, stride=1):
        shots = [(s, e, k if k and Court(k).usable() else None) for s, e, k in shots]
        frame_courts = follow(shots)  # #23: the court gliding across camera moves; a cut is where a run starts
        cuts = [c[0] for c, prev in zip(frame_courts, [None, *frame_courts]) if prev is None or c[2] != prev[2]]
        detector = self.ball["detector"]
        dets, frames, fps, (width, height) = detector.detect(video, detector.weights(self.data.models), cuts=cuts,
                                                             progress=progress, stride=stride)
        raw = [dets.get(i, []) for i in range(frames)]
        cameras = CourtCameras(frame_courts, width, height)
        dets = self.ball["picker"].pick(dets, fps, width, on_court(shots), cuts=cuts, camera=cameras)
        court_of = courts(shots)
        track, filled, events, dropped = self.track.clean(
            {f: d[:2] for f, d in dets.items()}, frames, fps, width, cuts=cuts, pose=pose,
            ground=lambda f, xy: Court(court_of[f]).to_metres(xy) if f in court_of else None,
            court=(model.DOUBLES, model.HALF_LENGTH))
        if stride > 1:
            track, between = self.track.between(track, stride, fps, width, cuts)
            filled = sorted([*filled, *between])
        return {"stride": stride, "raw_ball": raw, "dets": dets, "frames": frames, "fps": fps, "width": width, "height": height, "track": track,
                "camera_frames": {"calibrated": cameras.available, "unavailable": cameras.missing},
                "filled": filled, "events": events, "dropped": dropped, "play": self.track.play(track, fps), "cuts": cuts}

    def rackets(self, video, weights, pose, hand, ball, cuts, progress):
        """The near racket per frame ({box, kp, tracked} or None), one entry per frame like the ball: the selector's
        choice in each frame, then the tracker (TLD-0028) fills the frames between and replaces the wrong ones."""
        frames = ball["frames"]
        every = self.racket["detector"].detect(video, weights, progress=progress, total=frames, pose=pose, hand=hand,
                                                selector=self.racket["selector"], stride=ball.get("stride", 1))
        near = self.racket["selector"].near
        tracker = self.racket["tracker"]
        candidates = every[:frames] + [[]] * (frames - len(every))

        def select(side):
            return [near(rs, pose[f] if f < len(pose) else None, side) for f, rs in enumerate(candidates)]

        ball["raw_racket"] = [[{"box": box, "kp": kp, "tracked": False} for box, kp in row] for row in candidates]
        hand = hand or tracker.hand_of(select(None), pose)
        chosen = select(hand)
        rows = tracker.track(chosen, pose, hand, ball["fps"], cuts)
        return tracker.between(rows, ball.get("stride", 1), cuts) if ball.get("stride", 1) > 1 else rows

    def document(self, filename, b, rackets, racket_weights):
        validator = self.racket["validator"]

        def checked(row):
            result = validator.check(row) if row else None
            return {**row, "geometry": result} if result is not None else row

        raw = b.get("raw_racket")
        if raw is not None:
            raw = [[checked(r) for r in frame] for frame in raw]
        if rackets is not None:
            rackets = [checked(r) for r in rackets]
        fill = set(b["filled"])  # a filled frame may hold a dropped detection: its conf is not the ball's
        commit = subprocess.run(["git", "describe", "--always", "--dirty"], check=False, capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip() or None
        return {"version": 1, "video": filename, "fps": b["fps"], "frames": b["frames"], "width": b["width"],
                "height": b["height"],
                "ball": [None if p is None else [round(p[0], 1), round(p[1], 1), None if f in fill else b["dets"][f][2]]
                         for f, p in enumerate(b["track"])],
                "cuts": b.get("cuts", []), "ball_fill": b["filled"], "events": [{"frame": f, "kind": k, "court": m} for f, k, m in b["events"]],
                "play": b["play"],
                "raw": {"ball": b["raw_ball"], "racket": raw},
                "racket": rackets,
                "params": {**self.ball["detector"].record(), **asdict(self.track.params),
                           "pipeline": self.pipeline.name, "stride": b.get("stride", 1),
                           "ball_detector": self.ball["detector"].name,
                           "racket_validator": {"name": validator.name, **asdict(validator.params)},
                           "ball_picker": {"name": self.ball["picker"].name, **asdict(self.ball["picker"].params)},
                           "ball_camera_frames": b.get("camera_frames"),
                           "ball_tracker": self.track.tracker.name,
                           "racket_detector": {"name": self.racket["detector"].name, **asdict(self.racket["detector"].params)},
                           "racket_model": racket_weights.name if rackets is not None else None,
                           "racket_tracker": {"name": self.racket["tracker"].name, **asdict(self.racket["tracker"].params)},
                           "commit": commit}}

    @staticmethod
    def summary(b, rackets):
        seen = sum(p is not None for p in b["track"]) - len(b["filled"])
        near = "no racket model: make train-racket"
        if rackets is not None:
            total = sum(r is not None for r in rackets)
            inferred = sum(bool(r and r.get("inferred")) for r in rackets)
            filled = sum(bool(r and r.get("tracked")) for r in rackets) - inferred
            near = f"racket in {total}/{b['frames']} ({filled} filled, {inferred} estimated from arm motion)"
        kept = sum(e - s for s, e in b["play"])
        return (f"ball in {seen + len(b['filled'])}/{b['frames']} frames ({len(b['filled'])} filled, {len(b['dropped'])} dropped), "
                f"{sum(k == 'bounce' for _, k, _ in b['events'])} bounces, {len(b['play'])} rallies in {kept:.0f} of "
                f"{b['frames'] / b['fps']:.0f} s; {near}")
