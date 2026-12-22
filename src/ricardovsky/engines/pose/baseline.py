"""Frame-local pose strategies. Manual selections still need identities across frames."""
from collections import Counter
from itertools import combinations

import numpy as np

from ricardovsky.engines.between import between, same_person
from ricardovsky.engines.pose.base import PlayerStitcher, Smoother
from ricardovsky.engines.pose.pipeline import PosePipeline
from ricardovsky.engines.pose.stitch import HeightStitcher
from ricardovsky.engines.pose.yolo import YoloPoseEstimator
from ricardovsky.registry import register


@register("pose.estimator", "yolo_frame")
class FrameEstimator(YoloPoseEstimator):
    """YOLO predictions indexed within each frame. Indices are not persistent IDs."""

    def track(self, video, progress=None, stride=1):
        from ultralytics import YOLO

        boxes, kp, count = {}, {}, 0
        results = YOLO(self.params.model).predict(video, stream=True, verbose=False, vid_stride=stride,
                                                  batch=4)  # the same output as one at a time, faster; 8 gains no more
        for count, r in enumerate(results, 1):
            if progress:
                progress(count * stride)
            if not len(r.boxes):
                continue
            for i, (box, points) in enumerate(zip(r.boxes.xywh.tolist(), r.keypoints.data.cpu().numpy())):
                boxes.setdefault(i, {})[count - 1] = box
                kp[i, count - 1] = points
        return boxes, kp, count


@register("pose.stitcher", "frame")
class FrameSelection(PlayerStitcher):
    """Largest box in the current frame on the requested half."""

    def stitch(self, boxes, fps, ground=None, half="near", picks=()):
        rows = [(f, i, box) for i, track in boxes.items() for f, box in track.items()]
        far = np.zeros(len(rows), dtype=bool)
        if ground and rows:
            far = ground([f for f, _, _ in rows], [(x, y + h/2) for _, _, (x, y, _, h) in rows])[:, 1] > 0
        chosen, areas = {}, {}
        for (f, i, (_, _, w, h)), other in zip(rows, far):
            if other == (half == "far") and w*h > areas.get(f, 0):
                chosen[f], areas[f] = i, w*h
        return chosen, []


def link(boxes, wait, overlap=.3):
    """{person: {frame: box}} and {(person, frame): index} from boxes indexed within each frame: a box continues the
    person whose last box, at most wait frames ago, it overlaps most (intersection over union)."""
    frames, people, index, live = {}, {}, {}, {}
    for i, track in boxes.items():
        for f, box in track.items():
            frames.setdefault(f, []).append((i, box))
    for f, seen in sorted(frames.items()):
        live = {p: last for p, last in live.items() if f - last <= wait}
        a, b = np.array([people[p][g] for p, g in live.items()]).reshape(-1, 1, 4), np.array([box for _, box in seen])
        sides = np.minimum(a[..., :2] + a[..., 2:]/2, b[:, :2] + b[:, 2:]/2) - np.maximum(
            a[..., :2] - a[..., 2:]/2, b[:, :2] - b[:, 2:]/2)
        both = sides.clip(0).prod(-1)
        iou = both / (a[..., 2:].prod(-1) + b[:, 2:].prod(-1) - both)
        ids, who = list(live), {}
        for p, j in sorted(np.argwhere(iou >= overlap).tolist(), key=lambda pj: -iou[tuple(pj)]):
            if ids[p] not in who.values():
                who.setdefault(j, ids[p])
        for j, (i, box) in enumerate(seen):
            p = who.get(j, len(people))
            people.setdefault(p, {})[f], index[p, f], live[p] = box, i, f
    return people, index


@register("pose.stitcher", "follow")
class FollowPlayer(HeightStitcher):
    """One near player per shot, over boxes indexed within each frame (TLD-0042). Whoever shares the picture with the player
    for longer than a cross-fade is somebody else, and is never taken for them, however large or near the camera: with
    the player hidden or gone there is nobody. First choice: the largest who moves, as a coach stands still.
    ponytail: a coach who walks in as the player leaves counts as a new shot; telling them apart needs their looks."""

    def stitch(self, boxes, fps, ground=None, half="near", picks=()):
        if half == "far":  # the opponent is small and often not seen: following finds them less often (TLD-0042)
            return FrameSelection(self.params).stitch(boxes, fps, ground, half)
        people, index = link(boxes, self.params.max_gap_s * fps)
        self.shots(people, 2 * int(self.params.max_overlap_s * fps))
        chosen, switches = super().stitch(people, fps, ground, half, picks)
        return {f: index[p, f] for f, p in chosen.items()}, switches

    def shots(self, people, fade):
        """Everyone linked by being in the picture together for more than fade frames is in the same shot."""
        frames, self.shot, self.first = {}, {p: p for p in people}, {}
        for p, track in people.items():
            for f in track:
                frames.setdefault(f, []).append(p)
        for (p, q), n in Counter(pair for here in frames.values() for pair in combinations(here, 2)).items():
            if n > fade and self.shot[p] != self.shot[q]:
                old = self.shot[q]
                self.shot.update({r: self.shot[p] for r, s in self.shot.items() if s == old})

    def weight(self, t):
        """Size x movement: the mean change of the box's width in half a second, in body heights. Players measured 0.08 to
        0.13, a standing coach 0.03, whatever the camera does. Below 0.05 (slow motion too) all count as still."""
        n, w = max(1, round(self.fps / 2)), np.array([box[2] for box in self.boxes[t].values()])
        moved = np.abs(w[n:] - w[:-n]).mean() / self.heights[t] if len(w) > n else 0
        return super().weight(t) * max(moved, .05)

    def can_seed(self, t, height, first_height):
        """The height gate holds within a shot: a ball kid is no player, a shot from farther away is."""
        return super().can_seed(t, height, self.first.get(self.shot[t], height))

    def free(self, t):
        """Not somebody seen beside the player. Seen elsewhere most of the time is no such person: a box that a hard cut
        happened to continue."""
        shared = len(self.chosen.keys() & self.boxes[t].keys())
        return t not in self.used | self.out and (shared <= 2 * self.overlap or shared < len(self.boxes[t]) / 2)

    def crossfade(self, a, b):
        """Whoever fades in is a new shot's: chosen by weight, not as the continuation of who fades out."""
        return False

    def take(self, t):
        self.first.setdefault(self.shot[t], self.heights[t])  # the height the gate compares with
        super().take(t)


@register("pose.smoother", "measured")
class MeasuredJoints(Smoother):
    def smooth(self, kps, fps, cuts=()):
        return np.where(kps[..., 2:] >= self.params.conf, kps[..., :2], np.nan)


class MeasuredPosePipeline(PosePipeline):
    """Preserve all detector candidates alongside the selected players. A fast video is measured on one frame in k and
    the frames between are joined by straight lines (TLD-0040): raw holds the measurements only."""

    def __init__(self, estimator, stitcher, smoother, picked=None):
        super().__init__(estimator, stitcher, smoother)
        self.picked = picked

    def smooth(self, raw, fps, cuts):
        return between(super().smooth(raw, fps, cuts), self.k, cuts, same_person)

    def player(self, boxes, kp, frames, fps, ground=None, half="near", picks=()):
        if half == "near":
            self.detections = [[] for _ in range(frames)]
            for (tid, f), joints in kp.items():
                pts = [[round(float(v), 2) for v in p] if np.isfinite(p).all() else None for p in joints]
                self.detections[f].append({"box": boxes[tid][f], "kp": pts})
        return super().player(boxes, kp, frames, fps, ground, half, picks)

    def run(self, video, progress=None, ground=None, picks=None):
        if self.picked and any((picks or {}).values()):
            return self.picked.run(video, progress, ground, picks)
        doc, raw, sm, count = super().run(video, progress, ground, picks)
        doc["detections"] = [[] for _ in range(doc["frames"])]
        doc["detections"][::self.k] = self.detections[:len(doc["detections"][::self.k])]
        for side, points in (doc.get("hands") or {}).items():
            xy = between([p or (np.nan, np.nan) for p in points], self.k)
            doc["hands"][side] = [None if np.isnan(p).any() else p.round(2).tolist() for p in xy]
        del self.detections
        doc["params"].update(pipeline="baseline", estimator=self.estimator.name)
        if isinstance(self.estimator, FrameEstimator):
            doc["params"]["tracker"] = None
        return doc, raw, sm, count
