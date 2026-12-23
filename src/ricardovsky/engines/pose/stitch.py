"""Identity: follow the near player, or the far one (TLD-0022), across tracker id switches and camera cuts."""
import itertools
import math

import numpy as np

from ricardovsky.engines.pose.base import PlayerStitcher
from ricardovsky.registry import register


@register("pose.stitcher", "height")
class HeightStitcher(PlayerStitcher):
    """Seed = the id with the biggest summed box area (from behind the baseline, the near player).
    When the current id ends, continue with the first id that starts within max_wait_s and whose box centre is within
    one box-width of the last box; otherwise stop (a gap beats a jump to another person). The same rule runs
    backwards from the seed's first frame, for ids that ended before the seed began.
    Edited footage cuts between shots and the player reappears elsewhere, so when a chain stops, the biggest id left
    that overlaps the chosen frames by at most max_overlap_s seeds a new chain, if its mean box height is at least
    min_height of the first seed's (the far player and ball kids are much smaller) and it lasts min_seed_s or more
    (a 1-2 frame false positive in a hole of the player's own track is not a new shot).
    A cross-fade between shots shows the player twice, so the old and the new id overlap for a few frames: a track
    may overlap the chosen frames by up to max_overlap_s. A longer overlap is allowed at a transition between
    two sustained tracks of comparable size (see crossfade).
    With the court (#18, TLD-0019), an id whose feet stand on the far half is never the player: a close-up of the far
    player after a cut passes the height gate. The far player (TLD-0022) is stitched the same way among the ids whose
    feet stand on the far half, so it needs the court.
    ponytail: the far player is the biggest id on the far half; a line judge there the whole video can outweigh them.
    Picks (#49): where the owner clicked on the player. The id under each click seeds a chain instead, and nobody is
    seeded by size, so a coach or a line judge is never taken: where the chains stop, the player is a gap."""

    def stitch(self, boxes, fps, ground=None, half="near", picks=()):
        """boxes: {track id: {frame: (cx, cy, w, h)}} in source pixels. ground(frames, points): (n, 2) court metres of
        image points on the ground, NaN where the frame's shot has no court; None: no court, box size alone.
        half: "near", or "far" (only ids seen on the far half; none without ground). picks: [(frame, x, y)] in source
        pixels, the owner's clicks on this player."""
        self.boxes, self.fps = boxes, fps
        self.chosen, self.used = {}, set()
        self.overlap = int(self.params.max_overlap_s * fps)
        far = self.far_ids(boxes, ground) if ground else set()
        self.out = far if half == "near" else set(boxes) - far  # the ids that can't be this player
        self.heights = {t: sum(box[3] for box in b.values()) / len(b) for t, b in boxes.items()}
        self.bounds = {t: (min(b), max(b)) for t, b in boxes.items()}
        if picks:
            # Reserve all explicit tracks before a continuation can claim their frames.
            picked = {f: t for f, x, y in picks if (t := self.under(boxes, f, x, y)) is not None}
            self.chosen.update(picked)
            seeds = list(dict.fromkeys(picked.values()))
            for t in seeds:
                self.out.discard(t)
                self.take(t)
            for t in seeds:
                for d in (1, -1):
                    self.follow(t, d)
            return self.chosen, self.switches()
        area = {t: self.weight(t) for t in boxes if t not in self.out}
        if not area:
            return {}, []
        first = max(area, key=area.get)
        for seed in sorted(area, key=area.get, reverse=True):
            if self.can_seed(seed, self.heights[seed], self.heights[first]):
                self.take(seed)
                for d in (1, -1):  # d = direction of time
                    self.follow(seed, d)
        return self.chosen, self.switches()

    def weight(self, t):
        """What seeds are ranked by."""
        return sum(w * h for _, _, w, h in self.boxes[t].values())

    def can_seed(self, t, height, first_height):
        # ponytail: the height gate is relative to the first seed; a shot zoomed far out is skipped (-> gap)
        p = self.params
        return self.free(t) and height >= p.min_height * first_height and \
            not (self.chosen and len(self.boxes[t]) < p.min_seed_s * self.fps)

    @staticmethod
    def under(boxes, f, x, y):
        """The id whose box at frame f holds the point (the smallest, when boxes overlap), else the nearest box within
        half its width (a click on the racket or an outstretched arm), or None."""
        hits = []
        for t, b in boxes.items():
            if f in b:
                cx, cy, w, h = b[f]
                miss = math.hypot(max(abs(x - cx) - w / 2, 0), max(abs(y - cy) - h / 2, 0))
                if miss <= w / 2:
                    hits.append((miss, w * h, t))
        return min(hits)[2] if hits else None

    @staticmethod
    def far_ids(boxes, ground):
        """The ids whose feet (the box's bottom centre) stand on the far half (y > 0) in most of their frames with a
        court."""
        far = set()
        for t, b in boxes.items():
            y = ground(list(b), [(cx, cy + h / 2) for cx, cy, _, h in b.values()])[:, 1]
            if np.isfinite(y).any() and np.nanmedian(y) > 0:
                far.add(t)
        return far

    def similar_height(self, a, b):
        low, high = sorted((self.heights[a], self.heights[b]))
        return low >= self.params.min_height * high

    def crossfade(self, a, b):
        """A short overlap at opposite ends of two long tracks, even if the camera angle changes.
        Require a full second on each side so a brief appearance inside a shot cannot qualify."""
        start, end = self.bounds[a]
        start_b, end_b = self.bounds[b]
        overlap = end - start_b + 1
        return (self.overlap < overlap <= 2 * self.overlap and self.similar_height(a, b)
                and start_b - start >= self.fps and end_b - end >= self.fps)

    def free(self, t):
        if t in self.used or t in self.out:
            return False
        shared = self.chosen.keys() & self.boxes[t].keys()
        if len(shared) <= self.overlap:
            return True
        # A middle shot may overlap the end of one shot and the start of another.
        return all(self.crossfade(other, t) or self.crossfade(t, other)
                   for other in {self.chosen[f] for f in shared})

    def take(self, t):
        self.used.add(t)
        for f in self.boxes[t]:
            self.chosen.setdefault(f, t)  # overlapping frames keep the id chosen first

    def follow(self, cur, d):
        """Chain ids from cur in direction d until none continues it."""
        while (nxt := self.next_id(cur, d)) is not None:
            self.take(nxt)
            cur = nxt

    def next_id(self, cur, d):
        """Find a similarly sized continuation nearby or across a sustained crossfade."""
        end = self.bounds[cur][1 if d == 1 else 0]
        cx, cy, w, _ = self.boxes[cur][end]
        cands = []
        for t, b in self.boxes.items():
            start = self.bounds[t][0 if d == 1 else 1]
            gap = d * (start - end)
            if not -2 * self.overlap <= gap <= self.params.max_wait_s * self.fps:
                continue
            if not self.similar_height(cur, t) or not self.free(t):
                continue
            x, y = b[start][:2]
            fade = self.crossfade(cur, t) if d == 1 else self.crossfade(t, cur)
            if fade or (gap >= -self.overlap and math.hypot(x - cx, y - cy) <= w):
                cands.append((d * start, t))
        return min(cands)[1] if cands else None

    def switches(self):
        frames = sorted(self.chosen)
        return [f for p, f in itertools.pairwise(frames) if self.chosen[f] != self.chosen[p]]


@register("pose.stitcher", "largest")
class LargestStitcher(HeightStitcher):
    """Follow the largest visible person per sample on each court half. A pick overrides size."""

    def stitch(self, boxes, fps, ground=None, half="near", picks=()):
        if picks:
            return super().stitch(boxes, fps, ground, half, picks)
        far = self.far_ids(boxes, ground) if ground else set()
        candidates = {}
        for tid, track in boxes.items():
            if (tid in far) != (half == "far"):
                continue
            for f, (_, _, w, h) in track.items():
                if w > 0 and h > 0:
                    candidates.setdefault(f, {})[tid] = w * h

        self.chosen = {}
        previous = None
        for f, areas in sorted(candidates.items()):
            # Prefer the current track on ties, then the lowest id for reproducibility.
            previous = max(areas, key=lambda t: (areas[t], t == previous, -t))
            self.chosen[f] = previous
        return self.chosen, self.switches()
