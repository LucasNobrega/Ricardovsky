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
    may overlap the chosen frames by up to max_overlap_s, and those frames stay with the id already chosen.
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
        if picks:
            for t in filter(lambda t: t is not None and t not in self.used, (self.under(*p) for p in picks)):
                self.out.discard(t)  # the owner's word beats the court half
                self.take(t)
                for d in (1, -1):
                    self.follow(t, d)
            return self.chosen, self.switches()
        area = {t: sum(w * h for _, _, w, h in b.values()) for t, b in boxes.items() if t not in self.out}
        if not area:
            return {}, []
        height = {t: sum(b[3] for b in boxes[t].values()) / len(boxes[t]) for t in area}
        first = max(area, key=area.get)
        for seed in sorted(area, key=area.get, reverse=True):
            if self.can_seed(seed, height[seed], height[first]):
                self.take(seed)
                for d in (1, -1):  # d = direction of time
                    self.follow(seed, d)
        return self.chosen, self.switches()

    def can_seed(self, t, height, first_height):
        # ponytail: the height gate is relative to the first seed; a shot zoomed far out is skipped (-> gap)
        p = self.params
        return self.free(t) and height >= p.min_height * first_height and \
            not (self.chosen and len(self.boxes[t]) < p.min_seed_s * self.fps)

    def under(self, f, x, y):
        """The id whose box at frame f holds the point (the smallest, when boxes overlap), or None."""
        hits = [(w * h, t) for t, b in self.boxes.items() if f in b
                for cx, cy, w, h in [b[f]] if abs(x - cx) <= w / 2 and abs(y - cy) <= h / 2]
        return min(hits)[1] if hits else None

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

    def free(self, t):
        return t not in self.used and t not in self.out and len(self.chosen.keys() & self.boxes[t].keys()) <= self.overlap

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
        """The id that starts first after cur ends (in direction d), near its last box; None if none does."""
        end = max(self.boxes[cur], key=lambda f: d * f)
        cx, cy, w, _ = self.boxes[cur][end]
        cands = []
        for t, b in self.boxes.items():
            start = min(b, key=lambda f: d * f)
            x, y = b[start][:2]
            # ponytail: centre distance without velocity; a lunge across the gap can fail the gate (-> gap)
            if self.free(t) and -self.overlap <= d * (start - end) <= self.params.max_wait_s * self.fps \
                    and math.hypot(x - cx, y - cy) <= w:
                cands.append((d * start, t))
        return min(cands)[1] if cands else None

    def switches(self):
        frames = sorted(self.chosen)
        return [f for p, f in itertools.pairwise(frames) if self.chosen[f] != self.chosen[p]]
