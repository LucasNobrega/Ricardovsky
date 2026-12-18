"""Identity: follow the near player across tracker id switches and camera cuts."""
import itertools
import math


def stitch(boxes, fps, max_wait_s=0.5, min_height=0.5, min_seed_s=1.0, max_overlap_s=0.5):
    """Follow the near player across tracker id switches and camera cuts.

    boxes: {track id: {frame: (cx, cy, w, h)}} in source pixels.
    Seed = the id with the biggest summed box area (from behind the baseline, the near player).
    When the current id ends, continue with the first id that starts within max_wait_s and whose box
    centre is within one box-width of the last box; otherwise stop (a gap beats a jump to another person).
    The same rule runs backwards from the seed's first frame, for ids that ended before the seed began.
    Edited footage cuts between shots and the player reappears elsewhere, so when a chain stops, the
    biggest id left that overlaps the chosen frames by at most max_overlap_s seeds a new chain, if its mean box height is
    at least min_height of the first seed's (the far player and ball kids are much smaller) and it lasts
    min_seed_s or more (a 1-2 frame false positive in a hole of the player's own track is not a new shot).
    A cross-fade between shots shows the player twice, so the old and the new id overlap for a few frames:
    a track may overlap the chosen frames by up to max_overlap_s, and those frames stay with the id already
    chosen.
    Returns ({frame: id}, sorted frames where the id changed).
    """
    area = {t: sum(w * h for _, _, w, h in b.values()) for t, b in boxes.items()}
    height = {t: sum(b[3] for b in v.values()) / len(v) for t, v in boxes.items()}
    chosen, used = {}, set()
    overlap = int(max_overlap_s * fps)

    def free(t):
        return t not in used and len(chosen.keys() & boxes[t].keys()) <= overlap

    def take(t):
        used.add(t)
        for f in boxes[t]:
            chosen.setdefault(f, t)  # overlapping frames keep the id chosen first

    first = max(area, key=area.get)
    for seed in sorted(area, key=area.get, reverse=True):
        # ponytail: the height gate is relative to the first seed; a shot zoomed far out is skipped (-> gap)
        if not free(seed) or height[seed] < min_height * height[first] or (chosen and len(boxes[seed]) < min_seed_s * fps):
            continue
        take(seed)
        for d in (1, -1):  # d = direction of time
            cur = seed
            while True:
                end = max(boxes[cur], key=lambda f: d * f)
                cx, cy, w, _ = boxes[cur][end]
                cands = []
                for t, b in boxes.items():
                    start = min(b, key=lambda f: d * f)
                    x, y = b[start][:2]
                    # ponytail: centre distance without velocity; a lunge across the gap can fail the gate (-> gap)
                    if free(t) and -overlap <= d * (start - end) <= max_wait_s * fps and math.hypot(x - cx, y - cy) <= w:
                        cands.append((d * start, t))
                if not cands:
                    break
                cur = min(cands)[1]
                take(cur)
    frames = sorted(chosen)
    return chosen, [f for p, f in itertools.pairwise(frames) if chosen[f] != chosen[p]]
