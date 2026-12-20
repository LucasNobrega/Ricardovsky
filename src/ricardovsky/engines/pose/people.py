"""Who is who (TLD-0035): each track's segments sorted into two people by their clothes' colour, a near and a far
segment at the same time always being two different people. Players change ends every odd game, so the near track is
not always the same person."""
import cv2
import numpy as np

SHIRT, SHORTS = (5, 6, 12, 11), (11, 12, 14, 13)  # keypoint polygons: shoulders to hips, hips to knees
JOINTS = sorted(set(SHIRT + SHORTS))
SAMPLES = 6  # frames per segment
BINS = (8, 4, 4)  # HSV


def segments(raw, switches):
    """[(first, last, frames)] of one track (frames, 17, 3): its seen frames, cut at its id switches."""
    seen = np.isfinite(raw[:, :, 0]).any(axis=1)
    out = []
    for a, b in zip([0, *switches], [*switches, len(raw)]):
        f = np.flatnonzero(seen[a:b]) + a
        if len(f):
            out.append((int(f[0]), int(f[-1]), f))
    return out


def look(img, k, conf):
    """The shirt's and the shorts' HSV histograms (each sums to 1) of the person with keypoints k, or None."""
    if not (k[JOINTS, 2] >= conf).all():
        return None
    hsv, out = cv2.cvtColor(img, cv2.COLOR_BGR2HSV), []
    for poly in (SHIRT, SHORTS):
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, np.round(k[list(poly), :2]).astype(np.int32), 1)
        if mask.sum() < 20:
            return None
        h = cv2.calcHist([hsv], [0, 1, 2], mask, BINS, [0, 180, 0, 256, 0, 256]).ravel()
        out.append(h / h.sum())
    return np.concatenate(out)


def looks(video, tracks, conf):
    """Each segment's mean appearance, or None when no frame shows the shirt and the shorts. tracks: [(raw, segs)]."""
    want = {}  # frame -> [(track, segment)]
    for t, (raw, segs) in enumerate(tracks):
        for s, (_, _, frames) in enumerate(segs):
            ok = frames[(raw[frames][:, JOINTS, 2] >= conf).all(axis=1)]
            for f in ok[np.linspace(0, len(ok) - 1, min(SAMPLES, len(ok))).astype(int)] if len(ok) else ():
                want.setdefault(int(f), []).append((t, s))
    got = {}
    cap = cv2.VideoCapture(video)
    for f in sorted(want):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        for t, s in want[f] if ok else ():
            if (h := look(img, tracks[t][0][f], conf)) is not None:
                got.setdefault((t, s), []).append(h)
    cap.release()
    return [[np.mean(got[t, s], axis=0) if (t, s) in got else None for s in range(len(segs))]
            for t, (_, segs) in enumerate(tracks)]


def linked(segs):
    """The groups of segments (half, first, last, ...) linked by a near and a far one overlapping in time."""
    group = list(range(len(segs)))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i
    for i, (h, a, b, *_) in enumerate(segs):
        for j, (h2, c, d, *_) in enumerate(segs[:i]):
            if h != h2 and a <= d and c <= b:
                group[root(i)] = root(j)
    out = {}
    for i in range(len(segs)):
        out.setdefault(root(i), []).append(i)
    return list(out.values())


def start(segs, seen):
    """The two people's first looks: the longest near segment's, and the longest far one's at the same time."""
    def longest(idx):
        return max(idx, key=lambda i: len(segs[i][3]))
    p0 = longest([i for i in seen if segs[i][0] == 0] or seen)
    h, a, b = segs[p0][:3]
    rivals = [i for i in seen if segs[i][0] != h and segs[i][1] <= b and a <= segs[i][2]]
    others = [i for i in seen if segs[i][0] != h] or [i for i in seen if i != p0] or [p0]
    return [segs[p0][4], segs[longest(rivals or others)][4]]


def assign(near, far):
    """near, far: [(first, last, frames, look or None)] -> each segment's person (0 or 1), near and far lists.
    A near and a far segment that overlap in time are linked (different people); each linked group takes the choice,
    near = 0 / far = 1 or the swap, closer to the two people's mean looks. Person 0: the first near segment's."""
    segs = [(0, *s) for s in near] + [(1, *s) for s in far]  # (half, first, last, frames, look)
    seen = [i for i, s in enumerate(segs) if s[4] is not None]
    person = [h for h, *_ in segs]
    mean = start(segs, seen) if seen else None
    for _ in range(10 if seen else 0):
        before = list(person)
        for idx in linked(segs):
            cost = [sum(len(segs[i][3]) * np.abs(segs[i][4] - mean[segs[i][0] ^ c]).sum() for i in idx if i in seen)
                    for c in (0, 1)]
            for i in idx:
                person[i] = segs[i][0] ^ int(cost[1] < cost[0])
        for p in (0, 1):
            if mine := [i for i in seen if person[i] == p]:
                mean[p] = np.average([segs[i][4] for i in mine], axis=0, weights=[len(segs[i][3]) for i in mine])
        if person == before:
            break
    if near and person[min(range(len(near)), key=lambda i: segs[i][1])] == 1:
        person = [1 - p for p in person]
    return person[:len(near)], person[len(near):]


def people(video, near, far, conf):
    """near, far: (raw (frames, 17, 3), id switches) -> each track's [[first, last, person]], one per segment."""
    tracks = [(raw, segments(raw, sw)) for raw, sw in (near, far)]
    lk = looks(video, tracks, conf)
    sides = [[(*s, h) for s, h in zip(segs, lk[t])] for t, (_, segs) in enumerate(tracks)]
    who = assign(*sides)
    return [[[a, b, p] for (a, b, _), p in zip(segs, who[t])] for t, (_, segs) in enumerate(tracks)]
