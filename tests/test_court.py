"""Court geometry self-check (TLD-0014) on synthetic frames, no footage: python -m tests.test_court"""
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ricardovsky.domain import court
from ricardovsky.engines.court.line_fit import CourtParams, LineFitCourtDetector


def fit(gray, metres, lines, params):
    return LineFitCourtDetector(params).fit(gray, metres, lines)


def run(video, metres, lines, params, progress=None):
    return LineFitCourtDetector(params).run(video, metres, lines, progress=progress)

W, H = 1280, 720
CORNERS = [(420, 190), (860, 190), (150, 660), (1130, 660)]  # far left, far right, near left, near right doubles corners
TRUTH = cv2.getPerspectiveTransform(np.float32(court.METRES[:4]), np.float32(CORNERS))  # metres -> pixels


def project(h, pts):
    return cv2.perspectiveTransform(np.array(pts, float)[None], h)[0]


def frame(with_court=True, seed=0, h=TRUTH):
    """A broadcast-like frame: blue court, white lines, the white net tape above the net line, an ad board, noise."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (140, 90, 40), np.uint8)  # BGR: hard-court blue
    if with_court:
        kp = project(h, court.METRES)
        for a, b in court.LINES:
            cv2.line(img, tuple(map(round, kp[a])), tuple(map(round, kp[b])), (235, 235, 235), 3, cv2.LINE_AA)
        left, right = project(h, [(-6.4, 0), (6.4, 0)])
        cv2.line(img, (round(left[0]), round(left[1]) - 40), (round(right[0]), round(right[1]) - 40), (240, 240, 240), 4)
    cv2.rectangle(img, (0, 0), (W, 60), (230, 230, 230), -1)  # a big bright board: not a thin line
    cv2.rectangle(img, (600, 400), (660, 560), (60, 200, 230), -1)  # a player
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def test_fit_finds_the_court():
    gray = cv2.cvtColor(frame(), cv2.COLOR_BGR2GRAY)
    h, score = fit(gray, np.array(court.METRES), court.LINES, CourtParams())
    assert h is not None and score > 0.8, score
    err = np.abs(project(h, court.METRES) - project(TRUTH, court.METRES)).max()
    assert err < 3, err  # every keypoint within 3 px


def test_no_court():
    h, score = fit(cv2.cvtColor(frame(with_court=False), cv2.COLOR_BGR2GRAY), np.array(court.METRES), court.LINES, CourtParams())
    assert h is None, score


def test_run_cuts_and_shots():
    """A clip: the court for 15 frames, the camera pans 40 px, 15 more, then a cut to a close-up (no court) for 20.
    Three shots: the pan starts one halfway between the keyframes around it, the cut the last."""
    panned = np.array([[1, 0, 40], [0, 1, 0], [0, 0, 1]]) @ TRUTH
    path = Path(tempfile.mkdtemp()) / "clip.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for i in range(30):
        out.write(frame(seed=i, h=TRUTH if i < 15 else panned))
    for i in range(20):
        out.write(np.full((H, W, 3), (60, 120 + i, 200), np.uint8))
    out.release()
    seen = []
    doc = run(path, court.METRES, court.LINES, CourtParams(), progress=seen.append)  # keyframes every 12 frames + cuts
    assert (doc["frames"], doc["width"], doc["height"]) == (50, W, H) and seen and max(seen) < 1
    assert [(s["start"], s["end"]) for s in doc["shots"]] == [(0, 18), (18, 30), (30, 50)], doc["shots"]
    for s, h in zip(doc["shots"], (TRUTH, panned)):
        assert np.abs(np.array(s["keypoints"]) - project(h, court.METRES)).max() < 4  # mp4v blurs the lines a little
    assert doc["shots"][2]["keypoints"] is None


def test_court_track_and_near_only():
    """TLD-0017: the feet through each shot's court back to metres; no court or no ankles: None; far half dropped."""
    from ricardovsky.domain.movement import court_track, near_only

    kp = project(TRUTH, court.METRES).tolist()
    spots = [(-2.0, -12.5), (3.0, 4.0)]  # behind the near baseline; on the far half
    smooth = [[None] * 17 for _ in range(4)]
    for f, (x, y) in enumerate(spots):
        px, py = project(TRUTH, [(x, y)])[0]
        smooth[f][15], smooth[f][16] = [px - 1, py], [px + 1, py]  # the ankles either side of the point
    smooth[2][15] = smooth[0][15]  # one ankle seen: that ankle
    track = court_track(smooth, [(0, 3, kp), (3, 4, None)])
    assert np.abs(np.array(track[:2]) - spots).max() < 0.01, track
    assert track[2] is not None and track[3] is None  # frame 3: no court in its shot
    strokes = [{"contact_s": f / 25} for f in range(4)]
    kept, dropped = near_only(strokes, track, 25)
    assert dropped == 1 and [s["contact_s"] * 25 for s in kept] == [0, 2, 3]


if __name__ == "__main__":
    test_court_track_and_near_only()
    test_fit_finds_the_court()
    test_no_court()
    test_run_cuts_and_shots()
    print("ok")
