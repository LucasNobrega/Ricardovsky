"""Court geometry self-check (TLD-0014) on synthetic frames, no footage: python -m tests.test_court"""
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ricardovsky.domain import court
from ricardovsky.engines.court.line_fit import (
    CourtFit,
    CourtParams,
    LineFitCourtDetector,
    LineMask,
)


def fit(gray, metres, lines, params):
    return LineFitCourtDetector(params).fit(gray, metres, lines)


def run(video, metres, lines, params, progress=None):
    return LineFitCourtDetector(params).run(video, metres, lines, progress=progress)

W, H = 1280, 720
CORNERS = [(420, 190), (860, 190), (150, 660), (1130, 660)]  # far left, far right, near left, near right doubles corners
TRUTH = cv2.getPerspectiveTransform(np.float32(court.METRES[:4]), np.float32(CORNERS))  # metres -> pixels


def project(h, pts):
    return cv2.perspectiveTransform(np.array(pts, float)[None], h)[0]


def frame(with_court=True, seed=0, h=TRUTH, tape=40):
    """A broadcast-like frame: blue court, white lines, the white net tape `tape` px above the net line, an ad board, noise."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (140, 90, 40), np.uint8)  # BGR: hard-court blue
    if with_court:
        kp = project(h, court.METRES)
        for a, b in court.LINES:
            cv2.line(img, tuple(map(round, kp[a])), tuple(map(round, kp[b])), (235, 235, 235), 3, cv2.LINE_AA)
        left, right = project(h, [(-6.4, 0), (6.4, 0)])
        cv2.line(img, (round(left[0]), round(left[1]) - tape), (round(right[0]), round(right[1]) - tape), (240, 240, 240), 4)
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


def test_camera_angles():
    from ricardovsky.domain.geometry import framing

    fitter = CourtFit(CourtParams(), np.array(court.METRES, float), court.LINES)
    for corners in (
        [(1050, 150), (1240, 600), (230, 150), (40, 600)],  # side
        [(750, 90), (1180, 340), (90, 360), (560, 670)],  # diagonal
        [(490, 90), (790, 90), (490, 650), (790, 650)],  # overhead
        [(922, 233), (1124, 422), (290, 333), (259, 619)],  # off-centre side
    ):
        truth = cv2.getPerspectiveTransform(np.float32(court.METRES[:4]), np.float32(corners))
        gray = cv2.cvtColor(frame(h=truth), cv2.COLOR_BGR2GRAY)
        h, score = fitter(gray)
        assert h is not None, (corners, score)
        kp = project(h, court.METRES)
        assert np.abs(kp - project(truth, court.METRES)).max() < 3, corners
        assert framing([kp], H)[0] == "ok"
        tracked, _ = fitter(gray, h)
        assert tracked is not None and np.abs(project(tracked, court.METRES) - kp).max() < 3


# a camera 1.5 m up and 7 m behind the near baseline: the sidelines lie 14 to 25 degrees from the baselines
LOW = cv2.getPerspectiveTransform(np.float32(court.METRES[:4]), np.float32([(446, 382), (868, 383), (-298, 569), (1522, 580)]))


def test_low_camera_behind_the_baseline():
    """#27: the sidelines were grouped with the baselines, so the right court was never tried, and lamp posts were taken
    for sidelines. The far baseline shows under the net tape (62 px above the net line), or is hidden by it (40)."""
    for tape in (62, 40):
        img = frame(h=LOW, tape=tape)
        for x in (240, 1010):
            cv2.line(img, (x, 60), (x, 380), (235, 235, 235), 5)  # lamp posts
        h, score = fit(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), np.array(court.METRES), court.LINES, CourtParams())
        assert h is not None, (tape, score)
        err = np.abs(project(h, court.METRES) - project(LOW, court.METRES))[4:].max()  # all but the doubles corners, far off-frame
        assert err < 5, (tape, err)


def test_courts_no_camera_sees():
    """The false courts of #27 are refused before they are scored: lamp posts as sidelines with the net tape as the
    service line, and the near baseline taken for the service line, which puts the camera where the player stands."""
    from ricardovsky.engines.court.line_fit import HypothesisGenerator

    metres = np.array(court.METRES, float)
    posts = cv2.getPerspectiveTransform(np.float32(metres[[10, 11, 6, 7]]), np.float32([(240, 356), (1010, 356), (240, 576), (1010, 576)]))
    slid = cv2.getPerspectiveTransform(np.float32(metres[[4, 5, 10, 11]]), np.float32([(503, 353), (777, 353), (128, 489), (1152, 489)]))
    hs = np.array([TRUTH, LOW, posts, slid])
    assert HypothesisGenerator(metres).plausible(hs, W, H).tolist() == [True, True, False, False]
    assert HypothesisGenerator(metres, camera=False).plausible(hs, W, H).all()


def test_crowd_blobs_do_not_hide_the_court():
    """#28: rows of seats above the court, short bright dashes in lines, make long false Hough lines that crowd out
    the court's. Lines come from the long blobs first, so the court still fits (without it: a wrong court, 0.85)."""
    img = frame()
    for y in range(66, 176, 8):  # rows of seats: dashes in a line, gaps shorter than Hough's maxLineGap
        for x in range(0, W, 14):
            cv2.line(img, (x, y + x // 60), (x + 8, y + (x + 8) // 60), (235, 235, 235), 2)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fitter = CourtFit(CourtParams(), np.array(court.METRES, float), court.LINES)
    mask = LineMask(CourtParams())(gray)
    assert (fitter.long_blobs(mask)[62:190] > 0).sum() < 0.1 * (mask[62:190] > 0).sum()  # the seats are gone
    h, score = fitter(gray)
    assert h is not None and np.abs(project(h, court.METRES) - project(TRUTH, court.METRES)).max() < 3, score


def test_quads():
    """The crossings of every pair of lines, against one pair at a time; parallel and far-off ones are dropped."""
    import itertools

    from ricardovsky.engines.court.line_fit import HypothesisGenerator

    rng = np.random.default_rng(2)
    horiz = [np.array([rng.normal(0, .1), 1, -y]) for y in (100, 300, 500, 650)] + [np.array([1.0, 0, -50])]
    vert = [np.array([1, rng.normal(0, .3), -x]) for x in (200, 600, 900)] + [np.array([1.0, 0, -700])]
    want = []
    for (h1, h2), (v1, v2) in itertools.product(itertools.combinations(horiz, 2), itertools.combinations(vert, 2)):
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b, c, d = (q[:2] / q[2] for q in (np.cross(h, v) for h in (h1, h2) for v in (v1, v2)))
        if np.isfinite([a, b, c, d]).all() and np.abs([a, b, c, d]).max() <= 4 * 1280:
            if np.linalg.det([b - a, c - a]) < 0:
                a, b, c, d = b, a, d, c
            want += [[a, b, c, d], [c, a, d, b]]
    got = HypothesisGenerator.quads(horiz, vert, 1280, 720)
    assert 0 < len(want) < 2 * 10 * 6 and np.array_equal(got, want), (len(got), len(want))
    assert HypothesisGenerator.quads(horiz[:1], vert, 1280, 720).shape == (0, 4, 2)


def test_homographies():
    """The closed form against OpenCV's, one box and quad at a time; a quad with its last three corners in line is dropped."""
    from ricardovsky.engines.court.line_fit import HypothesisGenerator

    boxes = HypothesisGenerator(np.array(court.METRES, float)).boxes[::7]
    quads = np.array([CORNERS, [(1050, 150), (1240, 600), (230, 150), (40, 600)], [(0, 0), (1, 1), (5, 5), (2, 2)]], float)
    got = HypothesisGenerator.homographies(boxes, quads)
    want = [cv2.getPerspectiveTransform(np.float32(b), np.float32(q)) for q in quads[:2] for b in boxes]
    assert len(got) == len(want) and np.allclose(got, want, rtol=1e-3, atol=1e-3)


def test_searches_back_off():
    """No court for 3 s, then one: few full searches, and the court is followed back to the keyframe it appears in."""
    from ricardovsky.engines.court.line_fit import ShotTracker

    class Video:  # 6 s at 30 fps, no cut; each frame carries its number
        n = 0

        def get(self, prop):
            return {cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_FRAME_COUNT: 180}[prop]

        def read(self):
            self.n += 1
            return self.n <= 180, np.full((72, 128, 3), self.n, np.uint8)

    class Fit:
        metres = np.array(court.METRES, float)

        def __init__(self):
            self.searched = []

        def __call__(self, gray, prev, search=True):
            i = int(gray[0, 0]) - 1
            if prev is None:
                self.searched.append(i)
            return (TRUTH, 0.9) if i >= 90 and (search or prev is not None) else (None, 0.0)

    shots, searched = {}, {}
    for fast in (True, False):
        fake = Fit()
        tracker = ShotTracker(CourtParams(fast=fast), fake)
        shots[fast] = [(s["start"], s["end"], s["keypoints"] is None) for s in tracker.shots(*tracker.keyframes(Video(), None))]
        searched[fast] = fake.searched
    assert shots[True] == shots[False] == [(0, 89, True), (89, 180, False)], shots
    assert searched[False] == list(range(0, 91, 3)), searched  # every keyframe
    assert searched[True] == [0, 3, 9, 21, 36, 51, 66, 81, 96], searched  # the wait doubles up to search_every_s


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
    doc = run(path, court.METRES, court.LINES, CourtParams(), progress=seen.append)  # keyframes every 2 frames + cuts
    assert (doc["frames"], doc["width"], doc["height"]) == (50, W, H) and seen and max(seen) < 1
    assert [(s["start"], s["end"]) for s in doc["shots"]] == [(0, 15), (15, 30), (30, 50)], doc["shots"]  # the pan at its frame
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
    track = court_track({"smooth": smooth}, [(0, 3, kp), (3, 4, None)])
    assert np.abs(np.array(track[:2]) - spots).max() < 0.01, track
    assert track[2] is not None and track[3] is None  # frame 3: no court in its shot
    strokes = [{"contact_s": f / 25} for f in range(4)]
    kept, dropped = near_only(strokes, track, 25)
    assert dropped == 1 and [s["contact_s"] * 25 for s in kept] == [0, 2, 3]
    # TLD-0035: the other person's contact dropped; a contact outside every segment kept
    from ricardovsky.domain.movement import the_players
    kept, dropped = the_players(strokes, [[0, 1, 0], [2, 2, 1]], 0, 25)
    assert dropped == 1 and [s["contact_s"] * 25 for s in kept] == [0, 1, 3]


def test_on_court():
    """#18: image points on the ground -> metres through their frame's shot; NaN in a shot without a court."""
    from ricardovsky.domain.movement import on_court

    kp = project(TRUTH, court.METRES).tolist()
    ground = on_court([(0, 10, kp), (10, 20, None)])
    px = project(TRUTH, [(2.0, -9.0), (-1.0, 5.0)])
    m = ground([3, 4, 15], [px[0], px[1], px[0]])
    assert np.abs(m[:2] - [(2.0, -9.0), (-1.0, 5.0)]).max() < 0.01 and np.isnan(m[2]).all(), m


def test_ankles_at_ankle_height():
    """#39: an ankle 8 cm up, seen by a known broadcast-like camera, lands over the foot through the shot's camera;
    taken as on the ground it reads ~0.2 m deeper."""
    from ricardovsky.domain.movement import ANKLE_H, ankles

    w, h, f = 1280, 720, 1500.0
    centre = np.array([0.5, -30.0, 9.0])  # metres: behind the near baseline, 9 m up
    z = np.array([0, 2.0, 0]) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    rot = np.stack([x, np.cross(z, x), z])
    p = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]) @ np.column_stack([rot, -rot @ centre])

    def proj(pt):
        q = p @ [*pt, 1]
        return (q[:2] / q[2]).tolist()

    kp = [proj((mx, my, 0)) for mx, my in court.METRES]
    joints = [None] * 17
    joints[15] = joints[16] = proj((1.0, -12.5, ANKLE_H))
    over, _ = ankles({"smooth": [joints], "width": w, "height": h}, [(0, 1, kp)])
    ground, _ = ankles({"smooth": [joints]}, [(0, 1, kp)])  # no image size: no camera, on the ground
    assert np.abs(over[0, 0] - (1.0, -12.5)).max() < 0.02, over[0]
    assert ground[0, 0, 1] - (-12.5) > 0.1, ground[0]  # deeper: away from the camera


def test_movement_stats():
    """TLD-0018: speed and distance of a walk; no speed across shots or for a jump; foot moves; the split step's hip
    dip; stances of right- and left-handers."""
    from ricardovsky.domain.movement import (
        speed,
        split_step,
        split_width,
        stance,
        steps,
        stroke_stats,
        video_stats,
    )

    fps, n = 25, 100
    shot = np.zeros(n, int)
    a = np.zeros((n, 2, 2))
    a[:, :, 0] = (2.0 * np.arange(n) / fps)[:, None]  # both ankles walk along the baseline at 2 m/s
    a[:, :, 1] = -12.5  # behind the near baseline
    st = video_stats(a, shot, fps)
    assert st["top_speed"] == 2.0 and abs(st["distance_m"] - 2.0 * (n - 4) / fps) < 0.05, st
    assert st["zones_s"] == {"behind": n / fps, "middle": 0, "inside": 0}, st
    shot[50:] = 1  # a cut at 50: no speed in the windows across it
    v = speed(a[:, 0], shot, fps)
    assert np.isnan(v[48:52]).all() and np.isfinite(v[2:48]).all()
    b = a.copy()
    b[70:, :, 0] += 3  # the track jumps 3 m in a frame
    assert np.isnan(speed(b[:, 0], np.zeros(n, int), fps)[68:72]).all()

    still = np.zeros((n, 2, 2))
    for f0 in (20, 60):  # the left ankle moves 0.5 m twice, at 2.5 m/s; the right one stands
        still[f0:, 0, 0] += np.clip((np.arange(n - f0)) / 5, 0, 1)[:, None].ravel() * 0.5
    assert steps(still, np.zeros(n, int), fps) == 2

    p = [[None] * 17 for _ in range(n)]
    for f in range(n):  # shoulders at y 300, hips at 430 (torso 130 px); the hips dip 10 px around frame 38
        dip = 10 * np.exp(-((f - 38) / 2) ** 2)
        p[f][5], p[f][6], p[f][11], p[f][12] = [600, 300], [680, 300], [610, 430 + dip], [670, 430 + dip]
    assert split_step(p, 50, fps) == 0.48  # landed 12 frames before contact
    assert split_step([[None] * 17] * n, 50, fps) is None
    # its width: the ankles 0.9 m apart on the court, 150 px in the picture against 60 px of hips; no court: no metres
    w = np.full((n, 2, 2), np.nan)
    w[30:46] = [[-0.45, -12], [0.45, -12]]
    for f in range(n):
        p[f][15], p[f][16] = [565, 560], [715, 560]
    assert split_width(w, p, 38, fps) == (0.9, 2.5)
    assert split_width(np.full((n, 2, 2), np.nan), p, 38, fps) == (None, 2.5)
    [row] = stroke_stats(w, shot, p, fps, [{"id": 1, "type": "forehand", "start_s": 1.6, "contact_s": 2.0, "end_s": 2.4}], "right")
    assert (row["split_s"], row["split_width_m"], row["split_width_hips"]) == (0.48, 0.9, 2.5), row

    for (left, right), fh, hand, band in [
            (((-0.5, 0), (0.5, 0)), True, "right", "open"), (((0, 0.8), (0, 0)), True, "right", "neutral"),
            (((0.4, 0.8), (0, 0)), True, "right", "closed"), (((-0.5, 0), (0.5, 0)), False, "right", "open"),
            (((0, 0), (-0.4, 0.8)), False, "right", "closed"), (((-0.5, 0), (0.5, 0)), True, "left", "open"),
            (((-0.5, 0), (0.5, 0)), False, "left", "open"), (((-0.3, 0.3), (0, 0)), True, "right", "semi-open")]:
        assert stance(np.array(left), np.array(right), fh, hand)[1] == band, (left, right, fh, hand)

    a[60, 0], a[60, 1] = (-0.5, -12.5), (0.5, -12.5)
    (row,) = stroke_stats(a, np.zeros(n, int), p, fps, [{"id": 7, "type": "forehand", "start_s": 1.0, "contact_s": 2.4,
                                                          "end_s": 3.0}], "right")
    assert row["id"] == 7 and row["contact"] == [0.0, -12.5] and row["base_m"] == 1.0 and row["stance"] == "open", row
    assert row["top_speed"] == 2.0 and row["moved_m"] > 2 and row["split_s"] == 0.88, row  # the dip at 38, 22 frames before


def test_slow_pan_starts_shots():
    """A pan moving under tol per keyframe still starts a new shot each time it has moved tol from the shot's start."""
    from ricardovsky.engines.court.line_fit import ShotTracker
    court = np.zeros((14, 2))
    pan = [(i, court + [3.0 * i, 0], 1.0) for i in range(10)]  # 3 px a keyframe, 27 px in all
    groups = ShotTracker.groups(pan, tol=10)
    assert [[kf[0] for kf in g] for g in groups] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]], groups
    assert len(ShotTracker.groups([(0, None, 0), (1, None, 0), (2, court, 1)], tol=10)) == 2  # no court, then one


def test_follow_glides_across_a_pan():
    """#23: two shots of one pan glide from middle to middle; a lost court and a cut start new runs."""
    from ricardovsky.domain.geometry import courts, follow, glides
    kp = project(TRUTH, court.METRES)
    far = (kp * 0.5).tolist()
    shots = [(0, 10, kp.tolist()), (10, 20, (kp + [5, 0]).tolist()), (20, 30, None), (30, 40, far)]
    assert glides(shots) == [True, False, False, False]
    out = follow(shots)
    assert [(s, e, run, b is a) for s, e, run, a, b, _ in out] == \
        [(0, 5, 0, True), (5, 15, 0, False), (15, 20, 0, True), (20, 30, 1, True), (30, 40, 2, True)]
    assert np.allclose(np.array(courts(shots)[10]) - kp, [(10 - 4.5) / 10 * 5, 0])  # 55 % of the way from A's middle to B's
    assert sum(e - s for s, e, *_ in out) == 40  # every frame once


def test_framing():
    """#50: the camera check's verdicts on a 1080-high picture, from the near (keypoints 2, 3) and far (0, 1) baselines."""
    from ricardovsky.domain.geometry import framing

    def kp(near, far):
        k = np.zeros((14, 2))
        k[[2, 3], 1], k[[0, 1], 1] = near, far
        return k.tolist()
    assert framing([], 1080)[0] == framing([None, None, kp(800, 350)], 1080)[0] == "no_court"
    assert framing([kp(1100, 400)] * 3, 1080)[0] == "cut_off"
    assert framing([kp(760, 560), None], 1080)[0] == "low"  # a court-level camera: 19 % of the height
    assert framing([kp(860, 330)] * 4 + [None], 1080) == ("ok", "Court found in 4 of 5 frames: the camera is well placed.")


if __name__ == "__main__":
    test_court_track_and_near_only()
    test_on_court()
    test_framing()
    test_ankles_at_ankle_height()
    test_movement_stats()
    test_slow_pan_starts_shots()
    test_follow_glides_across_a_pan()
    test_fit_finds_the_court()
    test_camera_angles()
    test_low_camera_behind_the_baseline()
    test_courts_no_camera_sees()
    test_crowd_blobs_do_not_hide_the_court()
    test_quads()
    test_homographies()
    test_searches_back_off()
    test_no_court()
    test_run_cuts_and_shots()
    print("ok")
