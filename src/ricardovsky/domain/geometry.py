"""The court seen by the camera (TLD-0014, #24): a Court is the 14 keypoints in pixels and their homography from
the court model; the Camera comes out of that homography; the Net is drawn through both; follow() gives every frame
its court, gliding across a camera move (#23). numpy + OpenCV."""
import itertools
import math
from bisect import bisect_right

import cv2
import numpy as np

from ricardovsky.domain import court as model
from ricardovsky.domain.errors import Invalid

N = len(model.POINTS)
METRES = np.array(model.METRES, float)
PIN_WEIGHT = 100  # fewer than 4 pinned points: each counts as this many of the others (lands within ~1 px of the drop)
GLIDE = 0.1  # two neighbouring shots whose courts moved less than this share of the court's width: one camera move (#23)


LOW = 0.2  # the court's depth on the picture (between opposite edges, a share of its height) below this: a low camera


def framing(fits, height):
    """The camera check (#50) from the court fitted on a few frames ([keypoints | None], source pixels):
    (verdict, what to change): "no_court", "cut_off" (a court edge below the picture), "low" or "ok".
    ponytail: LOW from 7 videos (court-level practice cameras 0.24-0.34, broadcast 0.45-0.66; a camera on the ground
    finds no court at all); tune with the owner's own recordings (#53)."""
    found = [np.array(k, float) for k in fits if k is not None]
    if not fits or len(found) * 2 < len(fits):
        return "no_court", (f"No court found in {len(fits) - len(found)} of {len(fits)} frames. Raise the camera "
                            "to 2 m or more (a fence or a tripod), with both baselines and both sidelines "
                            "in view: from the ground the lines look almost flat and can't be found.")
    # Compare opposite edge midpoints. From the side, the sidelines span
    # the picture vertically and the baseline centres can be level.
    edges = np.array([[k[pair, 1].mean() for pair in ([0, 1], [2, 3], [0, 2], [1, 3])] for k in found])
    near = float(np.median(edges.max(axis=1))) / height
    far = float(np.median(edges.min(axis=1))) / height
    if near > 1:
        return "cut_off", ("A court edge is below the picture. Tilt the camera down or move it back so the "
                           "player's feet stay in view.")
    if near - far < LOW:
        return "low", (f"The camera is low: the court is only {near - far:.0%} of the picture's height, so the far "
                       "half is squashed and its distances are rough. Raise it to 2 m or more.")
    return "ok", f"Court found in {len(found)} of {len(fits)} frames: the camera is well placed."


def glides(shots):
    """[bool] per shot of [(start, end, keypoints or None)]: its court glides into the next shot's, a pan or zoom, not
    a cut: both have a court, and its points moved less than GLIDE of the court's width (median). The page and
    follow() both go by it."""
    def near(a, b):
        a, b = np.array(a, float), np.array(b, float)
        return bool(np.median(np.hypot(*(a - b).T)) < GLIDE * np.ptp(a[:, 0]))
    return [bool(a[2] and b[2]) and near(a[2], b[2]) for a, b in itertools.pairwise(shots)] + [False]


def follow(shots):
    """The court of every frame (#23): [(start, end, run, a, b, t)] in frame order, end exclusive: frames start..end-1
    see court a (keypoints or None) gliding towards court b, t[f - start] (0..1) of the way. Across a camera move the
    court glides from each shot's middle frame to the next one's; elsewhere a shot holds its court (b = a, t = 0).
    run: which run of gliding shots, so a new run is a cut (or the court lost or found). Mapping a point through a
    and b and mixing the two by t stands in for a fit per frame: two cameras per shot, not one per frame.
    ponytail: linear between keyframe courts, not a per-frame fit (#22, #28)."""
    link, out, run = glides(shots), [], -1
    mid = [(s + e - 1) / 2 for s, e, _ in shots]
    for i, (s, e, kp) in enumerate(shots):
        run += not (i and link[i - 1])
        lo = math.ceil(mid[i]) if i and link[i - 1] else s
        hi = math.ceil(mid[i]) if link[i] else e
        if lo < hi:
            out.append((lo, hi, run, kp, kp, np.zeros(hi - lo)))
        if link[i]:
            f = np.arange(math.ceil(mid[i]), math.ceil(mid[i + 1]))
            out.append((int(f[0]), int(f[-1]) + 1, run, kp, shots[i + 1][2], (f - mid[i]) / (mid[i + 1] - mid[i])))
    return out


def courts(shots):
    """{frame: keypoints} of follow(shots), where a court is."""
    return {start + j: (np.array(a) + w * (np.array(b) - np.array(a))).tolist()
            for start, end, _, a, b, t in follow(shots) if a for j, w in enumerate(t)}


class Court:
    def __init__(self, keypoints):
        self.keypoints = keypoints  # [[x, y]] * 14 in source pixels, in the model's order

    def homography(self):
        """Metres -> pixels, or None when the points do not make one."""
        h, _ = cv2.findHomography(METRES, np.array(self.keypoints, float), 0)
        return h

    def usable(self):
        """Can this keyframe support ground-plane mapping, even if 3D calibration fails?"""
        points = np.asarray(self.keypoints, float)
        if points.shape != METRES.shape or not np.isfinite(points).all():
            return False
        h = self.homography()
        return h is not None and np.isfinite(h).all() and np.linalg.matrix_rank(h) == 3

    def to_metres(self, point):
        """An image point on the ground -> court metres."""
        return self.metres([point])[0]

    def metres(self, points, height=0.0, size=None):
        """Image points -> court metres [[x, y]] under them: points on the ground through the inverse of this court's
        homography, or points `height` m up through its camera (size: the image's (width, height)). Without a camera,
        on the ground."""
        camera = height and size and Camera.from_homography(self.homography(), *size)
        if camera:
            h = np.linalg.inv(camera.plane(height))
        else:
            h, _ = cv2.findHomography(np.array(self.keypoints, float), METRES, 0)
        return cv2.perspectiveTransform(np.array([points], float), h)[0].round(2).tolist()

    @classmethod
    def through(cls, keypoints, pinned):
        """The court through the pinned points (exactly, with 4 or more), the other points pulling it towards them."""
        image = np.array(keypoints, float)
        use = pinned if len(pinned) >= 4 else [*range(N), *pinned * (PIN_WEIGHT - 1)]  # repeating a point weights it
        h, _ = cv2.findHomography(METRES[use], image[use], 0)  # 0: least squares over all of them, no outlier rejection
        if h is None or not np.isfinite(h).all():
            raise Invalid("these points do not make a court: move them apart")
        out = cv2.perspectiveTransform(METRES[None], h)[0]
        if not np.isfinite(out).all() or np.abs(out).max() > 1e5:
            raise Invalid("these points do not make a court: move them apart")
        return cls(out.round(1).tolist())

    @classmethod
    def default(cls, width, height):
        """A court as a camera high behind the near baseline sees it, centred: a start to drag into place."""
        corners = [(0.35 * width, 0.3 * height), (0.65 * width, 0.3 * height), (0.1 * width, 0.9 * height),
                   (0.9 * width, 0.9 * height)]
        h = cv2.getPerspectiveTransform(np.float32(model.METRES[:4]), np.float32(corners))
        return cls(cv2.perspectiveTransform(METRES[None], h)[0].round(1).tolist())


class Camera:
    """A 3x4 pinhole camera, metres (z up) -> pixels."""

    def __init__(self, p):
        self.p = p

    @classmethod
    def from_homography(cls, h, width, height):
        """The camera of a court homography, or None when it has none. Square pixels and the principal point at the
        image centre leave the focal length the only unknown: the court's x and y axes must come out of the camera at
        right angles and with the same length (Zhang), solved together by least squares."""
        f = cls.focal(h, width, height)
        if f is None:
            return None
        k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
        r = np.linalg.solve(k, h)
        if r[2, 2] == 0:  # the camera on the court's plane
            return None
        r /= (np.linalg.norm(r[:, 0]) + np.linalg.norm(r[:, 1])) / 2 * np.sign(r[2, 2])  # unit axes; the court in front
        u, _, vt = np.linalg.svd(np.column_stack([r[:, 0], r[:, 1], np.cross(r[:, 0], r[:, 1])]))
        p = k @ np.column_stack([u @ vt, r[:, 2]])  # u @ vt: the nearest rotation
        up, ground = p @ [0, 0, 1, 1], p @ [0, 0, 0, 1]
        if up[1] / up[2] > ground[1] / ground[2]:  # z must point up the image: flip the court's normal
            p[:, 2] *= -1
        return cls(p)

    @staticmethod
    def focal(h, width, height):
        """The focal length in pixels that makes the court's axes orthogonal and equal, or None if implausible."""
        c = np.linalg.solve(np.array([[1, 0, width / 2], [0, 1, height / 2], [0, 0, 1]]), h)  # centred pixels
        a, b = c[:, 0], c[:, 1]
        lhs = np.array([a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2])
        rhs = -np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
        if not lhs.any():
            return None
        w = lhs @ rhs / (lhs @ lhs)  # 1 / f²
        return w ** -0.5 if w > 0 and 0.2 * width < w ** -0.5 < 20 * width else None

    def plane(self, z):
        """The homography of the horizontal plane z metres up: (x, y) metres -> pixels."""
        return self.p[:, [0, 1, 3]] + np.outer(self.p[:, 2], [0, 0, z])

    def project(self, pts):
        q = np.column_stack([pts, np.ones(len(pts))]) @ self.p.T
        return (q[:, :2] / q[:, 2:]).round(1).tolist()


class CourtCameras:
    """Metric cameras for follow() segments. Fit only the keyframes queried by the picker."""

    def __init__(self, segments, width, height):
        self.segments, self.size = segments, (width, height)
        self.starts = [s[0] for s in segments]
        self.cache = {}
        self.available = self.missing = 0

    def calibrate(self, keypoints):
        # All keyframe lists live in self.segments and can occur in multiple adjacent segments.
        key = id(keypoints)
        if key not in self.cache:
            self.cache[key] = self.fit(keypoints)
        return self.cache[key]

    def fit(self, keypoints):
        if not keypoints:
            return None
        h = Court(keypoints).homography()
        if h is None or not np.isfinite(h).all():
            return None
        try:
            camera = Camera.from_homography(h, *self.size)
        except np.linalg.LinAlgError:
            return None
        if camera is None:
            return None
        # A homography can fit painted lines even when the pinhole assumptions are wrong.
        q = np.c_[METRES, np.ones(N)] @ camera.plane(0).T
        if not np.isfinite(q).all() or (q[:, 2] <= 0).any():
            return None
        errors = q[:, :2] / q[:, 2:] - keypoints
        rms = np.sqrt(np.mean(np.sum(errors**2, axis=1)))
        return camera if rms <= .01 * self.size[0] else None

    def view(self, frame):
        i = bisect_right(self.starts, frame) - 1
        if i < 0 or frame >= self.segments[i][1]:
            return None
        start, _, _, a, b, t = self.segments[i]
        first = self.calibrate(a)
        if a is b or first is None:
            return first
        last = self.calibrate(b)
        if last is None:
            return None
        # Both matrices use the same metric scale. Interpolate only within a continuous camera move.
        return Camera(first.p + t[frame - start] * (last.p - first.p))

    def __call__(self, frame):
        camera = self.view(frame)
        self.available += camera is not None
        self.missing += camera is None
        return camera


class Net:
    """What the Court layer draws at the net, in source pixels: the division under it (the ground line across the
    doubles court, through the homography) and, through the camera, the net's ends ("posts") and its sagging tape."""

    X = model.NET_END_X

    @classmethod
    def drawing(cls, court, width, height):
        """{ground, posts, tape}; posts and tape None without a camera; None without a court."""
        h = court and court.homography()
        if h is None:
            return None
        ground = cv2.perspectiveTransform(np.array([[(-cls.X, 0), (cls.X, 0)]], float), h)[0].round(1).tolist()
        camera = Camera.from_homography(h, width, height)
        if camera is None:
            return {"ground": ground, "posts": None, "tape": None}
        posts = [camera.project(np.array([[sx, 0, 0], [sx, 0, model.NET_POST_H]])) for sx in (-cls.X, cls.X)]
        return {"ground": ground, "posts": posts, "tape": camera.project(cls.tape())}

    @classmethod
    def tape(cls, n=9):
        """n points along the tape in metres, sagging from the posts to the centre strap."""
        xs = np.linspace(-cls.X, cls.X, n)
        sag = model.NET_CENTRE_H + (model.NET_POST_H - model.NET_CENTRE_H) * (xs / cls.X) ** 2  # ponytail: a parabola, not the catenary
        return np.column_stack([xs, np.zeros(n), sag])
