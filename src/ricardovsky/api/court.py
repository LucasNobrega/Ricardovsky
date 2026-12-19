"""/api/videos/{id}/court, /api/court-shots/{id}[/reset] (TLD-0014): the court found in each camera shot, and the
owner's corrections. Every edit re-fits a homography from the court model, so what is stored is always a whole court."""
import json
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ricardovsky.api.videos import get_video
from ricardovsky.domain import court
from ricardovsky.storage import db

N = len(court.POINTS)
SHOT_SQL = """SELECT s.id, s.start_frame, s.end_frame, s.auto, s.keypoints, s.pinned, s.score, s.edited, v.width, v.height
    FROM court_shots s JOIN videos v ON v.id = s.video_id"""
PIN_WEIGHT = 100  # fewer than 4 pinned points: each counts as this many of the others (lands within ~1 px of the drop)
router = APIRouter()


class ShotEdit(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    keypoints: Annotated[list[tuple[float, float]], Field(min_length=N, max_length=N)] | None  # null: no court in this shot
    pinned: list[int] = []  # indices of the keypoints the owner placed; the rest are re-fitted around them


def as_shot(row):
    shot = {**dict(row), **{k: row[k] and json.loads(row[k]) for k in ("auto", "keypoints", "pinned")}, "edited": bool(row["edited"])}
    width, height = shot.pop("width"), shot.pop("height")
    return {**shot, "net": net(shot["keypoints"], width, height)}


def camera(h, width, height):
    """The 3x4 camera of a court homography h (metres -> pixels), or None when it has none. Square pixels and the
    principal point at the image centre leave the focal length the only unknown: the court's x and y axes must come
    out of the camera at right angles and with the same length (Zhang), solved together by least squares."""
    k0 = np.array([[1, 0, width / 2], [0, 1, height / 2], [0, 0, 1]])
    c = np.linalg.solve(k0, h)  # centred pixels
    a, b = c[:, 0], c[:, 1]
    lhs = np.array([a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2])
    rhs = -np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    w = lhs @ rhs / (lhs @ lhs)  # 1 / f²
    if not w > 0 or not 0.2 * width < w ** -0.5 < 20 * width:
        return None
    f = w ** -0.5
    k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    r = np.linalg.solve(k, h)
    if r[2, 2] == 0:  # the camera on the court's plane
        return None
    r /= (np.linalg.norm(r[:, 0]) + np.linalg.norm(r[:, 1])) / 2 * np.sign(r[2, 2])  # unit axes; the court in front
    u, _, vt = np.linalg.svd(np.column_stack([r[:, 0], r[:, 1], np.cross(r[:, 0], r[:, 1])]))
    rot = u @ vt  # the nearest rotation
    p = k @ np.column_stack([rot, r[:, 2]])
    up, ground = p @ [0, 0, 1, 1], p @ [0, 0, 0, 1]
    if up[1] / up[2] > ground[1] / ground[2]:  # z must point up the image: flip the court's normal
        p[:, 2] *= -1
    return p


def net(keypoints, width, height):
    """What the Court layer draws at the net, in source pixels: the division under it (the ground line across the
    doubles court, through the homography) and, through the camera, the net's ends ("posts") and its sagging tape.
    None without a court."""
    if keypoints is None:
        return None
    h, _ = cv2.findHomography(np.array(court.METRES, float), np.array(keypoints, float), 0)
    if h is None:
        return None
    x = court.NET_END_X
    ground = cv2.perspectiveTransform(np.array([[(-x, 0), (x, 0)]], float), h)[0].round(1).tolist()
    p = camera(h, width, height)
    if p is None:
        return {"ground": ground, "posts": None, "tape": None}

    def project(pts):
        q = np.column_stack([pts, np.ones(len(pts))]) @ p.T
        return (q[:, :2] / q[:, 2:]).round(1).tolist()
    xs = np.linspace(-x, x, 9)
    sag = court.NET_CENTRE_H + (court.NET_POST_H - court.NET_CENTRE_H) * (xs / x) ** 2  # ponytail: a parabola, not the catenary
    tape = project(np.column_stack([xs, np.zeros(9), sag]))
    posts = [project(np.array([[sx, 0, 0], [sx, 0, court.NET_POST_H]])) for sx in (-x, x)]
    return {"ground": ground, "posts": posts, "tape": tape}


def get_shot(con, sid):
    row = con.execute(SHOT_SQL + " WHERE s.id = ?", (sid,)).fetchone()
    if row is None:
        raise HTTPException(404, f"court shot {sid} not found")
    return as_shot(row)


def refit(keypoints, pinned):
    """The court through the pinned points (exactly, with 4 or more), the other points pulling it towards them."""
    metres, image = np.array(court.METRES, float), np.array(keypoints, float)
    use = pinned if len(pinned) >= 4 else [*range(N), *pinned * (PIN_WEIGHT - 1)]  # repeating a point weights it
    h, _ = cv2.findHomography(metres[use], image[use], 0)  # 0: least squares over all of them, no outlier rejection
    if h is None or not np.isfinite(h).all():
        raise HTTPException(422, "these points do not make a court: move them apart")
    out = cv2.perspectiveTransform(metres[None], h)[0]
    if not np.isfinite(out).all() or np.abs(out).max() > 1e5:
        raise HTTPException(422, "these points do not make a court: move them apart")
    return out.round(1).tolist()


def default_court(width, height):
    """A court as a camera high behind the near baseline sees it, centred: a start to drag into place."""
    corners = [(0.35 * width, 0.3 * height), (0.65 * width, 0.3 * height), (0.1 * width, 0.9 * height), (0.9 * width, 0.9 * height)]
    h = cv2.getPerspectiveTransform(np.float32(court.METRES[:4]), np.float32(corners))
    return cv2.perspectiveTransform(np.array([court.METRES], float), h)[0].round(1).tolist()


@router.get("/api/videos/{vid}/court")
def video_court(vid: int):
    """The court model (point names, lines) and the video's shots in frame order; no shots until the court step ran."""
    with db.session() as con:
        get_video(con, vid)
        shots = [as_shot(r) for r in con.execute(SHOT_SQL + " WHERE s.video_id = ? ORDER BY s.start_frame", (vid,))]
    return {"points": [name for name, _, _ in court.POINTS], "lines": court.LINES, "shots": shots}


@router.put("/api/court-shots/{sid}")
def edit_shot(sid: int, body: ShotEdit):
    if any(not 0 <= i < N for i in body.pinned):
        raise HTTPException(422, f"pinned: keypoint indices are 0 to {N - 1}")
    pinned = sorted(set(body.pinned))
    keypoints = None if body.keypoints is None else refit(body.keypoints, pinned)
    with db.session() as con:
        get_shot(con, sid)
        con.execute("UPDATE court_shots SET keypoints = ?, pinned = ?, edited = 1 WHERE id = ?",
                    (keypoints and json.dumps(keypoints), json.dumps(pinned if keypoints else []), sid))
        return get_shot(con, sid)


@router.post("/api/court-shots/{sid}/reset")
def reset_shot(sid: int):
    """Back to the court step's fit; where it found none, a default court to drag into place (an edit, then)."""
    with db.session() as con:
        shot = get_shot(con, sid)
        if shot["auto"] is None:
            w, h = con.execute("SELECT width, height FROM videos v JOIN court_shots s ON s.video_id = v.id WHERE s.id = ?",
                               (sid,)).fetchone()
            con.execute("UPDATE court_shots SET keypoints = ?, pinned = '[]', edited = 1 WHERE id = ?",
                        (json.dumps(default_court(w, h)), sid))
        else:
            con.execute("UPDATE court_shots SET keypoints = auto, pinned = '[]', edited = 0 WHERE id = ?", (sid,))
        return get_shot(con, sid)
