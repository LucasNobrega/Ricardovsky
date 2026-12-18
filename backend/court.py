"""/api/videos/{id}/court, /api/court-shots/{id}[/reset] (TLD-0014): the court found in each camera shot, and the
owner's corrections. Every edit re-fits a homography from the court model, so what is stored is always a whole court."""
import json
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.videos import get_video
from shared import court, db

N = len(court.POINTS)
SHOT_SQL = "SELECT id, start_frame, end_frame, auto, keypoints, pinned, score, edited FROM court_shots"
PIN_WEIGHT = 100  # fewer than 4 pinned points: each counts as this many of the others (lands within ~1 px of the drop)
router = APIRouter()


class ShotEdit(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    keypoints: Annotated[list[tuple[float, float]], Field(min_length=N, max_length=N)] | None  # null: no court in this shot
    pinned: list[int] = []  # indices of the keypoints the owner placed; the rest are re-fitted around them


def as_shot(row):
    return {**dict(row), **{k: row[k] and json.loads(row[k]) for k in ("auto", "keypoints", "pinned")}, "edited": bool(row["edited"])}


def get_shot(con, sid):
    row = con.execute(SHOT_SQL + " WHERE id = ?", (sid,)).fetchone()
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
        shots = [as_shot(r) for r in con.execute(SHOT_SQL + " WHERE video_id = ? ORDER BY start_frame", (vid,))]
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
