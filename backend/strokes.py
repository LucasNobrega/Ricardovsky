"""/api/videos/{id}/strokes, /api/strokes/{id}: the labelled strokes of a video (TLD-0002, 0004)."""
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict

from backend.videos import get_video
from shared import db

STROKE_SQL = "SELECT id, type, start_s, end_s, contact_s, notes FROM strokes"
router = APIRouter()


class StrokePatch(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)  # inf would be stored, then break every JSON response

    type: str | None = None
    start_s: float | None = None
    end_s: float | None = None
    contact_s: float | None = None
    notes: str | None = None


class Stroke(StrokePatch):
    type: str
    start_s: float
    end_s: float


def get_stroke(con, sid):
    row = con.execute(STROKE_SQL + " WHERE id = ?", (sid,)).fetchone()
    if row is None:
        raise HTTPException(404, f"stroke {sid} not found")
    return dict(row)


@router.get("/api/videos/{vid}/strokes")
def list_strokes(vid: int):
    with db.session() as con:
        get_video(con, vid)
        return [dict(r) for r in con.execute(STROKE_SQL + " WHERE video_id = ? ORDER BY start_s", (vid,))]


@router.post("/api/videos/{vid}/strokes", status_code=201)
def create_stroke(vid: int, body: Stroke):
    with db.session() as con:
        get_video(con, vid)
        cur = con.execute(
            "INSERT INTO strokes (video_id, type, start_s, end_s, contact_s, notes) VALUES (?, ?, ?, ?, ?, ?)",
            (vid, body.type, body.start_s, body.end_s, body.contact_s, body.notes),
        )
        return get_stroke(con, cur.lastrowid)


@router.patch("/api/strokes/{sid}")
def patch_stroke(sid: int, body: StrokePatch):
    f = body.model_dump(exclude_unset=True)  # keys are StrokePatch's fields only
    with db.session() as con:
        get_stroke(con, sid)
        if f:
            con.execute(f"UPDATE strokes SET {', '.join(f'{k} = ?' for k in f)} WHERE id = ?", (*f.values(), sid))
        return get_stroke(con, sid)


@router.delete("/api/strokes/{sid}", status_code=204)
def delete_stroke(sid: int):
    with db.session() as con:
        get_stroke(con, sid)
        con.execute("DELETE FROM strokes WHERE id = ?", (sid,))
    return Response(status_code=204)
