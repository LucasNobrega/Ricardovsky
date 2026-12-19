"""/api/videos/{id}/stroke-sets, /api/stroke-sets/{id}[/strokes], /api/strokes/{id}: a video's stroke sets, each a
whole set of strokes, by hand or from an automatic run, and the strokes in them (TLD-0002, 0004, 0012)."""
import json

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict

from ricardovsky.api.videos import get_video
from ricardovsky.storage import db

STROKE_SQL = "SELECT id, type, start_s, end_s, contact_s, notes FROM strokes"
SET_SQL = """SELECT id, video_id, name, source, params, is_best, created_at,
    (SELECT count(*) FROM strokes s WHERE s.set_id = stroke_sets.id) AS stroke_count FROM stroke_sets"""
NO_BEST = "NOT EXISTS (SELECT 1 FROM stroke_sets WHERE video_id = ? AND is_best)"  # a video's first manual set is its best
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


class SetCreate(BaseModel):
    name: str
    copy_from: int | None = None  # a set of the same video whose strokes are copied in


class SetPatch(BaseModel):
    name: str | None = None
    is_best: bool | None = None


def get_stroke(con, sid):
    row = con.execute(STROKE_SQL + " WHERE id = ?", (sid,)).fetchone()
    if row is None:
        raise HTTPException(404, f"stroke {sid} not found")
    return dict(row)


def as_set(row):
    return {**dict(row), "is_best": bool(row["is_best"]), "params": row["params"] and json.loads(row["params"])}


def get_set(con, set_id):
    row = con.execute(SET_SQL + " WHERE id = ?", (set_id,)).fetchone()
    if row is None:
        raise HTTPException(404, f"stroke set {set_id} not found")
    return as_set(row)


@router.get("/api/videos/{vid}/stroke-sets")
def list_sets(vid: int):
    with db.session() as con:
        get_video(con, vid)
        return [as_set(r) for r in con.execute(SET_SQL + " WHERE video_id = ? ORDER BY id DESC", (vid,))]


@router.post("/api/videos/{vid}/stroke-sets", status_code=201)
def create_set(vid: int, body: SetCreate):
    with db.session() as con:
        get_video(con, vid)
        if body.copy_from is not None and get_set(con, body.copy_from)["video_id"] != vid:
            raise HTTPException(422, f"stroke set {body.copy_from} belongs to another video")
        set_id = con.execute(f"INSERT INTO stroke_sets (video_id, name, source, is_best) VALUES (?, ?, 'manual', {NO_BEST})"
                             " RETURNING id", (vid, body.name.strip(), vid)).fetchone()[0]
        if body.copy_from is not None:
            con.execute("INSERT INTO strokes (set_id, type, start_s, end_s, contact_s, notes)"
                        " SELECT ?, type, start_s, end_s, contact_s, notes FROM strokes WHERE set_id = ?", (set_id, body.copy_from))
        return get_set(con, set_id)


@router.patch("/api/stroke-sets/{set_id}")
def patch_set(set_id: int, body: SetPatch):
    f = body.model_dump(exclude_unset=True, exclude_none=True)  # keys are SetPatch's fields only
    with db.session() as con:  # one transaction: the old best is cleared and the new one set together
        vid = get_set(con, set_id)["video_id"]
        if "name" in f:
            f["name"] = f["name"].strip()
        if f.get("is_best"):
            con.execute("UPDATE stroke_sets SET is_best = 0 WHERE video_id = ? AND is_best", (vid,))
        if f:
            con.execute(f"UPDATE stroke_sets SET {', '.join(f'{k} = ?' for k in f)} WHERE id = ?", (*f.values(), set_id))
        return get_set(con, set_id)


@router.delete("/api/stroke-sets/{set_id}", status_code=204)
def delete_set(set_id: int):
    with db.session() as con:
        get_set(con, set_id)
        con.execute("DELETE FROM stroke_sets WHERE id = ?", (set_id,))  # its strokes: ON DELETE CASCADE
    return Response(status_code=204)


@router.get("/api/stroke-sets/{set_id}/strokes")
def list_strokes(set_id: int):
    with db.session() as con:
        get_set(con, set_id)
        return [dict(r) for r in con.execute(STROKE_SQL + " WHERE set_id = ? ORDER BY start_s", (set_id,))]


@router.post("/api/stroke-sets/{set_id}/strokes", status_code=201)
def create_stroke(set_id: int, body: Stroke):
    with db.session() as con:
        get_set(con, set_id)
        cur = con.execute(
            "INSERT INTO strokes (set_id, type, start_s, end_s, contact_s, notes) VALUES (?, ?, ?, ?, ?, ?)",
            (set_id, body.type, body.start_s, body.end_s, body.contact_s, body.notes),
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
