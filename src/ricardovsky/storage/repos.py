"""The SQL, one repository per table group, all over one connection (one Database.session()). Rows come back as
dicts with their JSON columns parsed; a missing row raises NotFound."""
import json
import sqlite3

from ricardovsky.domain.errors import Conflict, NotFound

NOW = "strftime('%Y-%m-%dT%H:%M:%SZ', 'now')"
# step -> its name on the page, and the steps that read its result (TLD-0043)
READ_BY = {"pose": ("Body pose", ("objects", "strokes")), "objects": ("Ball and racket", ("strokes",))}


class Repo:
    def __init__(self, con):
        self.con = con

    def one(self, what, query, *args):
        row = self.con.execute(query, args).fetchone()
        if row is None:
            raise NotFound(f"{what} not found")
        return row


class VideoRepo(Repo):
    """videos and players (TLD-0002)."""

    SQL = """SELECT v.id, v.filename, p.name AS player, p.hand, v.played_on, v.tournament, v.camera, v.player_person, v.viewpoint, v.recording, v.slowdown,
        v.fps, v.duration_s, v.width, v.height, v.picks,
        EXISTS (SELECT 1 FROM court_shots c WHERE c.video_id = v.id) AS has_court,
        b.id AS best_set_id, (SELECT count(*) FROM strokes s WHERE s.set_id = b.id) AS stroke_count  -- the best set's (TLD-0012)
        FROM videos v LEFT JOIN players p ON p.id = v.player_id
        LEFT JOIN stroke_sets b ON b.video_id = v.id AND b.is_best"""

    @staticmethod
    def row(r):
        return {**dict(r), "has_court": bool(r["has_court"]), "picks": json.loads(r["picks"]) if r["picks"] else {"near": [], "far": []}}

    def get(self, vid):
        return self.row(self.one(f"video {vid}", self.SQL + " WHERE v.id = ?", vid))

    def all(self):
        return [self.row(r) for r in self.con.execute(self.SQL + " ORDER BY v.filename")]

    def set_picks(self, vid, picks):
        """picks: {"near": [[frame, x, y], ...], "far": [...]}; none at all is stored as NULL."""
        self.con.execute("UPDATE videos SET picks = ? WHERE id = ?", (json.dumps(picks) if any(picks.values()) else None, vid))

    def picks_of(self, filename):
        r = self.con.execute("SELECT picks FROM videos WHERE filename = ?", (filename,)).fetchone()
        return json.loads(r[0]) if r and r[0] else {"near": [], "far": []}

    def filenames(self):
        return {r[0] for r in self.con.execute("SELECT filename FROM videos")}

    def add(self, filename, meta):
        """The video's id; a filename already known keeps its row. meta: (fps, duration_s, width, height)."""
        self.con.execute("INSERT INTO videos (filename, fps, duration_s, width, height) VALUES (?, ?, ?, ?, ?)"
                         " ON CONFLICT (filename) DO NOTHING", (filename, *meta))
        return self.con.execute("SELECT id FROM videos WHERE filename = ?", (filename,)).fetchone()[0]

    def set_meta(self, vid, meta):
        """meta: (fps, duration_s, width, height), read again from a file that changed."""
        self.con.execute("UPDATE videos SET fps = ?, duration_s = ?, width = ?, height = ? WHERE id = ?", (*meta, vid))

    def player_id(self, vid):
        return self.one(f"video {vid}", "SELECT player_id FROM videos WHERE id = ?", vid)[0]

    def player(self, name):
        """The id of the player of that name, created if new."""
        self.con.execute("INSERT INTO players (name) VALUES (?) ON CONFLICT (name) DO NOTHING", (name,))
        return self.con.execute("SELECT id FROM players WHERE name = ?", (name,)).fetchone()[0]

    def set_hand(self, pid, hand):
        self.con.execute("UPDATE players SET hand = ? WHERE id = ?", (hand, pid))

    COLUMNS = ("played_on", "tournament", "camera", "player_person", "player_id", "viewpoint", "recording", "slowdown")

    def update(self, vid, cols):
        assert set(cols) <= set(self.COLUMNS), cols  # column names come from the fixed tuple
        self.con.execute(f"UPDATE videos SET {', '.join(f'{k} = ?' for k in cols)} WHERE id = ?", (*cols.values(), vid))

    def recordings(self):
        """Metadata for split planning without opening footage or reading labels."""
        return {name: {"duration_s": duration, "player_id": player}
                for name, duration, player in self.con.execute("SELECT filename, duration_s, player_id FROM videos ORDER BY filename")}

    def viewpoints(self):
        columns = {r[1] for r in self.con.execute("PRAGMA table_info(videos)")}
        if "viewpoint" not in columns:
            return {}
        return dict(self.con.execute("SELECT filename, viewpoint FROM videos").fetchall())

    def cameras(self):
        """{filename: camera or None}, empty before schema 9. Use the caller's read-only session."""
        if self.con.execute("PRAGMA user_version").fetchone()[0] < 9:
            return {}
        return dict(self.con.execute("SELECT filename, camera FROM videos").fetchall())

    def by_filename(self, filename):
        """(id, the player's hand or None) of the video with that file, for the worker."""
        return tuple(self.one(filename, "SELECT v.id, p.hand FROM videos v LEFT JOIN players p ON p.id = v.player_id"
                                        " WHERE v.filename = ?", filename))


class StrokeRepo(Repo):
    """stroke_sets and their strokes (TLD-0002, 0004, 0012)."""

    STROKE_SQL = "SELECT id, type, start_s, end_s, contact_s, notes FROM strokes"
    SET_SQL = """SELECT id, video_id, name, source, params, is_best, created_at,
        (SELECT count(*) FROM strokes s WHERE s.set_id = stroke_sets.id) AS stroke_count FROM stroke_sets"""
    NO_BEST = "NOT EXISTS (SELECT 1 FROM stroke_sets WHERE video_id = ? AND is_best)"  # a video's first manual set is its best
    FIELDS = ("type", "start_s", "end_s", "contact_s", "notes")

    @staticmethod
    def as_set(row):
        return {**dict(row), "is_best": bool(row["is_best"]), "params": row["params"] and json.loads(row["params"])}

    def get_set(self, set_id):
        return self.as_set(self.one(f"stroke set {set_id}", self.SET_SQL + " WHERE id = ?", set_id))

    def sets(self, vid):
        return [self.as_set(r) for r in self.con.execute(self.SET_SQL + " WHERE video_id = ? ORDER BY id DESC", (vid,))]

    def add_manual_set(self, vid, name):
        """A manual set, the video's best if it has none yet."""
        return self.con.execute(f"INSERT INTO stroke_sets (video_id, name, source, is_best) VALUES (?, ?, 'manual', {self.NO_BEST})"
                                " RETURNING id", (vid, name, vid)).fetchone()[0]

    def add_auto_set(self, vid, name, params, strokes):
        """An automatic run's set (never the best) and its strokes [{type, start_s, contact_s, end_s, score}]."""
        set_id = self.con.execute("INSERT INTO stroke_sets (video_id, name, source, params) VALUES (?, ?, 'auto', ?) RETURNING id",
                                  (vid, name, json.dumps(params))).fetchone()[0]
        self.con.executemany("INSERT INTO strokes (set_id, type, start_s, contact_s, end_s, score) VALUES (?, ?, ?, ?, ?, ?)",
                             [(set_id, s["type"], s["start_s"], s["contact_s"], s["end_s"], s["score"]) for s in strokes])
        return set_id

    def copy_strokes(self, to_set, from_set):
        # Snapshot the source before it can be renamed or deleted. Further copies inherit the same lineage.
        self.con.execute("""UPDATE stroke_sets SET origin = (
            SELECT CASE WHEN source = 'auto' THEN json_object('set_id', id, 'params', json(params)) ELSE origin END
            FROM stroke_sets WHERE id = ?) WHERE id = ?""", (from_set, to_set))
        self.con.execute("""INSERT INTO strokes (set_id, type, start_s, end_s, contact_s, notes, origin)
            SELECT ?, type, start_s, end_s, contact_s, notes,
                   coalesce(origin, CASE WHEN score IS NOT NULL OR
                       (SELECT source FROM stroke_sets WHERE id = ?) = 'auto' THEN
                       json_object('stroke_id', id, 'type', type, 'start_s', start_s, 'end_s', end_s,
                                   'contact_s', contact_s, 'score', score) END)
            FROM strokes WHERE set_id = ?""", (to_set, from_set, from_set))

    def snapshot(self, sid):
        row = self.one(f"stroke {sid}", """SELECT s.id, s.set_id, s.type, s.start_s, s.end_s, s.contact_s,
            s.score, s.origin, t.source, t.origin AS copied FROM strokes s JOIN stroke_sets t ON t.id=s.set_id
            WHERE s.id=?""", sid)
        value = {k: row[k] for k in ("type", "start_s", "end_s", "contact_s")}
        return row, value

    def feedback(self, row, before, after):
        if before == after or (row["source"] != "auto" and not row["copied"]):
            return
        origin = row["origin"]
        if before and row["source"] == "auto" and not origin:
            origin = json.dumps({**before, "stroke_id": row["id"], "score": row["score"]})
            if after:
                self.con.execute("UPDATE strokes SET origin=? WHERE id=?", (origin, row["id"]))
        action = "add" if before is None else "remove" if after is None else "edit"
        self.con.execute("""INSERT INTO stroke_feedback(set_id,stroke_id,action,origin,old_value,new_value)
                            VALUES(?,?,?,?,?,?)""", (row["set_id"], row["id"], action, origin,
                                                    before and json.dumps(before), after and json.dumps(after)))

    def corrections(self, names):
        """Edit actions in the selected manual set per training video. Labels remain the source of truth."""
        return self.con.execute(f"""
            SELECT v.filename, f.action, json_extract(f.old_value,'$.type') AS original,
                   json_extract(f.new_value,'$.type') AS revised, count(*) AS n
            FROM videos v JOIN stroke_feedback f ON f.set_id = {self.MANUAL}
            WHERE v.filename IN (SELECT value FROM json_each(?))
            GROUP BY v.id, f.action, original, revised ORDER BY n DESC""", (json.dumps(list(names)),))

    def clear_best(self, vid):
        self.con.execute("UPDATE stroke_sets SET is_best = 0 WHERE video_id = ? AND is_best", (vid,))

    def update_set(self, set_id, fields):
        assert set(fields) <= {"name", "is_best"}, fields
        if fields:
            self.con.execute(f"UPDATE stroke_sets SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?",
                             (*fields.values(), set_id))

    def delete_set(self, set_id):
        self.con.execute("DELETE FROM stroke_sets WHERE id = ?", (set_id,))  # its strokes: ON DELETE CASCADE

    def of_video(self, vid):
        """Every stroke of the video, in any set: [{start_s, end_s, contact_s}]."""
        return [dict(r) for r in self.con.execute("""SELECT s.start_s, s.end_s, s.contact_s FROM strokes s
            JOIN stroke_sets t ON t.id = s.set_id WHERE t.video_id = ?""", (vid,))]

    # A best automatic set never becomes training truth. Match labelled() even for empty manual sets.
    MANUAL = """(SELECT id FROM stroke_sets s WHERE s.video_id = v.id AND s.source = 'manual'
                 ORDER BY s.is_best DESC, s.id DESC LIMIT 1)"""

    def inventory(self, names):
        """Aggregate at the database boundary. Only the allowed recordings participate in the joins."""
        allowed = json.dumps(list(names)) if names is not None else None
        return self.con.execute(f"""
            SELECT v.id, v.filename, v.duration_s, v.fps, v.camera, v.viewpoint, v.recording, v.slowdown, v.player_id, p.name AS player, p.hand, t.type,
                   count(t.id) AS n, count(t.contact_s) AS timed
            FROM videos v LEFT JOIN players p ON p.id = v.player_id
            LEFT JOIN strokes t ON t.set_id = {self.MANUAL}
            WHERE ? IS NULL OR v.filename IN (SELECT value FROM json_each(?))
            GROUP BY v.id, t.type ORDER BY v.filename""", (allowed, allowed))

    def labelled(self, names=None):
        """Each video with its truth, for scoring: the best set if it is manual, else the newest manual set; a video
        with explicit reviewed coverage can also be a negative example with zero labels (TLD-0037)."""
        out = []
        for v in self.con.execute(f"""SELECT v.filename, v.fps, p.hand, {self.MANUAL} AS truth
                FROM videos v LEFT JOIN players p ON p.id = v.player_id ORDER BY v.filename""").fetchall():
            if names is not None and v["filename"] not in names:
                continue
            labels = [dict(r) for r in self.con.execute("SELECT type, start_s, contact_s, end_s FROM strokes WHERE set_id = ? ORDER BY start_s, id",
                                                        (v["truth"],))]
            if labels or names is not None:
                out.append({"filename": v["filename"], "fps": v["fps"], "hand": v["hand"], "labels": labels})
        return out

    def get(self, sid):
        return dict(self.one(f"stroke {sid}", self.STROKE_SQL + " WHERE id = ?", sid))

    def strokes(self, set_id):
        return [dict(r) for r in self.con.execute(self.STROKE_SQL + " WHERE set_id = ? ORDER BY start_s", (set_id,))]

    def add(self, set_id, fields):
        sid = self.con.execute("INSERT INTO strokes (set_id, type, start_s, end_s, contact_s, notes) VALUES (?, ?, ?, ?, ?, ?)",
                                (set_id, *(fields.get(k) for k in self.FIELDS))).lastrowid

        row, after = self.snapshot(sid)
        self.feedback(row, None, after)
        return sid

    def update(self, sid, fields):
        assert set(fields) <= set(self.FIELDS), fields
        if fields:
            row, before = self.snapshot(sid)
            self.con.execute(f"UPDATE strokes SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?", (*fields.values(), sid))

            self.feedback(row, before, self.snapshot(sid)[1])

    def delete(self, sid):
        row, before = self.snapshot(sid)
        self.feedback(row, before, None)
        self.con.execute("DELETE FROM strokes WHERE id = ?", (sid,))


class ReviewRepo(Repo):
    """stroke_reviews (TLD-0039): the answers, and the two stroke sets they compare."""

    def videos(self):
        """Each video with labels and a held-out check: truth and checked are their sets (the labels as in labelled())."""
        return [dict(r) for r in self.con.execute(f"""
            SELECT v.id, v.filename, c.id AS checked, c.created_at AS checked_at, {StrokeRepo.MANUAL} AS truth,
                json_extract(c.params, '$.untracked') AS untracked
            FROM videos v JOIN stroke_sets c ON c.id = (SELECT max(id) FROM stroke_sets
                WHERE video_id = v.id AND source = 'auto' AND json_extract(params, '$.check'))
            WHERE truth IS NOT NULL ORDER BY v.filename""")]

    def strokes(self, set_id):
        return [dict(r) for r in self.con.execute(
            "SELECT id, type, start_s, contact_s, end_s, score FROM strokes WHERE set_id = ? ORDER BY start_s, id", (set_id,))]

    def row(self, sid):
        """The stroke's whole row, or None: what undo puts back."""
        r = self.con.execute("SELECT * FROM strokes WHERE id = ?", (sid,)).fetchone()
        return r and dict(r)

    def restore(self, row):
        """A deleted stroke back under its own id."""
        self.con.execute(f"INSERT INTO strokes ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))

    @staticmethod
    def as_answer(r):
        return {**dict(r), **{k: r[k] and json.loads(r[k]) for k in ("before", "after")}}

    def answers(self, vid):
        return [self.as_answer(r) for r in self.con.execute("SELECT * FROM stroke_reviews WHERE video_id = ?", (vid,))]

    def get(self, rid):
        return self.as_answer(self.one(f"answer {rid}", "SELECT * FROM stroke_reviews WHERE id = ?", rid))

    def add(self, vid, kind, moment, before, after):
        return self.con.execute("INSERT INTO stroke_reviews (video_id, kind, start_s, end_s, before, after) VALUES (?, ?, ?, ?, ?, ?)",
                                (vid, kind, moment["start_s"], moment["end_s"],
                                 before and json.dumps(before), after and json.dumps(after))).lastrowid

    def delete(self, rid):
        self.con.execute("DELETE FROM stroke_reviews WHERE id = ?", (rid,))


class CourtRepo(Repo):
    """court_shots (TLD-0014): the court found in each camera shot, and the owner's edits."""

    SQL = """SELECT s.id, s.start_frame, s.end_frame, s.auto, s.keypoints, s.pinned, s.score, s.edited, v.width, v.height
        FROM court_shots s JOIN videos v ON v.id = s.video_id"""

    @staticmethod
    def as_shot(row):
        return {**dict(row), **{k: row[k] and json.loads(row[k]) for k in ("auto", "keypoints", "pinned")},
                "edited": bool(row["edited"])}

    def get(self, sid):
        return self.as_shot(self.one(f"court shot {sid}", self.SQL + " WHERE s.id = ?", sid))

    def shots(self, vid):
        return [self.as_shot(r) for r in self.con.execute(self.SQL + " WHERE s.video_id = ? ORDER BY s.start_frame", (vid,))]

    def shots_of(self, filename):
        """[(start_frame, end_frame, keypoints or None)] of the video with that file, in frame order."""
        return [(s, e, kp and json.loads(kp)) for s, e, kp in self.con.execute(
            "SELECT start_frame, end_frame, keypoints FROM court_shots s JOIN videos v ON v.id = s.video_id"
            " WHERE v.filename = ? ORDER BY start_frame", (filename,))]

    def edit(self, sid, keypoints, pinned):
        self.con.execute("UPDATE court_shots SET keypoints = ?, pinned = ?, edited = 1 WHERE id = ?",
                         (keypoints and json.dumps(keypoints), json.dumps(pinned), sid))

    def reset(self, sid):
        self.con.execute("UPDATE court_shots SET keypoints = auto, pinned = '[]', edited = 0 WHERE id = ?", (sid,))

    def replace_auto(self, vid, shots):
        """The court step's shots [{start, end, keypoints, score}] in place of the ones never edited; a new shot that
        overlaps an edited one is dropped. The number of edited shots kept."""
        self.con.execute("DELETE FROM court_shots WHERE video_id = ? AND NOT edited", (vid,))
        kept = self.con.execute("SELECT start_frame, end_frame FROM court_shots WHERE video_id = ?", (vid,)).fetchall()
        # same video, same settings: the same shots, so an edited shot stands where its new twin would.
        # ponytail: after an engine change a new shot overlapping an edited one is dropped, leaving frames with no
        # shot (no court, no Place court); split the new shot around the edited one if that ever matters
        new = [s for s in shots if not any(s["start"] < e and b < s["end"] for b, e in kept)]
        self.con.executemany("INSERT INTO court_shots (video_id, start_frame, end_frame, auto, keypoints, score)"
                             " VALUES (?, ?, ?, ?, ?, ?)",
                             [(vid, s["start"], s["end"], s["keypoints"] and json.dumps(s["keypoints"]),
                               s["keypoints"] and json.dumps(s["keypoints"]), s["score"]) for s in new])
        return len(kept)


class JobRepo(Repo):
    """jobs (TLD-0007): the API queues and cancels, the worker claims, reports and finishes."""

    SQL = "SELECT id, video_id, step, status, progress, message, created_at, started_at, finished_at FROM jobs"

    def get(self, jid):
        return dict(self.one(f"job {jid}", self.SQL + " WHERE id = ?", jid))

    def add(self, vid, step):
        try:
            return self.con.execute("INSERT INTO jobs (video_id, step) VALUES (?, ?)", (vid, step)).lastrowid
        except sqlite3.IntegrityError as e:
            if "UNIQUE" not in str(e):  # unknown_step -> 422 by the app's IntegrityError handler
                raise
            raise Conflict(f"one_active_job: {step} is already queued or running for this video") from None

    def latest(self, vid):
        """The latest job of each step: {step: job}."""
        rows = self.con.execute(self.SQL + " WHERE id IN (SELECT max(id) FROM jobs WHERE video_id = ? GROUP BY step)", (vid,))
        return {r["step"]: dict(r) for r in rows}

    def active(self):
        """Every job queued or running, in the order the worker takes them, with its video's name and length."""
        return [dict(r) for r in self.con.execute("""SELECT j.id, j.video_id, j.step, j.status, j.progress, v.filename, v.duration_s
            FROM jobs j JOIN videos v ON v.id = j.video_id WHERE j.status IN ('queued', 'running', 'cancelling') ORDER BY j.id""")]

    def pace(self):
        """{step: seconds of work per second of video}, over the last 10 finished runs of each step."""
        return dict(self.con.execute("""SELECT step, sum(wall) / sum(duration_s) FROM (
                SELECT j.step, v.duration_s, (julianday(j.finished_at) - julianday(j.started_at)) * 86400 AS wall,
                    row_number() OVER (PARTITION BY j.step ORDER BY j.id DESC) AS n
                FROM jobs j JOIN videos v ON v.id = j.video_id WHERE j.status = 'done' AND j.started_at IS NOT NULL)
            WHERE n <= 10 GROUP BY step""").fetchall())

    def cancel_queued(self):
        """Every queued job, cancelled; how many."""
        return self.con.execute(f"UPDATE jobs SET status = 'cancelled', finished_at = {NOW} WHERE status = 'queued'").rowcount

    def stop_readers(self, jid):
        """A job that ended without a result: the steps queued after it that read that result are cancelled, or they
        would run on the file of an earlier run (TLD-0043)."""
        job = self.get(jid)
        if job["status"] in ("failed", "cancelled") and job["step"] in READ_BY:
            name, readers = READ_BY[job["step"]]
            why = f"{name} {'failed' if job['status'] == 'failed' else 'was cancelled'}"
            self.con.execute(f"UPDATE jobs SET status = 'cancelled', message = ?, finished_at = {NOW} WHERE video_id = ?"
                             f" AND id > ? AND status = 'queued' AND step IN ({', '.join('?' * len(readers))})",
                             (why, job["video_id"], jid, *readers))

    def cancel(self, jid):
        """queued -> cancelled at once; running -> cancelling (the worker stops it). False if it had already ended."""
        done = bool(self.con.execute(
            "UPDATE jobs SET status = iif(status = 'queued', 'cancelled', 'cancelling'),"
            f" finished_at = iif(status = 'queued', {NOW}, NULL)"
            " WHERE id = ? AND status IN ('queued', 'running', 'cancelling')", (jid,)).rowcount)
        if done:
            self.stop_readers(jid)
        return done

    def running(self):
        """How many jobs a worker is running now."""
        return self.con.execute("SELECT count(*) FROM jobs WHERE status IN ('running', 'cancelling')").fetchone()[0]

    def recover(self):
        """Jobs a dead worker left behind."""
        left = self.con.execute("SELECT id FROM jobs WHERE status IN ('running', 'cancelling')").fetchall()
        self.con.execute(f"UPDATE jobs SET status = 'failed', message = 'worker restarted', finished_at = {NOW} WHERE status = 'running'")
        self.con.execute(f"UPDATE jobs SET status = 'cancelled', finished_at = {NOW} WHERE status = 'cancelling'")
        for (jid,) in left:
            self.stop_readers(jid)

    def claim(self):
        """The oldest queued job, now running ({id, step, filename}); None when the queue is empty. One statement, so atomic."""
        row = self.con.execute(f"""UPDATE jobs SET status = 'running', progress = 0, started_at = {NOW}
            WHERE id = (SELECT id FROM jobs WHERE status = 'queued' ORDER BY id LIMIT 1)
            RETURNING id, step, (SELECT filename FROM videos WHERE videos.id = jobs.video_id) AS filename""").fetchall()
        return dict(row[0]) if row else None

    def progress(self, jid, fraction):
        """False when the job is no longer running (cancelled)."""
        return bool(self.con.execute("UPDATE jobs SET progress = ? WHERE id = ? AND status = 'running' RETURNING id",
                                     (fraction, jid)).fetchall())

    def finish(self, jid, status, message):
        # cancelling too: a cancel that lands after the last progress write is too late, the result is in place
        self.con.execute(f"UPDATE jobs SET status = ?, message = ?, progress = iif(? = 'done', 1, progress), finished_at = {NOW}"
                         " WHERE id = ? AND status IN ('running', 'cancelling')", (status, message, status, jid))
        self.stop_readers(jid)

    def cancelled(self, jid):
        self.con.execute(f"UPDATE jobs SET status = 'cancelled', finished_at = {NOW} WHERE id = ? AND status = 'cancelling'", (jid,))
        self.stop_readers(jid)


class LabelRepo(Repo):
    """labels (TLD-0026): one row per labelled frame of a task."""

    SQL = "SELECT video_id, frame, status, objects, source, updated_at FROM labels"

    @staticmethod
    def as_label(row):
        return {**dict(row), "objects": json.loads(row["objects"])}

    def get(self, task, vid, frame):
        """The frame's label, or None."""
        row = self.con.execute(self.SQL + " WHERE task = ? AND video_id = ? AND frame = ?", (task, vid, frame)).fetchone()
        return row and self.as_label(row)

    def put(self, task, vid, frame, status, objects, source):
        """The frame's label, replacing the one there was: a frame is written whole."""
        self.con.execute(f"""INSERT INTO labels (task, video_id, frame, status, objects, source) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (task, video_id, frame) DO UPDATE SET status = excluded.status, objects = excluded.objects,
            source = excluded.source, updated_at = {NOW}""", (task, vid, frame, status, json.dumps(objects), source))

    def timeline(self, task, vid):
        return dict(self.con.execute("""
            SELECT frame, CASE WHEN status = 'skipped' THEN 'skipped'
                WHEN objects = '[]' THEN 'empty' ELSE 'labelled' END
            FROM labels WHERE task = ? AND video_id = ?""", (task, vid)))

    def frames(self, task, vid):
        """{frame: status} of the video's labelled and skipped frames."""
        return dict(self.con.execute("SELECT frame, status FROM labels WHERE task = ? AND video_id = ?", (task, vid)).fetchall())

    def done(self, task):
        """Every done frame of the task, for the export (TLD-0027): [{filename, frame, objects}]."""
        return [{**dict(r), "objects": json.loads(r["objects"])} for r in self.con.execute(
            """SELECT v.filename, l.frame, l.objects FROM labels l JOIN videos v ON v.id = l.video_id
            WHERE l.task = ? AND l.status = 'done' ORDER BY v.filename, l.frame""", (task,))]

    def stats(self, task):
        """Per video with labels: frames done (with objects, and empty), skipped, and the objects."""
        return [dict(r) for r in self.con.execute("""SELECT video_id, sum(status = 'done' AND objects != '[]') AS done,
            sum(status = 'done' AND objects = '[]') AS empty, sum(status = 'skipped') AS skipped,
            sum(json_array_length(objects)) AS objects FROM labels WHERE task = ? GROUP BY video_id""", (task,))]


class Repos:
    """The repositories of one session, sharing its connection and its transaction."""

    def __init__(self, con):
        self.videos, self.strokes, self.court, self.jobs = VideoRepo(con), StrokeRepo(con), CourtRepo(con), JobRepo(con)
        self.labels, self.reviews = LabelRepo(con), ReviewRepo(con)
