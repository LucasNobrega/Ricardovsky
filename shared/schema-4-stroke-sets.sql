-- Schema version 4 (TLD-0012): stroke sets. A video has many stroke sets (the owner's labels, each automatic run);
-- a stroke belongs to one set. No row is lost: each video's strokes move, ids and all, into a 'Manual' set marked best.
-- SQLite can't alter a foreign key or a CHECK, so strokes and jobs are rebuilt. Nothing references either table,
-- so dropping the old ones deletes no other row; migrate() runs this in one transaction.

CREATE TABLE stroke_sets (
    id         INTEGER PRIMARY KEY,
    video_id   INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    name       TEXT NOT NULL CONSTRAINT name_not_blank CHECK (trim(name) <> ''),
    source     TEXT NOT NULL CONSTRAINT unknown_source CHECK (source IN ('manual', 'auto')),
    params     TEXT CONSTRAINT params_only_for_auto CHECK ((source = 'auto') = (params IS NOT NULL)),  -- JSON StrokeParams
    is_best    INTEGER NOT NULL DEFAULT 0 CONSTRAINT is_best_is_bool CHECK (is_best IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    CONSTRAINT one_name_per_video UNIQUE (video_id, name)
) STRICT;

-- At most one best set per video (zero after the best is deleted, until the owner picks another).
CREATE UNIQUE INDEX one_best_set ON stroke_sets (video_id) WHERE is_best;

INSERT INTO stroke_sets (video_id, name, source, is_best) SELECT DISTINCT video_id, 'Manual', 'manual', 1 FROM strokes;

CREATE TABLE strokes_v4 (
    id         INTEGER PRIMARY KEY,
    set_id     INTEGER NOT NULL REFERENCES stroke_sets (id) ON DELETE CASCADE,
    type       TEXT NOT NULL CONSTRAINT unknown_stroke_type CHECK (type IN (
                   'serve', 'forehand', 'backhand', 'forehand_slice', 'backhand_slice',
                   'forehand_volley', 'backhand_volley', 'overhead', 'unknown')),
    start_s    REAL NOT NULL,
    end_s      REAL NOT NULL,
    contact_s  REAL,                                                   -- NULL: contact not marked
    score      REAL,                                                   -- auto runs: wrist speed at contact (torso lengths/s); NULL by hand
    notes      TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    CONSTRAINT end_after_start CHECK (start_s < end_s),
    CONSTRAINT contact_inside_window CHECK (contact_s BETWEEN start_s AND end_s)
) STRICT;

INSERT INTO strokes_v4 (id, set_id, type, start_s, end_s, contact_s, notes, created_at)
    SELECT s.id, ss.id, s.type, s.start_s, s.end_s, s.contact_s, s.notes, s.created_at
    FROM strokes s JOIN stroke_sets ss ON ss.video_id = s.video_id;  -- one Manual set per video: one row out per row in
DROP TABLE strokes;
ALTER TABLE strokes_v4 RENAME TO strokes;
CREATE INDEX strokes_set_start ON strokes (set_id, start_s);

CREATE TABLE jobs_v4 (
    id          INTEGER PRIMARY KEY,
    video_id    INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    step        TEXT NOT NULL CONSTRAINT unknown_step CHECK (step IN ('pose', 'strokes')),
    status      TEXT NOT NULL DEFAULT 'queued' CONSTRAINT unknown_status CHECK (status IN (
                    'queued', 'running', 'cancelling', 'done', 'failed', 'cancelled')),
    progress    REAL NOT NULL DEFAULT 0 CONSTRAINT progress_is_fraction CHECK (progress BETWEEN 0 AND 1),
    message     TEXT,                                                  -- summary when done, error when failed
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    started_at  TEXT,                                                  -- NULL: not claimed by the worker yet
    finished_at TEXT                                                   -- NULL: still queued, running or cancelling
) STRICT;

INSERT INTO jobs_v4 (id, video_id, step, status, progress, message, created_at, started_at, finished_at)
    SELECT id, video_id, step, status, progress, message, created_at, started_at, finished_at FROM jobs;
DROP TABLE jobs;
ALTER TABLE jobs_v4 RENAME TO jobs;
CREATE UNIQUE INDEX one_active_job ON jobs (video_id, step) WHERE status IN ('queued', 'running', 'cancelling');
