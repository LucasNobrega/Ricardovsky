-- Ball and racket (TLD-0011): the objects step. jobs is rebuilt for its CHECK; nothing references it.

CREATE TABLE jobs_v6 (
    id          INTEGER PRIMARY KEY,
    video_id    INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    step        TEXT NOT NULL CONSTRAINT unknown_step CHECK (step IN ('pose', 'strokes', 'court', 'objects')),
    status      TEXT NOT NULL DEFAULT 'queued' CONSTRAINT unknown_status CHECK (status IN (
                    'queued', 'running', 'cancelling', 'done', 'failed', 'cancelled')),
    progress    REAL NOT NULL DEFAULT 0 CONSTRAINT progress_is_fraction CHECK (progress BETWEEN 0 AND 1),
    message     TEXT,                                                  -- summary when done, error when failed
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    started_at  TEXT,                                                  -- NULL: not claimed by the worker yet
    finished_at TEXT                                                   -- NULL: still queued, running or cancelling
) STRICT;

INSERT INTO jobs_v6 (id, video_id, step, status, progress, message, created_at, started_at, finished_at)
    SELECT id, video_id, step, status, progress, message, created_at, started_at, finished_at FROM jobs;
DROP TABLE jobs;
ALTER TABLE jobs_v6 RENAME TO jobs;
CREATE UNIQUE INDEX one_active_job ON jobs (video_id, step) WHERE status IN ('queued', 'running', 'cancelling');
