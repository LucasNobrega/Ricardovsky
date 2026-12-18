-- Schema version 2 (TLD-0007): pipeline runs. One row per run of a step on a video; old rows are the run history.
-- The worker (worker.py) claims queued rows, writes progress, and finishes them; the API creates and cancels them.

CREATE TABLE jobs (
    id          INTEGER PRIMARY KEY,
    video_id    INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    step        TEXT NOT NULL CONSTRAINT unknown_step CHECK (step IN ('pose')),
    status      TEXT NOT NULL DEFAULT 'queued' CONSTRAINT unknown_status CHECK (status IN (
                    'queued', 'running', 'cancelling', 'done', 'failed', 'cancelled')),
    progress    REAL NOT NULL DEFAULT 0 CONSTRAINT progress_is_fraction CHECK (progress BETWEEN 0 AND 1),
    message     TEXT,                                                  -- summary when done, error when failed
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    started_at  TEXT,                                                  -- NULL: not claimed by the worker yet
    finished_at TEXT                                                   -- NULL: still queued, running or cancelling
) STRICT;

-- At most one active run per video and step: a second Run while one is active fails here (API -> 409).
CREATE UNIQUE INDEX one_active_job ON jobs (video_id, step) WHERE status IN ('queued', 'running', 'cancelling');
