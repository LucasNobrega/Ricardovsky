-- Court geometry (TLD-0014): the court found in each camera shot of a video, and the owner's corrections.
-- jobs is rebuilt once more for its CHECK (the court step); nothing references it, so no other row is touched.

CREATE TABLE court_shots (
    id          INTEGER PRIMARY KEY,
    video_id    INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    start_frame INTEGER NOT NULL CONSTRAINT start_not_negative CHECK (start_frame >= 0),
    end_frame   INTEGER NOT NULL,                                      -- exclusive
    auto        TEXT CONSTRAINT auto_is_json CHECK (json_valid(auto)), -- the court step's 14 [x, y] (source pixels); NULL: none found
    keypoints   TEXT CONSTRAINT keypoints_is_json CHECK (json_valid(keypoints)), -- the court shown and used; NULL: no court
    pinned      TEXT NOT NULL DEFAULT '[]' CONSTRAINT pinned_is_json CHECK (json_valid(pinned)), -- keypoints the owner placed
    score       REAL NOT NULL,                                         -- auto fit: share of its lines on line pixels
    edited      INTEGER NOT NULL DEFAULT 0 CONSTRAINT edited_is_bool CHECK (edited IN (0, 1)), -- a re-run keeps edited shots
    CONSTRAINT end_after_start CHECK (start_frame < end_frame),
    CONSTRAINT one_shot_per_start UNIQUE (video_id, start_frame)
) STRICT;

CREATE TABLE jobs_v5 (
    id          INTEGER PRIMARY KEY,
    video_id    INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    step        TEXT NOT NULL CONSTRAINT unknown_step CHECK (step IN ('pose', 'strokes', 'court')),
    status      TEXT NOT NULL DEFAULT 'queued' CONSTRAINT unknown_status CHECK (status IN (
                    'queued', 'running', 'cancelling', 'done', 'failed', 'cancelled')),
    progress    REAL NOT NULL DEFAULT 0 CONSTRAINT progress_is_fraction CHECK (progress BETWEEN 0 AND 1),
    message     TEXT,                                                  -- summary when done, error when failed
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    started_at  TEXT,                                                  -- NULL: not claimed by the worker yet
    finished_at TEXT                                                   -- NULL: still queued, running or cancelling
) STRICT;

INSERT INTO jobs_v5 (id, video_id, step, status, progress, message, created_at, started_at, finished_at)
    SELECT id, video_id, step, status, progress, message, created_at, started_at, finished_at FROM jobs;
DROP TABLE jobs;
ALTER TABLE jobs_v5 RENAME TO jobs;
CREATE UNIQUE INDEX one_active_job ON jobs (video_id, step) WHERE status IN ('queued', 'running', 'cancelling');
