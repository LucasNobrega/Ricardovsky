-- Training data (TLD-0026): one row per labelled frame of a task, its objects as JSON, read and written whole.
-- objects: [{"box": [x0, y0, x1, y1], "points": [[x, y, v] | null, ...]}] in source pixels; v 2 seen, 1 hidden but
-- placed; null: not placed. [] with done: nothing to label in the frame. The task is checked by the API against
-- domain/labelling.TASKS, so a new task needs no table rebuild.

CREATE TABLE labels (
    id         INTEGER PRIMARY KEY,
    task       TEXT NOT NULL,
    video_id   INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    frame      INTEGER NOT NULL CONSTRAINT frame_not_negative CHECK (frame >= 0),
    status     TEXT NOT NULL CONSTRAINT unknown_status CHECK (status IN ('done', 'skipped')),
    objects    TEXT NOT NULL DEFAULT '[]' CONSTRAINT objects_is_json CHECK (json_valid(objects)),
    source     TEXT NOT NULL CONSTRAINT unknown_source CHECK (source IN ('manual', 'guess')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE (task, video_id, frame)
) STRICT;
