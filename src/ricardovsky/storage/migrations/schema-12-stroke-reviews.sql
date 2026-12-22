-- Schema version 12 (TLD-0039): the owner's answers in the stroke review queue. An answer belongs to a moment in the
-- video, not to a stroke set, so a later check does not ask again.
CREATE TABLE stroke_reviews (
    id         INTEGER PRIMARY KEY,
    video_id   INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    kind       TEXT NOT NULL CONSTRAINT unknown_kind CHECK (kind IN ('extra', 'missed', 'type', 'timing')),
    start_s    REAL NOT NULL,                                          -- the moment asked about
    end_s      REAL NOT NULL,
    before     TEXT CONSTRAINT before_is_json CHECK (json_valid(before)), -- the label's row before the answer; NULL: there was none
    after      TEXT CONSTRAINT after_is_json CHECK (json_valid(after)),   -- and after it; NULL: not a stroke
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    CONSTRAINT end_after_start CHECK (start_s < end_s)
) STRICT;
CREATE INDEX stroke_reviews_video ON stroke_reviews (video_id);
