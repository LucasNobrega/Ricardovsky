-- Schema version 3 (TLD-0010): stroke types for automatic classification. Adds forehand_slice, backhand_slice and
-- unknown; other becomes unknown. SQLite can't alter a CHECK, so the table is rebuilt (ids, rows and index kept).
-- Nothing references strokes, so dropping it deletes no other row; migrate() runs this in one transaction.

CREATE TABLE strokes_v3 (
    id         INTEGER PRIMARY KEY,
    video_id   INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    type       TEXT NOT NULL CONSTRAINT unknown_stroke_type CHECK (type IN (
                   'serve', 'forehand', 'backhand', 'forehand_slice', 'backhand_slice',
                   'forehand_volley', 'backhand_volley', 'overhead', 'unknown')),
    start_s    REAL NOT NULL,
    end_s      REAL NOT NULL,
    contact_s  REAL,                                                   -- NULL: contact not marked
    notes      TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    CONSTRAINT end_after_start CHECK (start_s < end_s),
    CONSTRAINT contact_inside_window CHECK (contact_s BETWEEN start_s AND end_s)
) STRICT;

INSERT INTO strokes_v3 (id, video_id, type, start_s, end_s, contact_s, notes, created_at)
    SELECT id, video_id, iif(type = 'other', 'unknown', type), start_s, end_s, contact_s, notes, created_at FROM strokes;
DROP TABLE strokes;
ALTER TABLE strokes_v3 RENAME TO strokes;
CREATE INDEX strokes_video_start ON strokes (video_id, start_s);
