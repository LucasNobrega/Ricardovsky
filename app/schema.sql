-- Schema version 1 (TLD-0002). Shipped steps are never edited: changes go in a new step in db.MIGRATIONS.
-- Named constraints so a violation reads e.g. "CHECK constraint failed: end_after_start".

CREATE TABLE players (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    hand TEXT CONSTRAINT hand_is_right_or_left CHECK (hand IN ('right', 'left'))  -- NULL: not known
) STRICT;

CREATE TABLE videos (
    id         INTEGER PRIMARY KEY,
    filename   TEXT NOT NULL UNIQUE,                                   -- relative to data/
    player_id  INTEGER REFERENCES players (id) ON DELETE RESTRICT,     -- NULL: not set yet
    played_on  TEXT CONSTRAINT played_on_is_iso_date CHECK (date(played_on) IS played_on),
    tournament TEXT,
    fps        REAL NOT NULL CONSTRAINT fps_positive CHECK (fps > 0),
    duration_s REAL NOT NULL CONSTRAINT duration_positive CHECK (duration_s > 0),
    width      INTEGER NOT NULL CONSTRAINT width_positive CHECK (width > 0),
    height     INTEGER NOT NULL CONSTRAINT height_positive CHECK (height > 0)
) STRICT;

CREATE TABLE strokes (
    id         INTEGER PRIMARY KEY,
    video_id   INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    type       TEXT NOT NULL CONSTRAINT unknown_stroke_type CHECK (type IN (
                   'serve', 'forehand', 'backhand', 'forehand_volley', 'backhand_volley', 'overhead', 'other')),
    start_s    REAL NOT NULL,
    end_s      REAL NOT NULL,
    contact_s  REAL,                                                   -- NULL: contact not marked
    notes      TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    CONSTRAINT end_after_start CHECK (start_s < end_s),
    CONSTRAINT contact_inside_window CHECK (contact_s BETWEEN start_s AND end_s)
) STRICT;

CREATE INDEX strokes_video_start ON strokes (video_id, start_s);
