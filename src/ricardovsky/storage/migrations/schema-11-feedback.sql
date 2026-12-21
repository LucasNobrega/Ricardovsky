-- Camera position and the player's orientation are independent, especially in compilations.
ALTER TABLE videos ADD COLUMN viewpoint TEXT CHECK (viewpoint IN ('front','rear','side','mixed'));
ALTER TABLE videos ADD COLUMN recording TEXT CHECK (recording IN ('phone','broadcast','practice','compilation','other'));
ALTER TABLE videos ADD COLUMN slowdown REAL CHECK (slowdown >= 1 AND slowdown <= 1000);

-- Keep snapshots independent of the source set's lifetime. Deleting the edited set removes its history.
ALTER TABLE stroke_sets ADD COLUMN origin TEXT;
ALTER TABLE strokes ADD COLUMN origin TEXT;
CREATE TABLE stroke_feedback (
    id INTEGER PRIMARY KEY,
    set_id INTEGER NOT NULL REFERENCES stroke_sets(id) ON DELETE CASCADE,
    stroke_id INTEGER NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('add','edit','remove')),
    origin TEXT,
    old_value TEXT,
    new_value TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
) STRICT;
CREATE INDEX feedback_set ON stroke_feedback(set_id);
