-- The camera's view of the court (#69 follow-up): set by the owner in Details, so the stroke model can be scored on a
-- view it never trained on (make train-strokes --test-camera). behind: high behind the baseline (broadcast); court: at
-- court level, behind or in front; side: from the side. NULL: not set.

ALTER TABLE videos ADD COLUMN camera TEXT CONSTRAINT camera_is_known CHECK (camera IN ('behind', 'court', 'side'));
