-- Picked players (#49, TLD-0023): where the owner clicked on the near and the far player, the pose step's seeds.
-- {"near": [[frame, x, y], ...], "far": [[frame, x, y], ...]} in source pixels; NULL: nobody picked.

ALTER TABLE videos ADD COLUMN picks TEXT CONSTRAINT picks_is_json CHECK (picks IS NULL OR json_valid(picks));
