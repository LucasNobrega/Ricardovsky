-- Which of the pose file's two people is the video's player (TLD-0035 step 2): 0 or 1, as in the pose file's "people";
-- the Strokes step then keeps only their strokes. NULL: not set, every near-half stroke is kept.

ALTER TABLE videos ADD COLUMN player_person INTEGER CONSTRAINT player_person_0_or_1 CHECK (player_person IN (0, 1));
