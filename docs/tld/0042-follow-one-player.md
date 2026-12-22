# TLD-0042: Follow one player, not the largest person of each frame

**Status:** Implemented · **Date:** 2026-12-23 · **PR:** [#152](https://github.com/LucasNobrega/Ricardovsky/pull/152)

## Goal
Without a pick, the `baseline` pipeline took the largest person of every frame. A coach who stands nearer the camera than the player is larger, so the pose jumped between the two ([#111](https://github.com/LucasNobrega/Ricardovsky/issues/111)). In one practice video this was 28 % of the frames.

## Design
All of it runs on the boxes the pose net already gives, before anything is saved. No new model, no extra time on the GPU.

- **Identity.** A box continues the person whose last box it overlaps most. A person not seen for `max_gap_s` is a new one.
- **First choice.** The largest person who moves. Size is multiplied by how much the width of the box changes in half a second: a player's arms and legs change it by 0.08 to 0.13 body heights, a standing coach by 0.03. Below 0.05 everyone counts as still and size decides, as in slow motion.
- **No later switch.** Someone who shares the picture with the player for longer than a cross-fade (twice `max_overlap_s`) is somebody else and is never taken for them. With the player hidden or gone, there is nobody.
- **A new shot** is people who were never in the picture together with the earlier ones, so it needs no cut detector. The choice is made again there. `min_height` now compares people within a shot only: a ball kid is left out, a shot filmed from farther away is not.
- **The far player** is still the largest person on the far half in each frame. Following was tried there and found the opponent less often.
- Picks are unchanged and still come first.
- `[pose] automatic = "frame"` brings back the largest person of each frame.

The rule is `HeightStitcher`'s, which the `motion` pipeline has had since [TLD-0019](0019-near-player-by-court.md), given identities it can work with.

## Results
Both rules on the same saved detections. The people in the picture were linked into tracks and named by eye. A wrong frame is one with a person chosen who is not the player.

| Video | Wrong frames, largest of each frame | Wrong frames, follow | Frames with the player |
|---|---|---|---|
| Fonseca, practice: a coach nearer the camera | 2,128 of 7,664, 73 switches | 0, no switch | 5,531 to 7,603 |
| Ferrer, US Open: people walk past the camera | 69 of 16,170 | 0 | 16,058 to 16,120 |
| Ruud, practice: two coaches | 76 of 6,365, 6 switches | 45, 2 switches | 6,098 to 6,129 |
| Goffin, practice: a man by the bench | 8 of 9,379 | 0 | unchanged |

Ferrer was measured after the rule and its numbers were set.

The other four videos with saved detections (Monfils, Moya, two of Robredo) keep the player in every frame that had one, and an end card of three thumbnails changes thumbnail 3 times instead of 26. In the Australian Open clip the rally shots are the same; shots of the crowd have no right answer.

The Murray forehand's third scene, named in the issue, is right under both rules (83 samples, checked against the saved picks): he is about 8 times larger than any spectator. The picks hold him through it too.

**The far half** (Ferrer, 691 samples, told apart by shirt colour): the largest person is the opponent in 46 and a guard in 529. Following gave 13 and 529, so it is not used there.

## Cost
- A coach who walks in within a second of the player leaving looks like a new shot, and is followed until the player is back (Ruud, 46 frames). Clothes would tell them apart.
- If a bystander is both larger and moves as much as the player, the whole shot is theirs, where the old rule came back whenever the player was larger. A pick fixes it.
- A shot shorter than `min_seed_s` (1 s) between two others can stay empty.

## Acceptance criteria
- [x] no frame on the coach in the practice video while the player is visible
- [x] nobody, rather than a bystander, while the player is hidden
- [x] ordinary videos keep their frames with a player
- [x] the old rule is one setting away
