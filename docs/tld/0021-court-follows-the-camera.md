# TLD-0021: The court follows the camera (#23)

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #47

## Goal
When the camera pans or zooms, the court overlay should follow it, not hold still and then jump. This is roadmap **phase 4** (court geometry). #46 set the first half: keyframes every 0.1 s, and each one compared with its shot's first so that no shot drifts. The court still stepped from shot to shot, and a pan cut every per-shot measure into pieces: ball flights broke and speed was dropped at each shot.

## Scope
**In:**
- across a camera move, the court of every frame, gliding between the courts of neighbouring shots, in the overlay, the feet in metres and the ball's bounces;
- a camera move, not a cut, no longer breaks speed or a ball flight.

**Out:**
- a court fitted on every frame (0.7 s a frame on this PC; #22, #28);
- storing per-frame courts: they come from the stored shots, so the owner's edits apply as they are.

## Design
```
court_shots (per shot, as today)
  glides(shots): shot i glides into i+1 when both have a court and their points differ by < 10 % of the court's width
  follow(shots) -> [(start, end, run, a, b, t)]       a camera move: from shot i's middle frame to i+1's, t 0 -> 1
      ├─ ankles / on_court: points mapped through a and through b, mixed by t (two cameras per shot, not one per frame)
      ├─ run: a new run is a cut -> speed() windows and the ball's flights break only there
      └─ courts(shots): {frame: keypoints} for the ball's bounces
GET /api/videos/{id}/court: each shot + "glide" -> CourtLayer.glideAt(f): the same interpolation, net included
```
The glide happens between keyframe courts, so it can't be better than they are. It removes the steps, but not a wrong fit.

## Alternatives considered
- **Fitting the court on every frame:** this would be exact, but at about 0.7 s a frame it takes 50 min for US Open (#28).
- **Optical flow between keyframes:** this would track the real motion, but it is more code. Keyframes 0.1 s apart leave little in between.
- **Recording cuts in the DB:** the glide test needs no schema. Two courts that close are one camera, whether or not a cut separates them.

## Risks and open questions
- **Moves faster than 10 % of the court's width in 0.1 s** count as cuts, and the court steps there as before.
- **A pan's real path isn't linear** between two shot middles 0.1 to 0.3 s apart, but the error is small at that spacing (see Evidence).

## Acceptance criteria
- [x] Indian Wells, first 400 frames, compared with a court fitted on every frame (keyframes every 0.1 s, move 0.5 %): the worst jump beyond the camera's own motion drops from 20.2 px to 10.0 px. Error: median 2.2 → 2.3 px, 90 % 6.1 → 5.6 px.
- [x] `tests/test_court.py::test_follow_glides_across_a_pan`: glide flags, runs, the frame halfway, every frame once.
- [x] `tests/test_api.py`: shots carry `glide`.
- [x] Page check: on a gliding shot the court overlay moves between the shot's first and last frame; the console is clean.
- [x] `ankles` on US Open: 0.05 s (1.9 s with a camera fit per frame).

## Rollout and rollback
After the merge: restart the app and the worker. The stored courts are unchanged and nothing needs re-running. Movement stats change at once: Indian Wells distance goes from 45.1 to 55.0 m, because pans no longer cut speed. To roll back, revert.

## Tasks
- [x] `glides`, `follow`, `courts` (geometry); `ankles`, `on_court` (movement); the ball step's cuts and courts; the API `glide`; `CourtLayer.glideAt`; tests; docs.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Court follow, movement, ball step, overlay | `cv-engineer`, `ui-ux-designer` | inline, `court-follow` |
