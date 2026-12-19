# TLD-0018: Movement stats (speed, distance, steps, split steps, stance at contact)

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #41

## Goal
Issue #37. These are the first footwork measures (roadmap phase 8), built on the court track from [TLD-0017](0017-player-on-court.md) (phase 4). They need no 3D, because the feet are on the ground: per video, how far and how fast the near player moved, and where; per stroke, where they hit from, their stance, how they got there, and when their split step landed.

## Scope
**In:**
- **per video:** seconds tracked, distance, top speed, a rough step count, and time behind the baseline, between the baseline and the service line, and inside the service line;
- **per stroke** in the set shown: the position at contact, the stance (open, semi-open, neutral or closed, as an angle) and the distance between the feet, the distance moved and top speed from start to contact, and the split step's landing before contact;
- the Court map panel shows the video's numbers, and for the stroke under the playhead its numbers and its path on the map.

**Out:**
- the ankle-height correction (#39): positions carry its ~0.2 m bias, and the base width and stance mostly cancel it; (done in #39 after this PR)
- joint angles, knee bend, rotation (3D, phases 7–8);
- comparing players, and storing the stats: they are computed on request, like the track.

## Design
```
pose file + court_shots ─> movement.ankles()  (frames, 2 ankles, [x, y] m)
                             ├─ court_track()     the midpoint (TLD-0017, unchanged output)
                             ├─ video_stats()     ─> GET /api/videos/{id}/court-track  adds "stats"
                             └─ stroke_stats()    ─> GET /api/stroke-sets/{id}/movement  [{id, ...}]
                                                      CourtMap: stats text, the stroke under the playhead drawn
```
- **Speed** is the displacement over a 0.2 s window, divided by 0.2 s. A window across a camera shot, a gap, or faster than 7 m/s (the track jumping: pose errors, or someone else) gives no speed. Distance = Σ speed / fps. The video's top speed is the 99th percentile, because on the real clips a handful of stray frames sit near the cap (maximum 9.3 and 9.8 m/s, 99th percentile 3.8 and 4.9 m/s); a stroke's top speed is its maximum.
- **Steps (rough)** are the runs of an ankle moving faster than 1 m/s (0.1 s window) that cover at least 0.2 m. The pose has no heel or toe, so this is a count of foot moves, not a true gait count, and it's marked `ponytail:`.
- **Split step:** the hips' lowest point (largest image y, in torso lengths) between 1.5 s and 0.3 s before contact, when it dips at least 0.03 torso lengths below both sides of the window. That is v1's rule (TLD-0010), re-written in numpy because the app has no scipy. It works on manual sets too, whose start mark is the owner's.
- **Stance** at contact, for forehands and backhands (slices included), with the near player facing the net (+y). The angle runs from the back foot to the front foot: 0° along the baseline (open), 90° towards the net (neutral), more than 90° stepping across (closed). The back foot is the racket-side foot on a forehand and the other foot on a backhand, mirrored for a left-hander. Bands: open < 30°, semi-open < 60°, neutral ≤ 105°, else closed.
- **Hand:** the player's, `right` when unknown, as the strokes step does.

## Alternatives considered
- **Computing the stats in the browser:** they would have no tests, and the logic belongs next to the track.
- **A pipeline step writing a stats file:** it goes stale after a court or stroke edit.
- **Reusing `RuleStrokeSpotter.split_step`:** it needs scipy, which the app image doesn't have; the numpy version is 4 lines.

## Risks and open questions
- **No ground truth for steps, speed or stance.** They are checked on synthetic tracks and by eye on real clips. The PR gives the numbers for Indian Wells and the US Open, to judge whether they are plausible.
- **Ankle jitter** inflates distance and steps. The 0.2 s speed window and the 0.2 m step minimum damp it.
- **Feet in the air** (a serve's jump, a lunge) map deeper into the court, because an ankle above the ground lands farther along the camera ray. A serve's contact reads ~1.4 m inside the baseline on the US Open clip. Positions at contact are where the feet *look* to be, until #39 and 3D.

## Acceptance criteria
- [x] `tests/test_court.py`: a synthetic walk at 2 m/s gives 2 m/s and its distance; a jump across shots or over 7 m/s gives no speed; two ankle moves count as 2 steps; a hip dip 0.5 s before contact is the split step; the stances of a right- and a left-hander's forehand and backhand land in the right bands.
- [x] `tests/test_api.py`: `court-track` has `stats`; `/api/stroke-sets/{id}/movement` returns one entry per stroke, and 404 for an unknown set.
- [x] A browser check of the Labelling page, once. Docs: `docs/architecture.md`, roadmap. CI is green.

## Rollout and rollback
Read-only, with no migration and no file. Rollback is a revert.

## Tasks
- [x] `movement.py`: ankles, speeds, video and stroke stats, tests.
- [x] Endpoints, test.
- [x] Court map: stats text, the stroke under the playhead.
- [x] Docs, senior review, PR.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Stats on the court track | `cv-engineer` | inline, `movement-stats` |
| Court map panel | `ui-ux-designer` | inline, `movement-stats` |
