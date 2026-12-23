# TLD-0023: Pick the player (#49)

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #56

## Goal
On real footage, other people stand on the near half: a coach feeding balls, ball kids, someone walking past. The near-player rule (biggest summed box) picks the coach, because the coach is often closer to the camera than the player. The owner clicks on the player once, and the pose step follows that person. This is roadmap **phase 6** (real footage).

## Scope
**In:**
- "Pick near player" / "Pick far player" on the Labelling page, then a click on the video; several picks per player; "Clear picks";
- picks stored per video; the pose step seeds the stitcher from them.

**Out:**
- showing the picks as markers on the video (the list names their times);
- one identity across changeovers (#43): the near/far tracks stay per court half.

## Design
```
page: Pick near player -> the top overlay canvas takes the pointer -> click -> (frame, x, y) in source pixels
      PUT /api/videos/{id}/picks {near: [[f, x, y], ...], far: [...]}   (whole set; checked against frames and picture)
DB:   videos.picks TEXT JSON (migration 7), NULL when nobody is picked
PoseStep: picks_of(filename) -> PosePipeline.run(..., picks) -> stitch(..., half, picks)
HeightStitcher with picks: the id whose box holds each click (the smallest, when boxes overlap) seeds a chain, followed
  forwards and backwards; the court half doesn't override it; nobody is seeded by size, so where the chains stop the
  player is a gap, never the coach. Without picks: as before.
pose file params.picks: the picks the run used
```

## Alternatives considered
- **A rule for the coach** (the player moves more, hits more, stands nearer the centre line): every rule has a video that breaks it. A click is certain, and it costs the owner one second.
- **One pick per player:** this works on a single-camera practice, but a broadcast video loses the player at every cut. Several picks cover one per shot.
- **Two columns instead of JSON:** that means more schema for the same thing. The picks are read whole and written whole.

## Risks and open questions
- **A click on nobody** (or between two frames' boxes) seeds nothing. The summary names the ones that missed; when all of them did, the job fails and the earlier pose file stays.
- **The far player's picks need the court**, like the far player itself (TLD-0022).

## Acceptance criteria
- [x] Fonseca practice, 20 s with the coach on the near half, tracked once on CPU. **By size:** the coach in 561/600 frames (box centre x 491 px, height 513 px). **From one click:** the player in 559/600 frames (x 948 px, height 324 px), with no switches.
- [x] `tests/test_pose.py::test_stitch_follows_the_picks`: size picks the coach; a click picks the player across an id switch; a click on nobody gives no player.
- [x] `tests/test_api.py`: picks are stored, listed with the video, checked (frame, x and the shape; 422), and cleared to NULL; the migration lands at version 7.
- [x] Page check (headless, muted): picking makes the overlay take the pointer, and the click is stored as (frame 96, x 640, y 540) at 4 s, the middle and three quarters down of a 1280 × 720 picture. The overlay lets clicks through again afterwards; Clear empties the picks; the console is clean.

## Rollout and rollback
Migration 7 runs at the app's next start (`make deploy`). The worker refuses to start on an older DB until then. Pick the player, then re-run Body pose. To roll back, revert. The column stays and is unused, and an old worker would refuse the version-7 DB, so roll back the DB from a backup if needed.

## Tasks
- [x] migration 7, the repo, `PUT /api/videos/{id}/picks`, the stitcher's picks, the pipeline, the pose step, `PlayerPicker`, tests, docs.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Column, migration | `db-designer` | inline, `pick-player` |
| Stitcher seeds | `cv-engineer` | inline, `pick-player` |
| Picker on the page | `ui-ux-designer` | inline, `pick-player` |
