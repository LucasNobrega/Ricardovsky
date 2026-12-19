# TLD-0019: The near player by court half, in the pose step

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #44

## Goal
Issue #18, the rest of it (phase 4: near/far as a court fact). TLD-0017 drops far-half strokes after the fact. The pose track itself can still jump to the far player, because `HeightStitcher` picks and re-seeds tracks by box size: a close-up of the far player after a cut passes its height gate. This ticket stops the pose step from following anyone whose feet stand on the far half.

## Scope
**In:**
- the stitcher skips every tracker id whose feet (the box's bottom centre) stand on the far half (`y > 0` m) in most of their frames that have a court: it can't seed a chain or join one;
- the pose step passes the video's court shots when it has them, and records `court: true|false` in the pose file's params;
- the Pipeline lists Court before Body pose, since Body pose now reads the court.

**Out:**
- identity, i.e. one person wherever they are (re-ID across changeovers). The analysis follows **whoever is on the near half**, so after a changeover it is the opponent. That becomes a new issue;
- `make pose` (no DB, so no court): it keeps the box-size rule.

## Design
```
PoseStep.run
  shots = court_shots(video)                  # empty until Court has run
  ground = movement.on_court(shots)           # fn(frames, points) -> (n, 2) metres, NaN without a court
  PosePipeline.run(video, ground=ground)
    HeightStitcher.stitch(boxes, fps, ground)
      far = ids with median feet y > 0        # never seed, never chained
      ... the box-size rules, unchanged, over the rest
```
The ground mapping uses one inverse homography per shot, batched per id. The box bottom is the soles, so it maps on the ground plane with no ankle-height correction.

## Alternatives considered
- **A separate `court` stitcher strategy:** a second class for one extra rule. An optional `ground` argument keeps one stitcher, and the old behaviour when there is no court.
- **Re-ID embeddings for identity:** this is the "one person" option of #18. It costs more and serves the other answer to "who is analysed", so it gets its own issue.

## Risks and open questions
- **The order of steps matters.** A video whose pose ran before its court keeps the old track until Body pose is re-run, and the pose step's message says so.
- **A wrong court fit** (the far half mapped onto the near player) would drop the real player. The median over all of an id's frames damps one bad shot.
- **No before/after numbers locally yet:** the GPU was busy. Re-running Body pose on the labelled videos gives them.

## Acceptance criteria
- [x] `tests/test_pose.py`: a far-half id that the box-size rule would re-seed after a cut is skipped with `ground`, and taken without it.
- [x] `tests/test_court.py`: `on_court` maps points through the right shot, and NaN without a court.
- [x] Docs: `docs/architecture.md`, roadmap. CI is green.

## Rollout and rollback
Re-run Court, then Body pose, on a video. Old pose files stay until then. Rollback is a revert.

## Tasks
- [x] `on_court`, the stitcher's far gate, the pose step, tests.
- [x] The Pipeline order, docs, PR.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Stitching by court half | `cv-engineer` | inline, `near-player` |
