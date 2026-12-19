# TLD-0022: Both players (phase 7, part 1)

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #55

## Goal
Track the far player's body as well as the near player's, so opponent metrics (reaction time from their hit, the split step against it) and match stats (phase 9) have both players. The owner chooses whether to track one player or both, and whether the page shows one or both. This is roadmap **phase 7**.

## Scope
**In:**
- the far player as a second pose track, stitched by the same rules among the people on the far half (it needs the court);
- `[pose] players = "both" | "near"`: track both players, or only the near one;
- a Players select on the Labelling page (Both / Near / Far), remembered across visits.

**Out, as later parts:**
- one identity per person across changeovers (#43);
- clicking on the player to pick them (#49, the next PR);
- movement stats for the far player.

## Design
```
YOLO + BoT-SORT: every person's track (unchanged; the far player costs no extra GPU)
HeightStitcher.stitch(boxes, fps, ground, half)
  half="near": ids on the far half excluded (TLD-0019, unchanged)
  half="far":  only ids seen on the far half; none without the court
PosePipeline.run: near as before; + far (stitched, then smoothed between its own id switches) when players = "both" and the court is known
contract v1 + "far": {id_switches, raw, smooth} | null     raw/smooth unchanged = the near player, so every reader still works
SkeletonLayer: draws pose and/or pose.far by #players-on; a hint when Far is asked for but the file has none
```

## Alternatives considered
- **Contract v2 with a list of players:** this is cleaner, but every reader (strokes, movement, the ball, the racket, the page) would change. An added key keeps all of them working.
- **Another pose run for the far player:** no need. The tracker already returns every person; the far player only needs a second stitch.

## Risks and open questions
- **People who aren't playing on the far half** (a line judge, a ball kid) can outweigh the far player by summed box area. #49 lets the owner pick the player by clicking.
- **Small far players** get less reliable keypoints from the 640 px model input. That is a limit for phase 9's numbers, not for this part.

## Acceptance criteria
- [x] `tests/test_pose.py::test_stitch_the_far_player`: the far player is chained across an id switch, the near player is unchanged, and without a court there is no far player.
- [x] `tests/test_pose.py::test_contract`: `far` is null when not tracked, filled when tracked.
- [x] `tests/test_config.py`: the example file lists `players`, and its value is checked.
- [x] Page check (headless, muted): Near, Far and Both draw one skeleton, the other, or both (5925, 5903 and 11828 lit pixels); the choice is remembered; the console is clean.
- [ ] On real footage: far-player coverage on Indian Wells, once the GPU is free. It follows as a comment on the PR, because the CPU run timed out while the racket training held the GPU.

## Rollout and rollback
Re-run Body pose (after Court) for the far player. Pose files without `far` still load. To roll back, revert, or set `players = "near"`.

## Tasks
- [x] stitcher `half`, pipeline, contract, `[pose] players`, PoseStep summary, the Players select, tests, docs.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Far-player stitch, contract | `cv-engineer` | inline, `both-players` |
| Players select | `ui-ux-designer` | inline, `both-players` |
