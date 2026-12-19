# TLD-0016: Strokes v2, fusion of pose, ball and racket

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #59

## Goal
Roadmap phase 10 (strokes v2), first ticket. Strokes v1 ([TLD-0010](0010-automatic-stroke-classification.md)) reads the body alone: contact is the wrist-speed peak (62 ms mean error), forehand vs backhand is the gap between the wrists, and slice vs topspin is the wrist's height change. The objects file ([TLD-0011](0011-ball-and-racket-tracking.md)) now has the ball and the near racket per frame. This ticket uses them: contact where the ball turns at the racket, timed between frames, and the class from the side the ball is struck on and the racket head's path.

## Scope
**In:**
- a `fusion` stroke spotter, chosen in `[strokes] spotter`, next to `rules`;
- sub-frame contact from the ball's path around each wrist-speed peak;
- forehand vs backhand from the ball's side of the body, slice vs topspin from the racket head's path;
- each cue falls back to the v1 rule when its track is missing (no objects file, ball unseen, no racket model);
- `make eval-strokes` scores both spotters, and the report says how many contacts came from the ball.

**Out:**
- the learned model (TLD-0010 stage 2): still gated, and 34 labels from one player can't train one;
- learning from corrections (#19): the next TLD in this phase;
- near/far by court half and positions in metres (phase 4, #18): not built yet, see Risks;
- volleys from the distance to the net in metres: they stay `unknown` by the v1 pixel rule;
- showing the sub-frame contact on the page: the badge already shows `contact_s`.

## Design
```
pose file ──┐
            ├─> FusionStrokeSpotter.detect(pose, hand, objects) ─> [{type, start_s, contact_s, end_s, score}]
objects ────┘     │ wrist-speed peaks       (v1: the candidates, and the fallback contact)
(optional)        │ refine contact          (ball path, sub-frame)
                  │ classify                (serve: v1 rule; FH/BH: ball side; slice: racket head path)
                  └ start / end             (v1: split step, toss, follow-through)
```
- **Interface.** `StrokeSpotter.detect(pose, hand, objects=None)`; `RuleStrokeSpotter` ignores `objects`. `StrokesStep` and `eval-strokes` pass the objects file when it exists. The strokes step doesn't *need* it, so it still runs without one.
- **`FusionStrokeSpotter(RuleStrokeSpotter)`** in `engines/strokes/fusion.py`, `FusionParams(StrokeParams)`. Everything is mirrored for a left-hander, like the pose in v1 (`x → width − x`).
- **Contact.** Around each wrist peak `c`, take the ball points before and after it (`fit_frames` each side, within `search_s` + `fit_frames` of `c`). Fit a quadratic `x(t), y(t)` to each side (`np.polyfit`, the model `ball/track.py` already uses). Contact is the time, on a 0.05-frame grid within `c ± search_s`, where the two fits come closest: the incoming and outgoing flights meet there. It is kept only when that point lies within `reach` torso lengths of the racket head (the mean of its top, left and right keypoints), or of the racket wrist when no racket is seen. Otherwise the contact stays `c`. The fit uses the raw ball points, not the objects file's `hit` events, which miss most labelled contacts (see Risks).
- **Forehand vs backhand.** `side = (ball_x − hips_x) / torso` at contact, seen from behind: `side > ball_side` is a forehand, `side < −ball_side` is a backhand. Between the two, or without a ball, the v1 wrist-gap rule decides.
- **Slice vs topspin.** The racket head's height change from `swing_s` before contact to `swing_s` after, in torso lengths: a drop of `slice_drop` or more is a slice, a rise is topspin. Without the racket at both ends, the v1 wrist rule decides.
- **Serve** stays the v1 rule (F1 0.97). The rest of v1 (unknown, start, end) is inherited unchanged.
- **Provenance.** Each prediction carries `contact_from: "ball" | "wrist"`. The DB doesn't store it (`add_auto_set` reads only its own columns); the eval report counts it. The set's `params` already records the spotter's params.

New params, in `[strokes]`: `search_s = 0.1`, `fit_frames = 6`, `reach = 1.5`, `ball_side = 0.3`. They are starting values, tuned once on the labelled videos and stated as optimistic, like v1's.

## Alternatives considered
- **Contact at the objects file's `hit` events.** It's free, but those events land within 0.15 s of only 2 of 16 labelled contacts on Indian Wells and 8 of 17 on the US Open, though the ball is seen within ±2 frames of 13/16 and 16/17 of them. Re-fitting locally around the wrist peak uses the ball that is there.
- **Minimum ball-to-racket-head distance on interpolated tracks.** It needs both tracks at the contact frame, where the ball blurs and the head is hidden most often. The flights' meeting point needs only the ball on either side.
- **A learned classifier now.** It is ruled out by the label count (TLD-0010's gate).
- **Changing `RuleStrokeSpotter` in place.** It would leave nothing to compare against. A second spotter keeps v1 as the baseline and the rollback.

## Risks and open questions
- **No racket data yet.** `data/models/` has no `racket-yolo26s-pose.pt`, and both objects files were written before the racket step. Until `make train-racket` runs and Objects is re-run, the slice rule falls back to the wrist, and `reach` falls back to the racket wrist. **Question:** will you train the racket model before this lands, so the numbers include it?
- **Too few labels.** There are still 33 contacts on 2 videos from one player, and no slices; the Nadal video has only auto sets. Gains on these will be noisy and optimistic. **Question:** can you label Nadal (and 1–2 more videos) first? Then the bar is held out on videos the params never saw.
- **Phase 4 isn't finished.** Metres and near/far by court half are still open (#18), so far-player strokes still count as false positives in both spotters. This ticket doesn't make that worse.
- **Broadcast blur.** At contact the ball is often missing for 1–3 frames, so the fit needs 3+ points on each side. Fewer means the wrist fallback.

## Acceptance criteria
- [x] Unit tests on synthetic tracks (temp dirs, no `data/`): a ball turning at frame 10.4 gives `contact_s` within 0.01 s of `10.4/fps`; a ball on the left of the body gives a backhand even with the wrists far apart; a racket head falling through contact gives a slice; with `objects=None` the output equals `rules`.
- [x] `make eval-strokes` with `spotter = "rules"` and with `"fusion"` on every labelled video, both reports in the PR: fusion has a **lower mean contact timing error** at ±0.15 s, **contact F1 at ±2 frames ≥ rules**, **macro-F1 ≥ rules**, and the share of contacts taken from the ball.
- [x] `docs/architecture.md` (the strokes engine), `ricardovsky.example.toml` (`[strokes]`), and the roadmap's phase 6 row are updated. CI is green.

**Result** (Indian Wells with the trained racket model, US Open with the ball only; 33 labelled contacts, 42 predicted):

| | rules | fusion |
|---|---|---|
| contact F1 / mean error at ±0.15 s | 0.83 / 62 ms | 0.83 / 46 ms |
| at ±0.10 s | 0.69 / 50 ms | 0.72 / 34 ms |
| at ±2 frames | 0.61 / 46 ms | 0.69 / 33 ms |
| macro-F1, end-to-end F1 | 0.96, 0.77 | 0.96, 0.77 |
| contacts from the ball | 0 | 14 |

Most of the gain is on serves: 8 of 10 within 42 ms of the label, against 80–120 ms for the wrist peak. The bar is met, so `fusion` is the default. The thresholds were tuned on these two videos, so the numbers are optimistic; the next labelled videos are the honest test. There are still no slice labels, so the racket-head slice rule is untested on real strokes.

**Changes from the design,** each found on real footage:
- **`ball_speed`** (3 torso lengths/s on the faster side): a ball lying still in the far court "turned", because the turn test compared two near-zero speeds.
- **`fit_tol`** (0.05 torso lengths rms per side): the ball track can jump between a spot and the real ball, so one side's fit mixed two objects. Swept over 0.05, 0.1, 0.2 and off.
- **The meeting point is clamped to `search_s`** of the wrist peak, not only the split: across a ball gap the fits met 0.25 s late.

## Rollout and rollback
`fusion` becomes the default in `config.py` only if it meets the bar above; otherwise it ships opt-in, with the numbers in the PR. The rollback is `[strokes] spotter = "rules"`. Nothing in the DB or the files changes shape, and old stroke sets stay.

## Tasks
- [x] TLD, index row, roadmap row.
- [x] `detect(..., objects=None)`; `StrokesStep` and `eval-strokes` pass the objects file when it exists.
- [x] `FusionStrokeSpotter`: sub-frame contact from the ball, with tests.
- [x] Classes from the ball's side and the racket head's path, with tests.
- [x] Eval rules vs fusion, `contact_from` in the report, the default decision, docs.
- [ ] Senior-engineer gate, then the PR.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Interface, contact refinement, classes | `cv-engineer` | inline, `strokes-v2-fusion` |
| Evaluation, the default decision | `mlops` | inline, `strokes-v2-fusion` |
