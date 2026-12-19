# TLD-0024: Trim dead time (#52)

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #60

## Goal
A practice or a match is mostly walking, picking up balls and resting. Find the rallies and let the page play only those. This is roadmap **phase 6** (real footage), and the first piece of auto-edit.

## Scope
**In:**
- the rallies from the ball's track, written by the Ball step into the objects file;
- on the Labelling page, the rallies as a band under the timeline, and a "Skip dead time" toggle.

**Out:**
- skipping the dead time in the steps themselves, to save GPU time. Ball needs every frame to find the rallies in the first place; Body pose and Racket could skip later;
- points: who served and who won (phase 9);
- an exported cut of the video (auto-edit).

## Design
```
Ball step:  clean() -> track (the ball per frame, None where it isn't)
            BallTrack.play(track, fps):
              runs of frames with the ball, a gap <= play_gap_s (2.5 s) inside one run
              a run with the ball seen < play_min_s (0.5 s): a stray flight, dropped
              each run padded: play_before_s (1.5 s, the serve's routine) before, play_after_s (1 s) after; overlaps merged
            objects file += "play": [[start_s, end_s]]   (contract v1: a new key; older files lack it)
page:       PlaySkipper: a band of the rallies under the timeline; "Skip dead time" (remembered): while
            playing, a moment outside every rally seeks to the next rally's start, and pauses after the last
```
The settings live in `[ball]` with the rest of the ball's.

## Alternatives considered
- **From the players' movement:** players also run while picking up balls and walk during a rally's slow moments. The ball in play is the definition of a rally. Movement could back up a rally that the ball track misses (`ponytail:` in `play()`).
- **In the page from the ball track:** that needs no Ball re-run, but the rule would live in JS without a test, and the steps couldn't reuse it to skip frames later.

## Risks and open questions
- **The rule is only as good as the ball track.** A ball lying on the court and moved by a pan made "flights" before (fixed on the `ball-in-play` branch). Balls hit back to the server between points count as play.
- **Files from before this change have no `play`:** the toggle is off and says to run Ball again.

## Acceptance criteria
- [x] `tests/test_objects.py::test_play_is_the_rallies`: two runs 1 s apart make one padded rally; a 0.2 s stray flight is dead time; no ball means no rallies.
- [x] Page check (headless, muted), with rallies at 0–5 s and 20–25 s: the band shows them; playing from 4.5 s jumps to 20 s; after 25 s it pauses; the toggle is remembered; the console is clean.
- [x] A practice with dead time (Fonseca, 256 s): 4 rallies, 248 s kept (97%: a practice hits almost without stopping); the gaps of 0.8, 0.9 and 5.2 s are players talking at the baseline or out of the picture, and no stroke is cut at a border (checked on frames at each border).

## Rollout and rollback
Run Ball again for the rallies. To roll back, revert: the page ignores the extra key.

## Tasks
- [x] `BallTrack.play`, the objects file key, the step's summary, `[ball]` settings, `PlaySkipper`, a test, docs.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Rallies from the track | `cv-engineer` | inline, `trim-dead-time` |
| Band and toggle | `ui-ux-designer` | inline, `trim-dead-time` |
