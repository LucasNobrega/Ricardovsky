# TLD-0025: Capture guide and camera check (#50)

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #57

## Goal
Most failures on a player's own footage come from where the phone stood. On the ground (the Japan Open practice) or at court level (the Nadal practice), the lines look almost flat and the court fit finds nothing. Tell the player before they record, and right after they upload. This is roadmap **phase 6** (real footage).

## Scope
**In:**
- How to film on the home page, under Upload;
- a camera check (the court fitted on 5 frames, a verdict and what to change), run by itself after an upload and on demand with Check camera.

**Out:**
- making the court fit work from a low camera (#22, a keypoint model);
- checking the frame rate, the resolution or the shake.

## Design
```
home:   How to film (details): behind the baseline, 2 m or more up; the whole court, the near baseline in view;
        landscape, 1080p, 60 fps; a fixed mount
upload -> /label?video=<id>&check=1 -> CameraCheck runs once, then drops check=1 from the URL
GET /api/videos/{id}/framing -> CourtService.framing:
  CourtDetector.sample(video, n=5): frames 5 %..95 % of the video, each fitted from scratch
  geometry.framing(fits, height):
    half of them or more without a court  -> no_court  (raise it, the whole court in view)
    near baseline below the picture       -> cut_off   (tilt down or move back)
    court < LOW = 20 % of the height      -> low       (raise it)
    else ok
```
The app builds the court engine itself (it has OpenCV), so the engine catalog now imports scipy only inside the code that runs a model, as it already did torch and ultralytics.

## Alternatives considered
- **A worker job:** the check would wait behind other jobs, and the jobs table's step check would need a schema rebuild. A request of 5–11 s is fine right after an upload.
- **Diagnose "too low" from the lines** (no steep lines): Japan still shows 3–6 steep lines, so line counts don't tell the cases apart. "No court" covers both, with advice that fixes both.

## Risks and open questions
- **`LOW` comes from few videos:** court-level practice cameras measure 0.24–0.34, broadcast 0.45–0.66. Tune it with the owner's recordings (#53).
- **`cut_off` and `low` have no real example yet,** only unit tests.

## Acceptance criteria
- [x] The 8 sample videos: Japan (from the ground) and Nadal (court level) get `no_court` (0/5 frames). Fonseca, Sinner, Alcaraz (5/5), Ferrer, Indian Wells and US Open (4/5) get `ok`. 5–11 s each.
- [x] `tests/test_court.py::test_framing`: each verdict. `tests/test_api.py`: the endpoint on a clip with no court, and 404 for an unknown video.
- [x] Page check (headless, muted): `/label?video=1&check=1` checks by itself ("Court found in 4 of 5 frames…") and drops `check=1`; How to film opens on Home; the console is clean.

## Rollout and rollback
`make deploy`. To roll back, revert.

## Tasks
- [x] `sample`, `framing`, the endpoint, `CameraCheck`, How to film, scipy imported lazily, tests, docs.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Verdict from the court fit | `cv-engineer` | inline, `capture-guide` |
| Guide and check on the pages | `ui-ux-designer` | inline, `capture-guide` |
