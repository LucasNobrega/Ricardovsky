# TLD-0017: The player on the court (feet in metres, near/far, court map)

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #38

## Goal
Roadmap phase 4 (court geometry), its last items: every frame of the near player in court metres, and near/far as a court fact rather than box size. It's issue #36, and the first half of #18. It also gives the movement stats (#37) their input.

## Scope
**In:**
- the player's court track: the feet in metres, per pose frame;
- dropping a spotted stroke whose contact is on the far half, in the strokes step and in `make eval-strokes`;
- a court map on the Labelling page: a top-down court, a heatmap of where the feet were, and a dot for the frame on screen.

**Out:**
- re-stitching the pose track by court half, and identity across changeovers (#18, later);
- stats (#37);
- 3D: the feet are on the ground, so the court's homography alone maps them.

## Design
```
pose file (smooth) ─┐
                    ├─ movement.court_track() ─> [[x, y] m | None] per frame
court_shots (DB) ───┘        │
                             ├─ near_only(strokes): StrokesStep, eval-strokes   (y > 0 at contact: far player, dropped)
                             └─ GET /api/videos/{id}/court-track ─> CourtMap panel (heatmap + dot)
```
- **`domain/movement.py`**: `court_track(smooth, shots)` takes the midpoint of the ankles seen (one ankle when only one is) through the inverse homography of the frame's shot, using a new vectorised `Court.metres(points)` (which `to_metres` now calls). A frame without a court or without feet is `None`. `near_only(strokes, track, fps)` keeps a stroke unless the feet at its contact frame are on the far half (`y > 0`). No court there keeps the stroke.
- **The track is computed on request and never stored.** It is cheap (one homography per shot), so a court correction shows at once and no file goes stale.
- **API:** `GET /api/videos/{id}/court-track` returns `{fps, track, points, lines}`, where `points` is the court model in metres, so the map draws itself from one fetch. It returns 404 without a pose file.
- **Court map panel** (`panels/court-map.js`), a third panel under the video. The near baseline is at the bottom, as the camera sees it, and the view covers 4 m beyond each sideline and 6 m behind each baseline. The heatmap is cells of 0.5 m, drawn once into an offscreen canvas, with the lines and the dot drawn over it every frame. A text line gives the numbers: frames on the court, frames on the far half. It reloads when the pose or court jobs finish.

## Alternatives considered
- **A pipeline step that writes a track file:** it goes stale after every court correction, for no speed gain.
- **Projecting at ankle height through the shot's camera:** more exact (the ankle is ~8 cm up, which puts positions ~0.2 m too deep from a high camera), but no number here depends on 0.2 m yet. Marked `ponytail:` in the code, for #37.
- **Re-stitching the pose by court half:** that is the real #18 fix, but it needs the court before the pose step and changes stitching. Dropping far-half strokes is the guard rail now.

## Risks and open questions
- **Frames without a court** (close-ups, replays) have no track; the court is fitted on 71% of Indian Wells and 88% of US Open frames. The map says how many.
- **Changeovers:** after one, the near player is the opponent. The track follows whoever is near, and that is by design until identity (#18).

## Acceptance criteria
- [x] `tests/test_court.py`: the feet of a synthetic court project back to known metres within 1 cm; a frame without a court or ankles is `None`; `near_only` drops a far-half contact and keeps a near one and one without a court.
- [x] `tests/test_api.py`: `court-track` returns 404 without a pose file, then the track for the test clip.
- [x] The strokes step's message and the eval report say how many far-half strokes were dropped.
- [x] A browser check of the Labelling page, once. Docs: `docs/architecture.md`, roadmap. CI is green.

## Rollout and rollback
There is no migration and no new file. Rollback is a revert. Old stroke sets are untouched; only new runs drop far-half strokes.

## Tasks
- [x] `Court.metres`, `domain/movement.py`, tests.
- [x] `near_only` in the strokes step and `eval-strokes`.
- [x] `court-track` endpoint, test.
- [x] Court map panel.
- [x] Docs, senior review, PR.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Court track, near/far | `cv-engineer` | inline, `court-track` |
| Court map panel | `ui-ux-designer` | inline, `court-track` |
