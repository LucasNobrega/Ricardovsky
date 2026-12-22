# TLD-0026: Training data page, frame labelling for our models

**Status:** Implemented (timing by the owner pending) · **Date:** 2026-12-20 · **PR:** [#65](https://github.com/LucasNobrega/Ricardovsky/pull/65)

## Goal
A page for making training data, separate from the Labelling page (which is about strokes and is busy enough). Its first task is rackets: a frame from one of the owner's videos, every racket in it boxed with its 5 keypoints, a key for the next frame. It's the first of the project's development tools, built so that more labelling tasks fit in later: the ball, the court's keypoints (#22), stroke contact frames. It feeds [TLD-0027](0027-own-racket-dataset.md) and the loop in [mlops.md](../mlops.md). Roadmap: the tools track. It helps phases 6 (real footage) and 10 (strokes v2).

## Scope
**In:**
- a Training data page (`/training`) in the nav: a task (Racket), a video (all or one), how frames are sampled (random, or around strokes);
- the frame as an image decoded by the server, with each racket drawn as a box and 5 named points;
- drag from head tip to handle end, click the head base and drag across the head from left to right. Shift-drag draws a manual box for partial rackets. Delete removes the selected racket.
- keys: `N` or `Space` saves and shows the next frame; `0` saves "no racket in this frame"; `S` skips (unsure, never used); `Z` undoes; `1`–`5` re-places one point of the selected racket; a middle-click places the point hidden (was `H`);
- the model's guess as the starting point, from the objects file's racket, marked as a guess until changed or accepted;
- counts: frames labelled, with no racket, skipped; rackets; per video;
- the `labels` table (migration 8) and its API.

**Out:**
- exporting and training ([TLD-0027](0027-own-racket-dataset.md));
- other tasks (ball, court keypoints): the task definition makes room for them, but each one is its own TLD;
- running the racket model from the page: guesses come from the objects file the worker already wrote;
- several people labelling at once (one owner, no accounts).

## Racket geometry

The [editor and playback overlay](../../web/js/racket-geometry.js) derive centre, angle, length, head proportion and width from the five keypoints. The tip and handle define the axis. Dragging either endpoint rotates and scales the sides around the opposite endpoint. Each side retains its own position relative to the axis so the user can adjust for perspective. The base slides on the axis. The editor fits a box around new rackets and preserves manually sized boxes while the points remain inside.

The API, saved labels and YOLO targets retain their five-point order and visibility flags. Baseline playback draws the measured points. The optional motion overlay projects the displayed head base onto the tip-to-handle axis. It leaves the stored detections intact.

### Racket preview

The [preview selector](../../web/js/racket-preview.js) changes only the drawing. Original 2D aligns an ellipse with the shaft. Projected 2D uses both marked chords so the rim can tilt relative to the shaft. Rigid 3D (default) fits a nominal 685 mm racket with a 340 × 260 mm head and a 22 mm rim thickness.

After all five points are placed, `POST /api/labelling/racket/project` [fits both planar pose candidates](../../src/ricardovsky/domain/racket_projection.py) with IPPE and refines each by minimizing reprojection error. The preview uses the lower RMS error in source pixels. An ambiguous angle means two distinct orientations fit within 1 px RMS of each other. During dragging or when a fit fails, the editor uses Projected 2D. Each fit uses only the current marks and camera parameters.

The camera assumes a centred principal point and square pixels. Focal length comes from the shot's court calibration when available, otherwise it defaults to the image width. Enter a focal length in pixels to override it for this video in this browser. Clear the field to resume automatic selection. Treat depth and tilt as estimates.

## Design
```
/training (web/training.html, js/training.js)
  TaskBar     task, video, sampling                          GET /api/labelling/tasks
  FrameView   <canvas>: the frame image, objects drawn       GET /api/videos/{id}/frames/{n}.jpg
              drag = box, clicks = points, drag = edit
  Session     next / save / no racket / skip / undo          GET /api/labelling/{task}/next?video=&mode=
                                                             PUT /api/labelling/{task}/{video}/{frame}
  Counts                                                     GET /api/labelling/{task}/stats
```
- **Task definitions** live in `domain/labelling.py`: `TASKS = {"racket": Task(points=("top", "bottom", "handle", "left", "right"), ...)}`. The point names come from `engines/racket/train.KEYPOINTS`, so the labels match the model. The page draws whatever the task declares: a box and N named points per object. A point-only task (the ball) or a 14-point court is a new entry, not a new page.
- **Frames:** `GET /api/videos/{id}/frames/{n}.jpg` decodes frame n with OpenCV, the same decode the export uses. A `<video>` seek can land a frame off, and then the label would describe a different picture. JPEG at quality 90 in source pixels; the canvas scales it. Coordinates are stored in source pixels.
- **Next frame:** the server picks a random frame not labelled or skipped yet, at least `min_gap_s` = 1 s from any labelled frame of that video, so the frames aren't near-copies. Mode `strokes` draws only within 0.5 s of a stroke's contact (any stroke set), where the racket is fastest and the model fails most. Without a video it first picks a random video, weighted towards the least-labelled ones, so the set spreads over the footage.
- **The guess:** if the objects file has a racket at that frame, it comes with the frame (`guess`). The page draws it dashed; accepting the frame, or editing it, makes it a label. The label records `source: "guess"` when it went in unchanged and `"manual"` otherwise. The objects file holds only the near player's racket, so the far one is drawn by hand.
- **Saving** is per frame and whole: `PUT` replaces the frame's objects. A frame is `done`, with zero or more objects, or `skipped`.

**Schema (migration 8, `schema-8-labels.sql`):**
```sql
CREATE TABLE labels (
    id         INTEGER PRIMARY KEY,
    task       TEXT NOT NULL,                       -- a key of domain/labelling.TASKS (checked by the API)
    video_id   INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    frame      INTEGER NOT NULL CONSTRAINT frame_not_negative CHECK (frame >= 0),
    status     TEXT NOT NULL CONSTRAINT unknown_status CHECK (status IN ('done', 'skipped')),
    objects    TEXT NOT NULL DEFAULT '[]' CONSTRAINT objects_is_json CHECK (json_valid(objects)),
               -- [{box: [x0, y0, x1, y1], points: [[x, y, v] | null, ...]}], source pixels;
               -- v: 2 seen, 1 hidden but placed, 0 outside the picture; null: not placed. [] with done: nothing to label in the frame
    source     TEXT NOT NULL CONSTRAINT unknown_source CHECK (source IN ('manual', 'guess')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE (task, video_id, frame)
) STRICT;
```
There is one row per labelled frame, with its objects as JSON: a frame is read and written whole, never queried by object. The task has no `CHECK`, so a new task needs no table rebuild; the API checks it against `TASKS`. The worker's `SCHEMA_VERSION` becomes 8.

**Validation at the API:** the task is known; the frame is inside the video; every box has x0 < x1 and y0 < y1 inside the picture; each object has exactly the task's number of points, each one null, inside the picture with v in {1, 2}, or outside it with v 0. Otherwise `422`.

**A racket cut by the edge of the frame** (added 23 December 2026): `O` shows room around the frame, a quarter of its width on each side. A point placed there is saved with v 0: where it would be, estimated. It keeps the racket's shape in the editor, the 3D preview and the copy to the next frame. The export writes it as `0 0 0`, so it is left out of the keypoint loss, and ultralytics rejects coordinates outside the image anyway. The box covers only the visible part, because that is all a detector can see. Before this, such a point was removed or pinned to the edge, and a pinned point teaches a wrong position.

## Alternatives considered
- **A mode of the Labelling page:** that page is a video player built around strokes. This tool shows still frames, one at a time, and needs its own keys. A second page shares `common.js` and the API client, not the layout.
- **Boxes only:** the racket model is a keypoint model, and boxes alone train only its detector. With the guess filled in, the points cost a check rather than five clicks. Points can still be left out (null), and the trainer ignores those.
- **Frames copied to disk when labelled:** that duplicates the footage and goes stale if a video is replaced. The DB keeps (video, frame) and the export decodes them.
- **A labelling tool (CVAT, Label Studio):** a second service, with frames copied into it and a format to sync back. One task, one owner and one page don't need it.
- **One row per object:** frame-level status (done with nothing in it, skipped) would need a second table. The JSON column keeps one row, read whole.

## Risks and open questions
- **A frame half labelled is worse than none:** a racket left out is taught as background. The page says "label every racket in the frame, or skip it" next to the keys, and `N` on a frame with an unconfirmed guess asks once.
- **Small far rackets:** on broadcast footage the far racket is 20–40 px, so the page zooms with the wheel. Points on a far racket can be left out.
- **Guesses bias the labels towards the model.** The `source` column lets TLD-0027 report the share labelled from scratch. Mode `strokes` sends the frames where the guess is worst.
- **Decode time:** a seek on a 4K 60 fps video takes 1–2 s (measured for TLD-0025). The page fetches the next frame while you label the current one.

## Changes made while building it
- **The worker's `SCHEMA_VERSION` stays 7:** the worker doesn't read labels. Bumping it would make a worker restarted before `make deploy` refuse the DB for nothing. The export (TLD-0027) bumps it, since it reads them.
- **The racket's point names live in `domain/labelling.py`,** and `engines/racket/train.py` imports them: one list, and the app never imports engine code.
- **`GET /api/labelling/{task}/{video}/{frame}`** is added: the page opens a frame by number for `Z` (back to the previous frame), and `next` returns the same shape.
- **`pending_video` and `pending_frame` on `next`:** the next frame is fetched while the current one is labelled, and the frame on screen counts as labelled.
- **`Z`** undoes the last edit, and on an untouched frame goes back to the previous one. **`Esc`** stops placing points, leaving the rest out.
- **A skipped frame keeps no objects.**

## Acceptance criteria
- [x] `tests/test_api.py` (`test_labels`): the migration lands at version 8. A label round trip: put, list, replace, skip. Validation: a box outside the picture, a wrong point count, an unknown task or a frame past the end each give `422`; an unknown video gives `404`. Deleting a video deletes its labels. `next` never returns a labelled or skipped frame, nor one within `min_gap_s` of a labelled frame. The frame endpoint returns a JPEG of the right size.
- [x] Page check (headless, muted), once, on a 6 s test clip with a guess on every frame: drag a box, click 5 points, `N` saves and loads another frame; `0` and `S` store `done []` and `skipped`; a guess is drawn dashed and stored as `source: guess` when accepted unchanged; the console is clean.
- [ ] The owner labels 50 frames and times it. Target: under 10 s a frame with a guess, under 25 s without.

## Rollout and rollback
`make deploy` migrates the DB to version 8. The worker refuses an older DB until then, as with every migration. To roll back, revert the code; the table stays, unused. An old worker refuses a version-8 DB, so a full rollback needs the backup.

## Tasks
- [x] migration 8, the repo, `domain/labelling.py`
- [x] the API: tasks, frame image, next, put, stats, with tests
- [x] the page: frame view, drawing and editing, keys, the guess, counts
- [x] docs: architecture (schema, API, page), README, mlops.md, roadmap

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Table, migration | `db-designer`, `db-manager` | inline, `training-data` |
| API, sampling | `cv-engineer` | inline, `training-data` |
| Page and keys | `ui-ux-designer` | inline, `training-data` |
