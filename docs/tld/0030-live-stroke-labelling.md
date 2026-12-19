# TLD-0030: Live stroke labelling

**Status:** Implemented (calibration pending) · **Date:** 2026-12-20 · **PR:** [#63](https://github.com/LucasNobrega/Ricardovsky/pull/63)

## Goal
Roadmap phase 10 (strokes v2): the labelled strokes a learned stroke spotter needs ([TLD-0031](0031-learned-stroke-spotter.md)), and an evaluation set bigger than today's 33 contacts on 2 videos. Labelling a stroke today takes about 4 keys plus seeking, frame by frame. Live labelling takes one key held through the stroke while the video plays, so an hour of tennis is labelled in about an hour, or two at half speed.

## Scope
**In:** a Live mode on the labelling page; hold-to-label keys; a correction for reaction lag; undo; the strokes saved to a stroke set as they're made.

**Out:**
- Contact times: live strokes have none. The spotter's contact inside each stroke can be accepted later, one key per stroke.
- The far player's strokes.
- A new page: this is stroke labelling, which the labelling page already does. The Training data page ([TLD-0026](0026-training-data-page.md)) is for frames, not time.
- Any backend change.

## Design
```
Live mode on (L, or the "Live" toggle in the strokes panel): the stroke keys take over Q W E A S D
  keydown  (not a key repeat, no stroke key already held)
    start = currentTime − lag · rate           a band in the type's colour grows on the timeline
  keyup    (the same key)
    end   = currentTime − lag · rate
    POST /api/stroke-sets/{set}/strokes {type, start_s, end_s, contact_s: null}
         (the set: the one shown if it's manual, else a new manual set "Live dd/mm")
  Backspace        delete the last live stroke
  window blur while a key is held → drop that stroke (its keyup never comes)
Live mode off: Q W E mark start / contact / end again, as today (TLD-0004)
```

| Key (left hand) | Stroke |
|---|---|
| Q | backhand |
| W | serve |
| E | forehand |
| A | backhand slice (under Q) |
| D | forehand slice (under E) |
| S | unknown (anything else: volley, overhead, a shank) |

Volleys and overheads are labelled live as S, then retyped with the number keys, which already set a stroke's type.

- **When a stroke starts and ends:** from the start of the backswing (the unit turn) to the end of the follow-through. The serve starts at the toss. The page's help says so, so every video is labelled the same way.
- **Reaction lag:** a key press comes about 0.2 s after the event it answers, a release too. So times are shifted back by `[ui] live_lag_s` (default 0.2) times the playback rate. The speed keys (`[` `]`) already exist; at 0.5× the lag and its spread are halved in video time.
- **Calibration:** you label Indian Wells live once, and the median offset between your live starts and ends and the existing frame-accurate labels becomes your `live_lag_s`.
- **Code:** `web/js/live.js` (`Live`: the held stroke, the save, undo, blur; no imports, so a node test loads it); `web/js/keyboard.js` the live key map, with keyup as well as keydown; `LiveView` in `web/js/panels/strokes.js` the switch and the band. No API or schema change; `[ui] live_lag_s` is one new setting, served with the rest of `[ui]`.

## Alternatives considered
- **Mark start and end with two taps instead of holding:** this doubles the presses and leaves a half-made stroke if you forget the second tap. Holding matches how a stroke feels.
- **A separate live page:** it would duplicate the player, the timeline and the stroke sets.
- **The other hand on the arrows during live mode:** kept as it is. Space and the arrows still pause and seek.

## Risks and open questions
- **Boundary noise of ±0.1–0.2 s** even after the lag correction. That's fine for training a spotter that labels every frame, since its loss can ignore a few frames at each edge. It isn't fine for contact, which is why contact stays with the ball's turn.
- **Ghosting:** some keyboards miss a second key held with another one. Only one stroke key counts at a time, so this doesn't matter here.
- **Volley keys:** if volleys turn out to be common, give them their own keys (Shift+Q and Shift+E).

## Acceptance criteria
- [x] `node tests/test_live.mjs` (in CI) on a fake player and API, and a headless `--mute-audio` browser check of the page, once, on a 6 s clip (the start 1.30986 s against 1.309 expected, the end 1.81628 against 1.815):
  - E is held over 0.5 s and gives one forehand with `start_s` and `end_s` within one frame of `time − lag`;
  - a second key held at the same time adds nothing;
  - Backspace deletes it;
  - a key held through a window blur saves nothing.
- [x] Live mode off: Q W E mark start, contact and end as before (the browser check: Q marked 1.00 s).
- [ ] The calibration on Indian Wells: the median offset of live against frame-accurate labels, written in the TLD, and `live_lag_s` set from it.
- [x] Docs: `docs/architecture.md` (the labelling page) and the page's help dialog.

## Rollout and rollback
Frontend only. Live mode is off by default. Rollback is a revert.

## Tasks
- [x] The live key map, keydown and keyup, the lag setting.
- [x] The live band, the save, undo, blur.
- [x] Test, help text, docs.
- [ ] Calibration on Indian Wells.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Keys, band, help | `ui-ux-designer` | inline, `stroke-labelling` |
| Calibration | `mlops` | inline, `stroke-labelling` |
