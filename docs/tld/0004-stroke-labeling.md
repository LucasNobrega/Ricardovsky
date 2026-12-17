# TLD-0004: Stroke labelling

**Status:** Implemented · **Date:** 2026-12-17 · **PR:** #5

## Goal

Let the user mark each stroke in the selected video: its type, start and end, and optionally the contact moment. Labels are saved to the database (TLD-0002). Roadmap: phase 4 (web app). It also feeds phase 5: these labels are the ground truth for automatic stroke detection and evaluation.

## Scope

**In:** marking, saving, editing and deleting strokes; stroke segments on the timeline; jumping to a stroke.
**Out:** automatic stroke detection (its own TLD), stroke phases (split-step, backswing…), exporting labels (the DB/API is the export for now), and several people labelling the same video.

## Design

```
main.viewer
├── overlay     over the picture, top-left: current stroke badge + "● CONTACT"; checkbox "Overlay" beside Loop
└── timeline    stroke segments drawn as coloured bars by type, contact as a tick; click a bar → select it
aside.strokes        right of the video, sticky, never below the fold; only the list scrolls inside it
├── type picker      Serve 1 · Forehand 2 · Backhand 3 · FH volley 4 · BH volley 5 · Overhead 6 · Other 7
├── marks            Start [Q] · Contact [W] · End [E]   (each shows its time; click the time to jump to it)
├── Save [Enter] / Cancel [Esc]
└── list             newest first (by id); one row per stroke: type, start–end, duration → click = seek + select; Edit; Delete (confirm)
```

Labelling flow:

1. Pause near the start of the preparation and press `Q`.
2. Step to the contact and press `W`.
3. Step to the end of the follow-through and press `E`.
4. Press a number key for the type, then `Enter`.

This sends `POST /api/videos/{id}/strokes`. Editing loads the stroke into the same marks and sends `PATCH` on save.

- **Client validation** mirrors the database checks (start < end, start ≤ contact ≤ end), so the user gets an instant message. The server's `422` is still shown if it fires.
- **Colour plus text:** each stroke type has a colour token and also a text label on the timeline bar and in the list.
- **Overlay over the video:** while the frame on screen is inside a stroke window (start frame to end frame, inclusive) a badge shows its type colour and label, e.g. `FOREHAND 3.20–4.10 s`; if windows overlap, the one that started latest wins. `● CONTACT` shows from the contact frame for 0.2 s of video time (5 frames at 23.976 fps), so it is visible at 1× and exact when frame-stepping. It updates per presented frame (`requestVideoFrameCallback`, fallback `timeupdate`) and on `seeked` and stroke changes. `#overlay` is sized to the picture (not the letterboxed `<video>` box), ignores the pointer, and is `aria-hidden` (the list is the accessible path); the skeleton canvas will go in the same container. The "Overlay" checkbox is on by default and kept in `localStorage`.
- **Selecting a stroke** loops its window when "Loop" is on. Useful for reviewing a swing in slow motion.

## Alternatives considered

- **Mark only the contact frame, with a fixed window around it:** faster, but you lose the real preparation and recovery timing, which is the reason for labelling.
- **Separate start and end per phase now:** too slow to label. Phases come later, computed from keypoints inside these windows.

## Risks and open questions

- Overlapping strokes are allowed (fast exchanges at the net). Should the UI warn? (Proposal: no.)
- Should the default type follow the previous stroke, to speed up rallies? (Proposal: yes, keep the last type.)

## Acceptance criteria

- [x] Using only the keyboard, mark → save → the stroke appears in the list and on the timeline, and survives reload and `make restart`.
- [x] Invalid marks (end before start, contact outside the window) show a message and send nothing.
- [x] Edit and delete work. Delete asks for confirmation.
- [x] Clicking a stroke seeks to its start. Loop replays the window.
- [x] The overlay shows the stroke badge from the start frame to the end frame (not one frame outside), and `● CONTACT` from the contact frame (not the frame before) for 0.2 s. It follows saves, edits and deletes, and the "Overlay" toggle survives reload.
- [ ] Labelling the 50 s of play in the Djokovic clip takes 10 minutes or less (manual check, recorded in the PR).

## Rollout and rollback

UI-only, on top of TLD-0002's API. Revert the PR. Labels already saved stay in the DB.

## Tasks

- [x] Strokes panel, timeline segments and shortcuts in `app.js` / `index.html` / `style.css` (ui-ux-designer)
- *Same agent B and branch `video-ui` as TLD-0003, a second commit. PR stacked on `video-db`.*

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| Strokes panel, timeline segments, shortcuts | `ui-ux-designer` | agent B / `video-ui` |
| Client validation mirroring DB constraints | `ui-ux-designer` + `db-designer` (read-only, for the rules) | agent B / `video-ui` |
