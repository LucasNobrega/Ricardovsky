# TLD-0003: Video library and player

**Status:** Implemented · **Date:** 2026-12-17 · **PR:** #6

> Superseded in part by [TLD-0005](0005-home-and-labelling-pages.md): the library moved to the Home page, the selection from `#video=<id>` to `/label?video=<id>`, and the `<800px` layout was removed (desktop only).

## Goal

Let the user pick one of the local videos in `data/` from the UI, watch it frame by frame, and edit its details (player, hand, date, tournament). Roadmap: phase 4 (web app). It replaces the prototype's disabled "Upload" panel and the viewer placeholder.

## Scope

**In:** the video list, the player with analysis controls, and the metadata form, all against the API in TLD-0002.
**Out:** uploading through the browser, the skeleton overlay (comes after tracking is exposed through the API), and thumbnails.

## Design

```
<body>
├── header            title · server status (existing)
└── main.layout       desktop: two columns, [viewer | strokes]; library and details sit under the viewer
    ├── section.viewer                          left column, as wide as the page allows
    │   ├── <video src="/api/videos/{id}/file">  native element, no default controls; max-height keeps
    │   │                                       controls and timeline on screen at 1366×768
    │   ├── controls      play/pause · ◀ frame · frame ▶ · speed 0.25/0.5/1× · time + frame number
    │   └── timeline      seek bar (stroke segments are drawn on it in TLD-0004)
    ├── aside.strokes     right column, sticky, beside the video (TLD-0004)
    └── div.below         under the viewer, side by side when there is room
        ├── nav.library   list of videos: filename, player, stroke count; "missing" badge when exists=false
        │                 selection is kept in the URL hash (#video=3), so reload and links work
        └── aside.details <details>, collapsed once the video has a player; metadata form:
                          player (datalist of known players), hand, date (dd/mm/yyyy), tournament → PATCH
```

Below 800 px everything stacks in DOM order: viewer, strokes, library, details.

- **Date as day/month/year:** a text field (`placeholder="dd/mm/yyyy"`, `inputmode="numeric"`, format hint via `aria-describedby`), because `<input type="date">` shows the browser's locale order and can't be forced. `fillMeta()` turns the API's ISO `yyyy-mm-dd` into `dd/mm/yyyy`; `parseDate()` turns it back on save and rejects days that don't exist (`31/02/2024`) with an inline message, `aria-invalid` and focus on the field, sending nothing. Empty means `null`. API and DB stay ISO.
- **Frame stepping:** frame `i` covers `[i/fps, (i+1)/fps)`, with fps from the API. Stepping pauses first and seeks to the frame's midpoint `(i + 0.5)/fps`, because a seek to the exact boundary can show the previous frame. The frame shown is `floor(currentTime × fps)`; pausing seeks to the midpoint of the frame on screen, because after a pause `currentTime` can sit a frame off the picture. Stroke marks store the frame's start `i/fps`, and jumping to a mark or stroke seeks to that frame's midpoint.
- **Keyboard:** `Space` play/pause, `,`/`.` frame back/forward, `←`/`→` ±1 s, `[`/`]` speed down/up. These are ignored while typing in a form field.
- **Styling:** vanilla JS in `app/static/app.js` (plain `fetch`, no framework or build step). Styles stay in `style.css` and its tokens.
- **Errors:** empty `data/` shows "Drop a video into data/ and reload". A missing file shows a message instead of a broken player. A failed PATCH keeps the user's input and shows the error.

## Alternatives considered

- **A video library (video.js, Plyr):** a dependency for controls we'd restyle anyway, and frame stepping isn't built in.
- **Server-rendered pages:** the labelling UI needs live interaction. A static page plus JSON stays simpler.

## Risks and open questions

- Browsers seek to the nearest decodable frame, so frame stepping can be off by one on some codecs. It's good enough for labelling. Exact frames come from the server-side keypoints later.
- Only browser-playable codecs work (H.264 MP4 and WebM). The current clip is H.264. Non-playable files get a "convert with ffmpeg" hint.

## Acceptance criteria

- [x] The list shows every video in `data/`. Clicking one loads it, and the URL hash restores it on reload.
- [x] Space, `,`, `.`, and speed changes work. The frame number matches `floor(t × fps)`.
- [x] Editing player/date/tournament persists across reload and `make restart`.
- [x] Usable with the keyboard alone, focus is visible, AA contrast, and the layout stacks below 800 px (ui-ux-designer checklist).
- [x] CI's web smoke test still passes.

## Rollout and rollback

UI-only change. Revert the PR to get the prototype page back.

## Tasks

- [x] `index.html` layout, `app.js` (library, player, metadata form), `style.css` updates (ui-ux-designer)
- *Agent B, branch `video-ui`, together with TLD-0004. Built against TLD-0002's API contract and rebased onto `video-db` when agent A finishes.*

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| Layout, library, player controls, metadata form | `ui-ux-designer` | agent B / `video-ui` (parallel with A) |
