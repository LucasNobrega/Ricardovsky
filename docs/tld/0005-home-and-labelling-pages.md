# TLD-0005: Home page and Labelling page

**Status:** Draft · **Date:** 2026-12-17 · **PR:** —

## Goal

Split the single page into a **Home** page (what the project is, and the video library with labelling progress) and a **Labelling** page (today's player and stroke-marking UI, focused on one video). Roadmap: phase 4 (web app). Later pages (tracking results, analysis) can hang off the same navigation. Desktop only (≥1280 px).

## Scope

**In:** two pages with shared navigation, a home page, the labelling page moved to its own URL, removal of mobile CSS.
**Out:** new API endpoints (home uses `GET /api/videos` and the strokes counts it already returns), auth, other pages (analysis, tracking) until their features exist, and phone/tablet layouts.

## Design

```
/                         Home  (app/static/index.html + home.js)
├── nav                   Ricardovsky · Home · Labelling            server status
├── intro                 one paragraph: what the project does + pipeline  record → label → track (soon) → analyse (soon)
├── totals                videos · labelled strokes · strokes per type (chips, colour + text)
└── videos table          file · player · date (dd/mm/yyyy) · tournament · duration · strokes · status
                          row action "Label" → /label?video=<id>; missing files flagged, not linked

/label?video=<id>         Labelling  (app/static/label.html + label.js = today's app.js)
├── nav                   same as Home, "Labelling" active; video switcher <select> (replaces the library panel)
├── viewer | strokes      unchanged: video + overlay + controls + timeline | marking panel + list
└── details (collapsible) unchanged
/label without ?video     → shows the switcher and "Pick a video" (or redirects to /)
```

- **Server:** `app/main.py` gains `GET /label` → `label.html`. `/` keeps serving `index.html`, which is now the home page. No other backend change.
- **State:** the selected video moves from `#video=<id>` to `?video=<id>`. A link from Home is then a normal URL, and old `#video=` links are read once and rewritten.
- **Shared code:** the nav markup is duplicated in the two HTML files (2 pages, no templating). The health check and `fetch` helper go into a small `common.js` loaded by both. `style.css` stays shared.
- **Desktop only:** remove the `<800px` stacking rules. The layout is designed for 1366×768 and 1920×1080.

## Alternatives considered

- **Single-page app with client-side routing:** more JS, plus history handling, for two pages. Separate static pages are simpler and every URL works on reload.
- **Server-side templates (Jinja) for the shared nav:** a new dependency to avoid duplicating ~10 lines of nav.
- **Keep the library panel on the Labelling page:** it's redundant with Home and takes space from the video. A compact switcher is enough.

## Risks and open questions

- Page name: "Labelling" (proposed), "Label strokes", "Define strokes" or "Edit"? Proposal: nav label **Labelling**, URL `/label`.
- Does Home need anything else now: per-video progress bar, last-edited date, thumbnails? Proposal: no thumbnails (they need ffmpeg or the browser to decode); the strokes count is the progress for now.

## Acceptance criteria

- [ ] `/` shows the intro, the totals and every video in `data/`. "Label" opens `/label?video=<id>` on that video.
- [ ] The Labelling page behaves exactly as before. All existing browser tests pass after repointing them to `/label?video=<id>`.
- [ ] The switcher changes video without leaving the page and updates `?video=`. Reload keeps the selection. An old `#video=<id>` link still works.
- [ ] Nav shows the active page, is keyboard-usable, has visible focus and meets AA contrast.
- [ ] No mobile CSS is left. Video, controls, timeline and Save stay visible without scrolling at 1366×768 and 1920×1080.
- [ ] `test_api.py` covers `GET /label` → 200 HTML. CI is green.
- [ ] `docs/architecture.md` and README describe both pages.

## Rollout and rollback

UI plus one route. Revert the PR to go back to the single page. No data changes.

## Tasks

- [ ] `GET /label` route + test (small, backend)
- [ ] Split `index.html` → `index.html` (home) + `label.html`; `app.js` → `label.js` + `common.js`; new `home.js`; nav; remove mobile CSS; repoint the browser tests
- [ ] Docs: architecture.md (pages, routes), README, TLD-0003 pointer ("superseded in part by TLD-0005: library moved to Home")
- *One agent: the backend part is a 3-line route. A second agent would only add merge overhead.*

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| `/label` route + test | `devops` (route/test conventions), `senior-engineer` before PR | agent C / `pages` |
| Home page, page split, nav, desktop-only CSS | `ui-ux-designer` | agent C / `pages` |
| Architecture + README + theory (ui: multi-page vs SPA) | `mentor` for the theory note | agent C / `pages` |
