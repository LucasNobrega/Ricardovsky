# TLD-0020: The videos in their own folder (a big disk)

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #45

## Goal
Keep the videos on a big disk (the owner's HDD at `/home/lucas/movies/ricardovsky`), and keep everything else on the SSD where it is today. This is infrastructure under roadmap phase 2 (web app): more labelled videos (#40) need the room.

## Scope
**In:**
- a `RICARDOVSKY_VIDEOS` setting in `.env`, next to `RICARDOVSKY_DATA`. It is read by the app, the worker's unit, the Makefile and compose, and defaults to the data dir;
- the library scan, the video files, and uploads (their `.part` too, so they can be hard-linked into place) use it;
- moving the four current videos there (a one-off, by hand).

**Out:**
- the DB, poses, objects, models and datasets: they stay in `data/`. SQLite on an NTFS FUSE disk is slow and its locking is unreliable, and the racket training reads `data/datasets`.

## Design
```
.env  RICARDOVSKY_DATA=./data   RICARDOVSKY_VIDEOS=/home/lucas/movies/ricardovsky
        │                          │
        ├─ App.get() → DataDir(root, videos)   video_path(), new_upload(), library scan → videos
        ├─ worker unit (make deploy)           Environment=RICARDOVSKY_VIDEOS=<absolute>
        └─ compose                             mounted at /srv/videos, RICARDOVSKY_VIDEOS=/srv/videos
```
A missing videos folder (the disk not mounted) adds nothing to the library. Every video shows as missing, which is a log line, not a 500.

## Alternatives considered
- **The whole data dir on the HDD:** this is a one-line `.env` change with no code, but the DB and the training data would move to a slow FUSE disk.
- **A key in `ricardovsky.toml`:** paths already live in `.env`, because compose needs them to mount the folders.

## Risks and open questions
- **NTFS through FUSE (ntfs-3g):** hard links work there (checked), so uploads keep their no-overwrite link.
- **Filenames are the key** (`videos.filename`), so a moved video keeps its labels, pose and court. Only its folder changes.

## Acceptance criteria
- [x] `tests/test_api.py` runs the whole API suite with the videos in a separate folder (scan, file, range, uploads), and an unmounted folder lists every video as missing.
- [x] `tests/test_worker.py`: the unit carries `RICARDOVSKY_VIDEOS`.
- [ ] `docker compose config` mounts the folder at `/srv/videos`, and the data dir when it is unset. CI is green.

## Rollout and rollback
After the merge: set `RICARDOVSKY_VIDEOS` in `.env`, move the videos (copy, compare sizes, then delete the originals), and run `make deploy`, which restarts the container and the worker. To roll back, move the videos back and remove the line.

## Tasks
- [x] `DataDir`, app, worker unit, Makefile, compose, `.env.example`, tests, docs.
- [ ] PR; then the move and the redeploy, on the owner's go.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Settings, compose, Makefile | `devops` | inline, `videos-dir` |
