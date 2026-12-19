# TLD-0020: The videos in their own folder, the folders and port as settings

**Status:** Implemented · **Date:** 2026-12-19 · **PR:** #45

## Goal
Keep the videos on a big disk (the owner's HDD at `/home/lucas/movies/ricardovsky`), and keep everything else on the SSD. Make every location a setting in `ricardovsky.toml`, not an environment variable from a `.env` file: the owner doesn't want `.env`, because it fills the environment. This is infrastructure under roadmap phase 2 (web app): more labelled videos (#40) need the room.

## Scope
**In:**
- `[paths] data` (default `data`) and `[paths] videos` (default `""`, meaning the data dir), and `[server] port` (default 8000), in `ricardovsky.toml`, overridable like every setting (`RICARDOVSKY_PATHS_VIDEOS=…`);
- the library scan, the video files, and uploads (their `.part` too, so they can be hard-linked into place) use the videos folder;
- `make` reads the three through the app's own `config.py` (stdlib only) and passes them to `docker compose` on its command line only. `.env` and `.env.example` go;
- moving the four current videos to the HDD (a one-off, by hand).

**Out:**
- the DB, poses, objects, models and datasets on the HDD: they stay in `data/`. SQLite on an NTFS FUSE disk is slow and its locking is unreliable, and the racket training reads `data/datasets`.

## Design
```
ricardovsky.toml   [server] port = 8000   [paths] data = "data"   videos = "/home/lucas/movies/ricardovsky"
   │
   ├─ app / worker: config.load().paths → App.get() → DataDir(data, videos)   video_path(), new_upload(), library scan
   ├─ worker unit:  WorkingDirectory = the checkout, so it reads the same file (no paths in its environment)
   └─ make:         SETTINGS := python3 -c 'config.load() …'   (a bad value stops make with config's message)
                    RICARDOVSKY_HOST_PORT=… RICARDOVSKY_HOST_DATA=<abs> RICARDOVSKY_HOST_VIDEOS=<abs> docker compose up
                      compose mounts them at /srv/data and /srv/videos, and sets RICARDOVSKY_PATHS_DATA/VIDEOS to
                      those mount points inside the container, over the host paths in the mounted ricardovsky.toml
```
A missing videos folder (the disk not mounted) adds nothing to the library. Every video shows as missing, which is a log line, not a 500.

## Alternatives considered
- **`RICARDOVSKY_DATA` / `RICARDOVSKY_VIDEOS` in `.env`** (this PR's first version): rejected by the owner, because it fills the environment.
- **The whole data dir on the HDD:** this is a one-line change, but the DB and the training data would move to a slow FUSE disk.
- **Make parsing the TOML itself:** it would keep a second copy of the defaults. Calling `config.py` keeps one, and checks the values the same way.

## Risks and open questions
- **NTFS through FUSE (ntfs-3g):** hard links work there (checked), so uploads keep their no-overwrite link.
- **Filenames are the key** (`videos.filename`), so a moved video keeps its labels, pose and court. Only its folder changes.
- **Paths with spaces** don't survive make's word splitting. Make stops with a message instead of mounting a wrong folder.

## Acceptance criteria
- [x] `tests/test_api.py` runs the whole API suite with the videos in a separate folder (scan, file, range, uploads), and an unmounted folder lists every video as missing.
- [x] `tests/test_config.py`: `[paths]` and `[server]` defaults, the env override, and bad values; the example file lists them.
- [x] `tests/test_worker.py`: the unit carries no paths, only the config file when one is set.
- [x] `make -n deploy` passes absolute folders and the port to compose; a bad value stops make with config's message. `docker compose config` mounts them at `/srv/data` and `/srv/videos`. CI is green.

## Rollout and rollback
After the merge: add `[paths] videos = "/home/lucas/movies/ricardovsky"` to `ricardovsky.toml`, move the videos (copy, compare sizes, then delete the originals), and run `make deploy`, which restarts the container and the worker. To roll back, move the videos back and remove the line.

## Tasks
- [x] `config.py` `[server]`/`[paths]`, `DataDir`, app, worker unit, Makefile, compose, the example file, tests, docs; `.env.example` removed.
- [x] PR; then the move and the redeploy, on the owner's go.

## Skills
| Task | Skill(s) | Agent / branch |
|---|---|---|
| Settings, compose, Makefile | `devops` | inline, `videos-dir` |
