# TLD-0013: Managed worker (started by deploy, location in the settings)

**Status:** Implemented · **Date:** 2026-12-18 · **PR:** #16

## Goal

The owner no longer starts the worker by hand. `make deploy` brings up the web app **and** the worker, and keeps the worker running: it restarts after a crash and comes back after a reboot. Where the worker runs is a setting in `ricardovsky.toml`. The default is this PC, the same place `make worker` runs it today.

Phase: infrastructure under phase 4 (web app) and the pipeline of [TLD-0007](0007-video-pipeline-runs.md).

## Scope

**In (phase 1, this ticket):**
- a `[worker]` section in `ricardovsky.toml` with `host = "local"` (the default);
- `make deploy` installs and (re)starts the worker as a **systemd user service** on this PC; `make down` stops it; `make status` and `make logs` show it;
- the Pipeline panel's "worker offline: run make worker" hint becomes "worker offline: run make deploy".

**In (phase 2, its own ticket):** `host = "user@machine"`: the worker on another machine, over SSH. See Design.

**Out:**
- the worker inside Docker: Docker here has no NVIDIA runtime (checked: runtimes `runc` only), as in TLD-0007;
- several workers at once (one GPU, one queue);
- a Start button in the web page: the app runs in a container and cannot start a process on the host.

## Design

**Phase 1: a systemd user service on this PC.**

```mermaid
flowchart LR
  D[make deploy] --> C[docker compose up --wait<br/>app migrates the DB]
  D --> S["python -m ricardovsky.worker service<br/>reads [worker] host"]
  S -->|host = local| U[~/.config/systemd/user/<br/>ricardovsky-worker.service]
  U --> W[".venv/bin/python -m ricardovsky.worker<br/>Restart=on-failure"]
  W -->|data/ricardovsky.db, data/poses| C
```

- **Why systemd:** it is already on the PC and gives what a hand-rolled supervisor would: restart on crash, start at boot, logs (`journalctl`), stop on SIGTERM, which the worker already handles (the running job is marked failed, "worker stopped"). No new dependency.
- **The unit** (written by `python -m worker service`, so the paths come from the checkout and `RICARDOVSKY_DATA`):

  ```ini
  [Unit]
  Description=Ricardovsky worker (TLD-0013)
  [Service]
  WorkingDirectory=<checkout>
  Environment=RICARDOVSKY_DATA=<absolute data dir>
  ExecStart=<checkout>/.venv/bin/python -m worker
  Restart=on-failure
  RestartSec=5
  [Install]
  WantedBy=default.target
  ```

- **`make deploy`:** app first (`--wait`, so the DB is migrated), then `python -m worker service`: write the unit if it changed, `systemctl --user daemon-reload`, `enable`, `restart` (so new code and settings load).
- **`make down`:** `systemctl --user stop ricardovsky-worker` too. `make status` adds `systemctl --user is-active`; `make worker-logs` follows `journalctl --user -u ricardovsky-worker`.
- **`make worker`** stays for debugging in the foreground. The worker's lock (one per data dir) already refuses a second worker, and its message will say "stop the service: systemctl --user stop ricardovsky-worker".
- **At boot:** a user service starts at login. To start at boot without a login, as the app container does (`restart: unless-stopped`), the user needs *linger* (`loginctl enable-linger`), once. `make deploy` prints that hint when linger is off (it is off on this PC today).
- **Settings:** `[worker] host` is read by `shared/config.py` like the other sections and checked: `"local"`, or in phase 2 an SSH destination.

**Phase 2: a worker on another machine** (sketch, decided in its own TLD).

The worker shares the SQLite file and `data/` through the filesystem today, and SQLite must not be shared over a network filesystem. A remote worker therefore needs:
- **the app's API instead of the DB:** new `/api/worker/*` routes to claim a job, report progress, finish, upload the pose file and save a stroke set. The video and the pose file are read through the existing routes. The heartbeat moves from the file to a request;
- **an SSH reverse tunnel:** the unit runs `ssh -R <port>:127.0.0.1:<port> user@machine '<dir>/.venv/bin/python -m worker --app http://127.0.0.1:<port>'`. The app stays bound to `127.0.0.1`, and systemd restarts the tunnel and the worker together;
- **the machine set up once by hand:** a checkout and its `.venv` at `[worker] dir`, and an SSH key.

The local worker could use the same API, so there would be one code path, and `data/` would only be written by the app.

## Alternatives considered

| Option | Verdict | Why |
|---|---|---|
| systemd user service | **phase 1** | on the PC already: restart, boot, logs, stop |
| `make deploy` runs `nohup make worker &` | no | no restart after a crash, nothing at boot, a stray PID to find |
| Worker as a compose service with the GPU | no, for now | needs the NVIDIA container toolkit (sudo, a Docker restart) and a ~5 GB CUDA image; it would bring "location" down to the Docker host only |
| The app starts the worker | no | the app is in a container without access to the host's processes; giving it the Docker socket or SSH to the host is a large hole for a convenience |
| Remote worker over SSHFS sharing `data/` | no | SQLite locking is not safe on a network filesystem: risk of a corrupt DB |

## Risks and open questions

- **Decided (owner, 2026-12-18):** phase 1 now; phase 2 is its own ticket. A deploy **restarts** the worker, so a job running at that moment fails with "worker stopped" and needs a Retry.
- **Start at boot:** turning on linger once (`sudo loginctl enable-linger $USER`) makes the worker start with the PC, like the app. `make deploy` prints the command when linger is off; it does not run it.
- **CI and PCs without the host `.venv`:** `make deploy` skips the worker with a message, and `make down` ignores a missing service, so the CI `web` job is unchanged.
- **Linux only:** systemd. The project already assumes Linux (host `.venv` with CUDA, Docker).

## Acceptance criteria

- [x] `make deploy` on a PC with no unit installs `ricardovsky-worker.service`, starts it, and the Pipeline panel shows the worker online without `make worker`.
- [x] A second `make deploy` restarts the worker and leaves one unit and one process; `make down` stops both the app and the worker.
- [x] The worker restarts by itself after `kill -9` (systemd `Restart=on-failure`).
- [x] `[worker] host` defaults to `"local"`; another value is refused at start with a message naming the key (until phase 2).
- [x] Tests: the unit text from a given checkout and data dir (paths absolute, `Restart=on-failure`); the `[worker]` settings check. No systemd in CI: `systemctl` calls stay in one small function.
- [x] README, `docs/architecture.md`, `ricardovsky.example.toml`, the Makefile `##` help.
- [ ] CI green (on the PR).

## Rollout and rollback

`make deploy` after the merge installs the service. Rollback: `systemctl --user disable --now ricardovsky-worker`, delete the unit file, revert the PR; `make worker` works as before.

## Tasks

- [x] A: `[worker]` settings + check, unit text, `python -m worker service`, tests.
- [x] B: Makefile (`deploy`, `down`, `status`, `worker-logs`), the offline hint, the lock message.
- [x] C: docs, senior-engineer review, PR.

## Skills

| Task | Skill(s) | Agent / branch |
|---|---|---|
| A, B | `devops` | inline / `worker-service` |
| C | `senior-engineer` | inline / `worker-service` |
