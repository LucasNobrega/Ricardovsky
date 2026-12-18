# .env (optional, see .env.example): RICARDOVSKY_PORT and RICARDOVSKY_DATA, shared with compose (TLD-0008)
-include .env
ifdef RICARDOVSKY_DATA
export RICARDOVSKY_DATA
endif
DATA := $(or $(RICARDOVSKY_DATA),data)
URL := http://localhost:$(or $(RICARDOVSKY_PORT),8000)
# Two envs: ultralytics pulls opencv-python, the app pins opencv-python-headless (both own cv2/)
PY ?= .venv/bin/python
APP_PY ?= .venv-app/bin/python

.PHONY: deploy dev down restart logs status test venv-app pose worker eval-strokes

deploy: ## build and start the web app, wait until healthy
	mkdir -p $(DATA)  # else docker creates it as root and the app can't write the DB
	touch ricardovsky.toml  # likewise: docker would mount a directory in its place
	docker compose up -d --build --wait
	@curl -fsS $(URL)/api/health && echo "  -> $(URL)"

dev: ## like deploy, but backend/, shared/ and frontend/ are bind-mounted and uvicorn reloads on every edit
	mkdir -p $(DATA)
	touch ricardovsky.toml
	docker compose -f compose.yaml -f compose.dev.yaml up -d --build --wait
	@curl -fsS $(URL)/api/health && echo "  -> $(URL) (live reload)"

down: ## stop and remove the container
	docker compose down

restart: down deploy

logs: ## follow app logs
	docker compose logs -f

status: ## container state + health
	@docker compose ps
	@curl -fsS $(URL)/api/health || echo "not responding"

test: ## the CI checks: ruff, API tests, pose engine and worker self-checks
	$(APP_PY) -m ruff check .
	$(APP_PY) -m tests.test_api
	$(APP_PY) -m tests.test_config
	$(PY) -m tests.test_pose
	$(PY) -m tests.test_worker
	$(PY) -m tests.test_strokes

pose: ## pose of the near player: make pose VIDEO=data/clip.mp4 -> data/poses/clip.mp4.json (host .venv, GPU)
	@test -n "$(VIDEO)" || { echo "usage: make pose VIDEO=data/<clip>"; exit 1; }
	mkdir -p $(DATA)/poses
	$(PY) -m worker pose $(VIDEO) -o $(DATA)/poses/$(notdir $(VIDEO)).json

eval-strokes: ## stroke spotting (TLD-0010) on every labelled video with a pose file, scored against the labels (host .venv)
	$(PY) -m worker eval-strokes

worker: ## run the jobs queued from the web app (Pipeline panel) on the GPU; host .venv, foreground, Ctrl-C stops
	$(PY) -m worker

venv-app: ## create .venv-app for the web app tests (same pins as CI)
	python3 -m venv .venv-app
	.venv-app/bin/pip install -r backend/requirements.txt httpx2==2.18.1 ruff==0.17.7
