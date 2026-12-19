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

.PHONY: deploy dev down restart logs status test venv-app pose worker worker-service worker-logs eval-strokes train-racket

deploy: ## build and start the web app, wait until healthy, then (re)start the worker service
	mkdir -p $(DATA)  # else docker creates it as root and the app can't write the DB
	touch ricardovsky.toml  # likewise: docker would mount a directory in its place
	docker compose up -d --build --wait
	@curl -fsS $(URL)/api/health && echo "  -> $(URL)"
	@$(MAKE) --no-print-directory worker-service

dev: ## like deploy, but backend/, shared/ and frontend/ are bind-mounted and uvicorn reloads on every edit
	mkdir -p $(DATA)
	touch ricardovsky.toml
	docker compose -f compose.yaml -f compose.dev.yaml up -d --build --wait
	@curl -fsS $(URL)/api/health && echo "  -> $(URL) (live reload)"
	@$(MAKE) --no-print-directory worker-service

down: ## stop and remove the container, stop the worker service
	docker compose down
	-systemctl --user stop ricardovsky-worker

restart: down deploy

logs: ## follow app logs
	docker compose logs -f

status: ## container state + health
	@docker compose ps
	@curl -fsS $(URL)/api/health || echo "not responding"
	-@systemctl --user status ricardovsky-worker --no-pager --lines 0

test: ## the CI checks: ruff, API tests, pose engine and worker self-checks
	$(APP_PY) -m ruff check .
	$(APP_PY) -m tests.test_api
	$(APP_PY) -m tests.test_config
	$(PY) -m tests.test_pose
	$(PY) -m tests.test_worker
	$(PY) -m tests.test_strokes
	$(PY) -m tests.test_court
	$(PY) -m tests.test_objects

pose: ## pose of the near player: make pose VIDEO=data/clip.mp4 -> data/poses/clip.mp4.json (host .venv, GPU)
	@test -n "$(VIDEO)" || { echo "usage: make pose VIDEO=data/<clip>"; exit 1; }
	mkdir -p $(DATA)/poses
	$(PY) -m worker pose $(VIDEO) -o $(DATA)/poses/$(notdir $(VIDEO)).json

train-racket: ## racket keypoints (TLD-0011): fine-tune YOLO26-pose on RacketVision tennis in data/datasets/ (host .venv, GPU, hours)
	$(PY) -m worker train-racket

eval-strokes: ## stroke spotting (TLD-0010) on every labelled video with a pose file, scored against the labels (host .venv)
	$(PY) -m worker eval-strokes

worker: ## the worker in the foreground, for debugging (stop the service first: systemctl --user stop ricardovsky-worker)
	$(PY) -m worker

worker-service: ## (re)start the worker as a systemd user service on this PC (TLD-0013); make deploy runs it
	@if [ -x $(PY) ]; then $(PY) -m worker service; \
	else echo "worker: no $(PY), not started (the GPU worker needs the host .venv, see README)"; fi

worker-logs: ## follow the worker service's log
	journalctl --user -u ricardovsky-worker -f

venv-app: ## create .venv-app for the web app tests (same pins as CI)
	python3 -m venv .venv-app
	.venv-app/bin/pip install -r backend/requirements.txt httpx2==2.18.1 ruff==0.17.7
