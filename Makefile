URL := http://localhost:8000
# Two envs: ultralytics pulls opencv-python, the app pins opencv-python-headless (both own cv2/)
PY ?= .venv/bin/python
APP_PY ?= .venv-app/bin/python

.PHONY: deploy dev down restart logs status test venv-app pose worker

deploy: ## build and start the web app, wait until healthy
	mkdir -p data  # else docker creates it as root and the app can't write the DB
	docker compose up -d --build --wait
	@curl -fsS $(URL)/api/health && echo "  -> $(URL)"

dev: ## like deploy, but backend/, shared/ and frontend/ are bind-mounted and uvicorn reloads on every edit
	mkdir -p data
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
	$(PY) -m tests.test_pose
	$(PY) -m tests.test_worker

pose: ## pose of the near player: make pose VIDEO=data/clip.mp4 -> data/poses/clip.mp4.json (host .venv, GPU)
	@test -n "$(VIDEO)" || { echo "usage: make pose VIDEO=data/<clip>"; exit 1; }
	mkdir -p data/poses
	$(PY) -m worker pose $(VIDEO) -o data/poses/$(notdir $(VIDEO)).json

worker: ## run the jobs queued from the web app (Pipeline panel) on the GPU; host .venv, foreground, Ctrl-C stops
	$(PY) -m worker

venv-app: ## create .venv-app for the web app tests (same pins as CI)
	python3 -m venv .venv-app
	.venv-app/bin/pip install -r backend/requirements.txt httpx2==2.18.1 ruff==0.17.7
