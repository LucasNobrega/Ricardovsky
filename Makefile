# [server] port and [paths] from ricardovsky.toml, read by the app's own settings code (stdlib only), so make, the
# worker and the app agree; they go to docker compose on its command line only (TLD-0020)
SETTINGS := $(shell PYTHONPATH=src python3 -c 'from ricardovsky import config; s = config.load(); print(s.paths.data, s.paths.videos or s.paths.data, s.server.port)')
ifneq ($(words $(SETTINGS)),3)
$(error ricardovsky.toml: bad [paths] or [server] (see the message above; paths with spaces are not supported))
endif
DATA := $(abspath $(word 1,$(SETTINGS)))
VIDEOS := $(abspath $(word 2,$(SETTINGS)))
PORT := $(word 3,$(SETTINGS))
URL := http://localhost:$(PORT)
COMPOSE := RICARDOVSKY_HOST_PORT=$(PORT) RICARDOVSKY_HOST_DATA=$(DATA) RICARDOVSKY_HOST_VIDEOS=$(VIDEOS) docker compose
# Two envs: ultralytics pulls opencv-python, the app pins opencv-python-headless (both own cv2/)
PY ?= .venv/bin/python
APP_PY ?= .venv-app/bin/python

.PHONY: test-ferrer benchmark-racket benchmark-body final-racket split-dataset deploy dev down restart logs status test venv-app pose worker worker-service worker-logs eval-strokes dataset-racket kaggle-racket kaggle-train kaggle-status train-racket eval-racket train-ball eval-ball train-strokes check-strokes experiment-strokes experiments compare-experiments promote-model rollback-model

deploy: ## build and start the web app, wait until healthy, then (re)start the worker service
	mkdir -p $(DATA) $(VIDEOS)  # else docker creates them as root and the app can't write the DB or uploads
	touch ricardovsky.toml  # likewise: docker would mount a directory in its place
	$(COMPOSE) up -d --build --wait
	@curl -fsS $(URL)/api/health && echo "  -> $(URL)"
	@$(MAKE) --no-print-directory worker-service

# Keep the engine's OpenCV build. MediaPipe's contrib wheel also owns cv2/.
.PHONY: hands
hands: ## install the optional hand landmarker for the engine and cache its verified weights
	$(PY) -m pip install matplotlib==3.11.2 sounddevice==0.5.6 absl-py==2.5.1 flatbuffers==25.12.19
	$(PY) -m pip install --no-deps mediapipe==1.5.0
	$(PY) -c 'from pathlib import Path; import mediapipe; from ricardovsky.engines.pose.grip import weights; print(weights(Path("$(DATA)/models")))'

dev: ## like deploy, but src/ and web/ are bind-mounted and uvicorn reloads on every edit
	mkdir -p $(DATA) $(VIDEOS)
	touch ricardovsky.toml
	$(COMPOSE) -f compose.yaml -f compose.dev.yaml up -d --build --wait
	@curl -fsS $(URL)/api/health && echo "  -> $(URL) (live reload)"
	@$(MAKE) --no-print-directory worker-service

down: ## stop and remove the container, stop the worker service
	$(COMPOSE) down
	-systemctl --user stop ricardovsky-worker

restart: down deploy

logs: ## follow app logs
	$(COMPOSE) logs -f

status: ## container state + health
	@docker compose ps
	@curl -fsS $(URL)/api/health || echo "not responding"
	-@systemctl --user status ricardovsky-worker --no-pager --lines 0

test-ferrer: ## full local Ferrer regression, requires the original video, pose and weights
	$(PY) -m tests.ferrer_video

test: ## the CI checks: ruff, API tests, pose engine and worker self-checks
	$(APP_PY) -m ruff check .
	$(APP_PY) -m tests.test_api
	$(APP_PY) -m tests.test_analytics
	$(APP_PY) -m tests.test_review
	$(APP_PY) -m tests.test_config
	$(APP_PY) -m tests.test_motion
	$(APP_PY) -m unittest tests.test_racket_projection
	node tests/test_live.mjs
	node tests/test_search.mjs
	node tests/test_pipeline.mjs
	node tests/test_stroke_review.mjs
	node tests/test_racket_geometry.mjs
	$(PY) -m tests.test_pose
	$(PY) -m tests.test_people
	$(PY) -m tests.test_worker
	$(PY) -m tests.test_strokes
	$(PY) -m tests.test_court
	$(PY) -m tests.test_objects
	$(PY) -m tests.test_reconstruction
	$(PY) -m unittest tests.test_body tests.test_joint tests.test_cues tests.test_slow_motion tests.test_baseline
	$(PY) -m tests.test_vision
	$(PY) -m tests.test_racket_dataset
	$(PY) -m tests.test_ball_train
	$(PY) -m tests.test_learned
	$(PY) -m tests.test_experiments
	$(PY) -m tests.test_splits

pose: ## pose of the near player: make pose VIDEO=data/clip.mp4 -> data/poses/clip.mp4.json (host .venv, GPU)
	@test -n "$(VIDEO)" || { echo "usage: make pose VIDEO=data/<clip>"; exit 1; }
	mkdir -p $(DATA)/poses
	$(PY) -m ricardovsky.worker pose $(VIDEO) -o $(DATA)/poses/$(notdir $(VIDEO)).json

split-dataset: ## ARGS=--init for inventory, no args to preview, ARGS=--freeze to lock
	$(PY) -m ricardovsky.worker split-dataset $(ARGS)

dataset-racket: ## our racket labels (Training data page) as a YOLO set in data/datasets/racket-own/, split by video (TLD-0027)
	$(PY) -m ricardovsky.worker dataset-racket

kaggle-racket: dataset-racket ## the racket training set as data/kaggle/racket-data.zip, to upload to Kaggle once, before the first kaggle-train
	mkdir -p $(DATA)/kaggle && rm -f $(DATA)/kaggle/racket-data.zip
	cd $(DATA)/datasets && zip -0 -r -q ../kaggle/racket-data.zip racket-yolo/images racket-yolo/labels racket-own/images racket-own/labels racket-own/development.json -x "*/test/*" "*.cache"
	@ls -lh $(DATA)/kaggle/racket-data.zip

kaggle-train: ## train the racket model on a free Kaggle GPU: export our labels, upload them, start the run (TLD-0044) ; ARGS=--resume after a failed start
	$(PY) -m ricardovsky.worker kaggle-train $(ARGS)

kaggle-status: ## how the Kaggle run is going; when it has ended, download and check its weights
	$(PY) -m ricardovsky.worker kaggle-status

train-racket: ## racket keypoints (TLD-0011, 0027): fine-tune on RacketVision + racket-own, promote only if better on validation (host .venv, GPU, hours) ; ARGS="--weights PATH" scores Kaggle weights instead
	$(PY) -m ricardovsky.worker train-racket $(ARGS)

experiments compare-experiments promote-model rollback-model: ## inspect or switch stroke runs (ARGS="RUN_ID ...")
	$(PY) -m ricardovsky.worker $@ $(ARGS)

experiment-strokes train-strokes: ## isolated training, ARGS="--test VIDEO" holds one out, promote explicitly
	$(PY) -m ricardovsky.worker train-strokes $(ARGS)

check-strokes: ## find where the labels and the detector disagree, for the Review page (CPU, four temporary models)
	$(PY) -m ricardovsky.worker check-strokes $(ARGS)

final-racket: ## score the promoted detector on reserved local frames (GPU)
	$(PY) -m ricardovsky.worker final-racket

benchmark-racket: ## isolated gap trials on one labelled development clip, VIDEO=filename ARGS="--trial 12-17"
	@test -n "$(VIDEO)" || { echo "usage: make benchmark-racket VIDEO=filename"; exit 1; }
	$(PY) -m ricardovsky.worker benchmark-racket "$(VIDEO)" $(ARGS)

benchmark-body: ## hidden body joints: the full-body fit vs a straight line, from the pose file (CPU), VIDEO=filename
	@test -n "$(VIDEO)" || { echo "usage: make benchmark-body VIDEO=filename"; exit 1; }
	$(PY) -m ricardovsky.worker benchmark-body "$(VIDEO)" $(ARGS)

train-ball: ## a narrower ball net with today's as teacher (TLD-0045), on RacketVision (host .venv, GPU, hours; kaggle/train_ball.py: the same on Kaggle) ; ARGS="--width 24"
	$(PY) -m ricardovsky.worker train-ball $(ARGS)

eval-ball: ## a ball net's F1 on RacketVision's 43 test clips (host .venv, GPU) ; ARGS="--weights ball-runs/ball-tracknet-d32.pt", --skipped: the frames between two measured ones
	$(PY) -m ricardovsky.worker eval-ball $(ARGS)

eval-racket: ## racket tracking (TLD-0028) on RacketVision's test clips vs their labels (host .venv; GPU once, to cache); ARGS="--tracker interp"
	$(PY) -m ricardovsky.worker eval-racket $(ARGS)

eval-strokes: ## stroke spotting (TLD-0010, TLD-0016) frozen validation (ARGS=--final opens test), otherwise exploratory (host .venv); ARGS="--spotter rules"
	$(PY) -m ricardovsky.worker eval-strokes $(ARGS)

worker: ## the worker in the foreground, for debugging (stop the service first: systemctl --user stop ricardovsky-worker)
	$(PY) -m ricardovsky.worker

worker-service: ## (re)start the worker as a systemd user service on this PC (TLD-0013); make deploy runs it
	@if [ -x $(PY) ]; then $(PY) -c 'import ricardovsky' 2>/dev/null || $(PY) -m pip install -q --no-deps -e .; \
	$(PY) -m ricardovsky.worker service; \
	else echo "worker: no $(PY), not started (the GPU worker needs the host .venv, see README)"; fi

worker-logs: ## follow the worker service's log
	journalctl --user -u ricardovsky-worker -f

venv-app: ## create .venv-app for the web app tests (same pins as CI)
	python3 -m venv .venv-app
	.venv-app/bin/pip install -r requirements-app.txt httpx2==2.18.1 ruff==0.17.7
	.venv-app/bin/pip install --no-deps -e .
