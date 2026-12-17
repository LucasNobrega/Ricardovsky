URL := http://localhost:8000

.PHONY: deploy down restart logs status

deploy: ## build and start the web app, wait until healthy
	mkdir -p data  # else docker creates it as root and the app can't write the DB
	docker compose up -d --build --wait
	@curl -fsS $(URL)/api/health && echo "  -> $(URL)"

down: ## stop and remove the container
	docker compose down

restart: down deploy

logs: ## follow app logs
	docker compose logs -f

status: ## container state + health
	@docker compose ps
	@curl -fsS $(URL)/api/health || echo "not responding"
