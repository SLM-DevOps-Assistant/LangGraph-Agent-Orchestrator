.PHONY: up up-github down down-v logs ps

## Local open-dev mode (AUTH_MODE=none, Redis only, browser localStorage threads)
up:
	docker compose up -d --build

## GitHub multi-user + PostgreSQL mode (AUTH_MODE=github, users/threads/audit in Postgres)
up-github:
	docker compose -f docker-compose.yml -f docker-compose.github.yml up -d --build

## Stop all containers (preserve Redis & PostgreSQL volumes)
down:
	docker compose -f docker-compose.yml -f docker-compose.github.yml down

## Stop all containers and remove persistent volumes
down-v:
	docker compose -f docker-compose.yml -f docker-compose.github.yml down -v

ps:
	docker compose -f docker-compose.yml -f docker-compose.github.yml ps

logs:
	docker compose -f docker-compose.yml -f docker-compose.github.yml logs -f --tail=100

