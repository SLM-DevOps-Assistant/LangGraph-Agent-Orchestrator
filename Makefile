.PHONY: up up-github down down-v logs ps

## Default local mode (AUTH_MODE=none, Redis only, `docker compose up -d`)
up:
	docker compose up -d --build

## GitHub multi-user + PostgreSQL mode
up-github:
	AUTH_MODE=github COMPOSE_PROFILES=github docker compose up -d --build

## Stop all containers (preserve Redis & PostgreSQL volumes)
down:
	COMPOSE_PROFILES=github docker compose down

## Stop all containers and remove persistent volumes
down-v:
	COMPOSE_PROFILES=github docker compose down -v

ps:
	COMPOSE_PROFILES=github docker compose ps

logs:
	COMPOSE_PROFILES=github docker compose logs -f --tail=100
