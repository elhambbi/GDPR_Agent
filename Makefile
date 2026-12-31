.DEFAULT_GOAL := help
NATIVE_OLLAMA ?= $(if $(filter Darwin-arm64,$(shell uname -s)-$(shell uname -m)),1,0)
CONTAINER_COMPOSE := docker compose -f docker-compose.yml
COMPOSE := $(CONTAINER_COMPOSE)
ifeq ($(NATIVE_OLLAMA),1)
COMPOSE += -f docker-compose.native-ollama.yml
NATIVE_OLLAMA_PREP := $(CONTAINER_COMPOSE) stop ollama
NATIVE_OLLAMA_CLI := $(shell if [ -x /Applications/Ollama.app/Contents/Resources/ollama ]; then printf '%s' /Applications/Ollama.app/Contents/Resources/ollama; elif [ -x "$(HOME)/Applications/Ollama.app/Contents/Resources/ollama" ]; then printf '%s' "$(HOME)/Applications/Ollama.app/Contents/Resources/ollama"; else command -v ollama; fi)
endif
SERVICES ?= api mcp
DAYS ?= 30
PSQL = $(COMPOSE) exec -T postgres psql -U gdpr_rag -d gdpr_rag

.PHONY: help up dev stop down reset ps health stats logs psql chats clear-chats prune-chats ingest models unload model-rm test integration eval lint

help: ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'

up: ## Build and start everything (macOS uses native Ollama; first run pulls models and indexes)
	@test -f .env || cp .env.example .env
	$(NATIVE_OLLAMA_PREP)
	$(COMPOSE) up --build -d

dev: ## Like up, but ./app is mounted and the API reloads on save (no rebuild)
	@test -f .env || cp .env.example .env
	$(NATIVE_OLLAMA_PREP)
	$(COMPOSE) -f docker-compose.dev.yml up --build -d

stop: ## Stop everything, keep all data
	$(CONTAINER_COMPOSE) stop

down: ## Remove containers, keep data (volumes)
	$(CONTAINER_COMPOSE) down

reset: ## Remove containers and Docker data; native Ollama models remain on the host
	$(CONTAINER_COMPOSE) down -v

ps: ## Show service status
	$(COMPOSE) ps -a

health: ## Check the API and how many chunks are indexed
	@curl -fsS localhost:8000/health && echo
	@$(PSQL) -tAc "select count(*) || ' chunks indexed' from langchain_pg_embedding"

stats: ## CPU / memory per container and host memory
	docker stats --no-stream
	free -h

logs: ## Follow logs (default: api + mcp; e.g. make logs SERVICES=ollama)
	$(COMPOSE) logs -f $(SERVICES)

psql: ## Open a SQL shell on the database
	$(COMPOSE) exec postgres psql -U gdpr_rag -d gdpr_rag

chats: ## List saved conversations (thread id, saved steps, last activity)
	@$(PSQL) -c "select thread_id, count(*) as steps, max(checkpoint->>'ts') as last_activity from checkpoints group by thread_id order by last_activity desc"

clear-chats: ## Delete ALL saved conversations (keeps the indexed corpus)
	@$(PSQL) -c "truncate checkpoints, checkpoint_blobs, checkpoint_writes"

prune-chats: ## Delete conversations idle for more than DAYS (default 30): make prune-chats DAYS=7
	@$(PSQL) -c "create temp table old as select thread_id from checkpoints group by thread_id having max((checkpoint->>'ts')::timestamptz) < now() - interval '$(DAYS) days'; delete from checkpoint_writes where thread_id in (select thread_id from old); delete from checkpoint_blobs where thread_id in (select thread_id from old); delete from checkpoints where thread_id in (select thread_id from old)"

ingest: ## Force re-indexing of the corpus
	$(COMPOSE) run --rm ingest python -m app.ingestion.pipeline --force

models: ## Show Ollama models on disk and loaded in RAM
ifeq ($(NATIVE_OLLAMA),1)
	$(NATIVE_OLLAMA_CLI) list
	$(NATIVE_OLLAMA_CLI) ps
else
	$(COMPOSE) exec ollama ollama list
	$(COMPOSE) exec ollama ollama ps
endif

unload: ## Unload all Ollama models from RAM now
ifeq ($(NATIVE_OLLAMA),1)
	@for m in $$($(NATIVE_OLLAMA_CLI) ps | awk 'NR>1 { print $$1 }'); do $(NATIVE_OLLAMA_CLI) stop "$$m"; done
else
	@$(COMPOSE) exec ollama sh -c 'for m in $$(ollama ps | awk "NR>1 { print \$$1 }"); do ollama stop "$$m"; done'
endif

model-rm: ## Delete an Ollama model: make model-rm MODEL=qwen3:4b
	@test -n "$(MODEL)" || { echo "usage: make model-rm MODEL=<name>"; exit 1; }
ifeq ($(NATIVE_OLLAMA),1)
	$(NATIVE_OLLAMA_CLI) rm $(MODEL)
else
	$(COMPOSE) exec ollama ollama rm $(MODEL)
endif

test: ## Unit tests (no services needed)
	uv run pytest -q

integration: ## Vector store test (needs: docker compose up -d postgres)
	uv run pytest -q -m integration

eval: ## Score the agent on the golden set; report in evaluation/results/ (needs `make up`)
	mkdir -p evaluation/results
	$(COMPOSE) run --rm -v $(CURDIR)/evaluation/results:/app/evaluation/results api python -m evaluation.run_eval
	@$(MAKE) --no-print-directory unload

lint: ## Ruff
	uv run ruff check .
