# Thin wrappers over the CLI so the common workflow is discoverable. Every target
# maps to `rageval <command>`; run `make help` for the list.
.DEFAULT_GOAL := help
.PHONY: help install db-up db-down corpus ingest query evaluate compare test lint fmt clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install the package with dev + local-model extras
	pip install -e ".[dev,local]"

db-up: ## Start Postgres + pgvector via docker-compose
	docker compose up -d
	@echo "Waiting for Postgres to be healthy..."
	@until docker compose exec -T db pg_isready -U rageval -d rageval >/dev/null 2>&1; do sleep 1; done
	@echo "Postgres is ready."

db-down: ## Stop the database (keeps the volume)
	docker compose down

corpus: ## Download the arXiv abstract corpus (script is committed, corpus is not)
	python scripts/download_corpus.py

ingest: ## Chunk, embed, and load the corpus into pgvector
	rageval ingest

query: ## Answer a single question, e.g. make query Q="what is retrieval augmented generation?"
	rageval query "$(Q)"

evaluate: ## Run the evaluation harness against the labelled test set
	rageval evaluate

compare: ## Sweep chunk size / strategy / top-k and write the comparison tables
	rageval compare

test: ## Run the deterministic, API-free test suite
	pytest

lint: ## Lint with ruff
	ruff check .

fmt: ## Auto-format with ruff
	ruff format .
	ruff check --fix .

clean: ## Remove caches and generated data (keeps the committed test set)
	rm -rf data/corpus data/cache .ruff_cache .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
