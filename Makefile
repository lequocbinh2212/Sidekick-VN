.PHONY: setup lock test lint format typecheck check ingest api ui up down logs eval-offline eval eval-smoke clean

setup:            ## Install all dependencies (incl. UI and dev tools) and git hooks
	uv sync --extra ui
	uv run pre-commit install

lock:             ## Create or refresh uv.lock (commit it)
	uv lock

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy sidekick evals

check: lint typecheck test eval-offline   ## What CI runs

ingest:           ## (Re)build the chunk index and vectors
	uv run python -m sidekick.retrieval.ingest --rebuild

api:              ## Run the API locally with auto-reload
	uv run uvicorn sidekick.api.main:app --reload --port 8000

ui:               ## Run the Streamlit UI locally (API must be running)
	uv run streamlit run apps/ui/app.py

up:               ## Build and start the whole stack in Docker
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f api

eval-offline:     ## Deterministic tracks, no API key needed: BM25 only whatever .env says, gated like CI
	EMBEDDING_PROVIDER=none RERANKER=none uv run python -m evals.run --tracks offline --fail-under data/eval/thresholds.yaml

eval-smoke:       ## Small LLM-backed run for quick checks (needs .env)
	uv run python -m evals.run --tracks all --limit 10

eval:             ## Full evaluation, all tracks (needs .env)
	uv run python -m evals.run --tracks all

clean:
	rm -rf .data .qdrant .pytest_cache .ruff_cache .mypy_cache
