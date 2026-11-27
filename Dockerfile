# One image for the API, the UI and one-off jobs (ingest, eval); compose picks the command.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 1) Dependencies only, so this layer is cached until pyproject/uv.lock change.
COPY pyproject.toml uv.lock* README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --extra ui --no-install-project

# 2) Project source.
COPY sidekick ./sidekick
COPY apps ./apps
COPY evals ./evals
COPY prompts ./prompts
COPY data ./data
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --extra ui

# Run as a non-root user; /app/.data holds the wallet DB and the chunk index.
RUN useradd --create-home --uid 1000 app && mkdir -p /app/.data && chown -R app:app /app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "sidekick.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
