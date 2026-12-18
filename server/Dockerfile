# Build from the repository root: docker build -t heptapod-gym -f server/Dockerfile .
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# git: Heptapod is a git dependency until its 0.2.0 release.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /app/env
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY server ./server
RUN uv sync --frozen --no-dev

ENV PATH="/app/env/.venv/bin:$PATH"
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
