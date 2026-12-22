# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml ./
COPY durableagent ./durableagent

RUN pip install --upgrade pip && pip install .


FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=8080

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

COPY --from=builder /opt/venv /opt/venv
COPY alembic.ini ./
COPY alembic ./alembic

RUN chown -R appuser:appuser /app /opt/venv
USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8080'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health')"

CMD ["sh", "-c", "exec uvicorn durableagent.main:app --host 0.0.0.0 --port ${PORT:-8080}"]


FROM base AS dev

USER root
COPY pyproject.toml ./
COPY durableagent ./durableagent
COPY tests ./tests
COPY scripts ./scripts

RUN pip install --no-cache-dir ".[dev]" && chown -R appuser:appuser /app /opt/venv
USER appuser


FROM base AS runtime
