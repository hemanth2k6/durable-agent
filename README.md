# DurableAgent

A crash-resilient execution runtime for LLM agents built with Python, FastAPI, PostgreSQL 16, and horizontally scalable worker processes.

DurableAgent provides write-ahead step durability, lease fencing against zombie workers, idempotent side-effect tracking, hard budget limits, and deterministic replay with no external message broker.

---

## The Problem

In-memory agent loops break under routine production failures:

- Process crashes, OOMs, and redeploys discard prior LLM turns and tool outputs.
- Retrying failed runs from scratch duplicates external side effects (emails, tickets, charges).
- Stalled workers resuming after a pause or partition can overwrite reclaimed run state.
- Unbounded retries and tool loops turn transient API errors into cost spikes.
- Human-in-the-loop approvals block worker capacity while waiting on a response.
- Non-deterministic live LLM calls make production bugs hard to reproduce.

DurableAgent uses PostgreSQL 16 as both the **write-ahead ledger** and the **worker queue**, removing Redis, RabbitMQ, or Celery while preserving transactional guarantees. Stateless FastAPI servers handle submission, approvals, cancellation, replay, and streaming; independent OS worker processes claim and execute runs.

---

## Features

- **Crash-safe write-ahead log.** Persists every LLM and tool turn in `steps` with `UNIQUE(run_id, seq)` and `UNIQUE(run_id, idempotency_key)` so recovered runs replay completed steps instead of restarting.
- **Zero-broker scaling & zombie fencing.** Workers claim jobs with `SELECT ... FOR UPDATE SKIP LOCKED`, renew leases from a daemon `LeaseHeartbeat` thread on a dedicated session, and guard every write with `WHERE id = :run_id AND lease_owner = :worker_id AND status = 'running'` (`LeaseLostError` on loss).
- **Fail-closed side effects.** Side-effecting tools claim a deterministic `idempotency_key` in `tool_effects` (`INSERT ... ON CONFLICT DO NOTHING`). A committed `completed` result is recovered without re-execution; a stale `claimed` entry (mid-flight kill or timeout) fails closed with `AmbiguousSideEffectError` and is never auto-retried.
- **Bounded retries & hard budgets.** Transient LLM (`408`/`409`/`429`/`5xx`, timeouts, transport drops) and read-only tool errors reschedule via `next_attempt_at` with exponential backoff and jitter before moving to `dead_letter`. Enforces `max_steps`, `max_tokens`, `max_cost_usd`, and `max_wall_clock_seconds` (preserving original `started_at` across takeovers) with `budget_exceeded`.
- **Non-blocking approvals & cancellation.** `requires_approval=True` tools pause in `waiting_approval` and release the worker lease immediately. `/approve` resumes with `attempt = 1`; `/reject` feeds structured context back to the LLM; `/cancel` stops idle/paused/expired runs or sets `cancel_requested` checkpoints on active workers.
- **Deterministic replay.** `POST /runs/{run_id}/replay` re-runs any terminal execution from recorded LLM outputs without calling the gateway or triggering side effects, returning `matched_status`, `matched_output`, and `step_diffs`.
- **Sandboxed tools.** Enforces Draft 2020-12 JSON Schema validation at registration and call time, AST-based `calculator` (no `eval`), and allowlisted `web_fetch` (default deny-all, redirects disabled, embedded credentials rejected). Built-in `send_email` uses a mock outbox for local development and tests.
- **Gateway compatibility & observability.** Preserves provider-specific `tool_calls` metadata (e.g., Gemini `extra_content.google.thought_signature`), continues OpenTelemetry `trace_id` across takeovers with per-step `span_id`, and exposes PostgreSQL-backed Prometheus `/metrics`, SSE `/runs/{run_id}/events`, and a zero-build timeline UI (`/ui`).
- **Tested & packaged.** 55 pytest tests across 10 modules (including 4 real multi-process PostgreSQL `SIGKILL` chaos and `SKIP LOCKED` race tests), Ruff linting (`E, F, I, B, UP`), and a multi-stage non-root Docker image.

---

## Benchmarks

Measured in Docker Compose against PostgreSQL 16 with 3 `python -m durableagent.worker` OS processes and the local mock gateway in [`scripts/load_test.py`](scripts/load_test.py) (2 LLM turns + 1 `calculator` call per run, `5 ms` simulated latency per turn). Live throughput depends on upstream gateway latency and rate limits.

| Scenario | Result |
| --- | --- |
| **Throughput (200 runs, 600 steps, 3 workers)** | `26.07 runs/s` · `78.21 steps/s` · `7.671 s` total · `200 / 0` completed/failed · `0` duplicate steps or takeovers |
| **Execution latency (`started_at` → `finished_at`)** | `76.48 ms` p50 · `92.50 ms` p95 · `694.41 ms` p99 (`min 70.29 ms`, `max 737.55 ms`) |
| **Crash recovery (`SIGKILL`, `lease=2.0s`, `heartbeat=0.5s`)** | `1.952 s` takeover (`lt-rec-1` → `lt-rec-0`) · `2.604 s` completion · `lease_takeovers: 1` · `attempts: {0: 2, 1: 1, 2: 1}` |

```bash
docker compose exec -T db psql -U durableagent -d durableagent -c "CREATE DATABASE durableagent_loadtest;"
docker compose exec -T -e DATABASE_URL=postgresql+psycopg://durableagent:durableagent@db:5432/durableagent_loadtest api alembic upgrade head
docker compose exec -T -e DATABASE_URL=postgresql+psycopg://durableagent:durableagent@db:5432/durableagent_loadtest api python scripts/load_test.py --runs 200 --workers 3 --llm-latency-ms 5
docker compose exec -T db psql -U durableagent -d durableagent -c "DROP DATABASE durableagent_loadtest;"
```

---

## Architecture

```mermaid
flowchart LR
    Client["Client / UI (/ui)"] --> API["FastAPI API"]
    API -->|"enqueue / approve / reject / cancel / replay"| PG[("PostgreSQL 16")]
    API -->|"SSE / Prometheus"| PG
    W1["Worker 1"] -->|"FOR UPDATE SKIP LOCKED"| PG
    W2["Worker 2"] -->|"FOR UPDATE SKIP LOCKED"| PG
    WN["Worker N"] -->|"FOR UPDATE SKIP LOCKED"| PG
    W1 --> LLM["OpenAI-Compatible Gateway"]
    W1 --> Tools["Tool Registry"]
    Tools -->|"side_effecting=True"| Effects["tool_effects"]
```

**Schema (Alembic `0001`–`0004`):** `agent_definitions` → `runs` → `steps` (write-ahead log) and `tool_effects` (side-effect idempotency ledger).
**Run states:** `pending`, `running`, `waiting_approval`, `completed`, `failed`, `cancelled`, `budget_exceeded`, `dead_letter`.

**Design trade-offs:** PostgreSQL polling favors a single stateful dependency over higher idle fan-out efficiency (`LISTEN/NOTIFY` or a broker); ambiguous side effects fail closed rather than risking silent duplicates. See [`docs/architecture.md`](docs/architecture.md) for the full fencing and recovery protocol.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| API & Streaming | Python 3.11+ (`3.12-slim`), FastAPI, Uvicorn, Pydantic v2, SSE |
| State, Queue & Ledger | PostgreSQL 16, SQLAlchemy 2.0, `psycopg` v3, Alembic |
| LLM Integration | `openai` SDK (OpenAI-compatible base URL) |
| Tool Safety | `jsonschema` (Draft 2020-12), `httpx`, `ast`, `ThreadPoolExecutor` |
| Observability | OpenTelemetry API/SDK, `prometheus-client` (DB-backed) |
| UI | Vanilla HTML/CSS/JS (`/ui`) |
| Packaging & QA | Docker (multi-stage, non-root), Docker Compose, `pytest`, Ruff |

---

## Quickstart

```bash
cp .env.example .env      # set LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL
docker compose up -d --build
docker compose up -d --scale worker=3
```

The API runs `alembic upgrade head` on startup.

- Timeline UI: `http://localhost:8080/ui`
- OpenAPI docs: `http://localhost:8080/docs`
- Prometheus metrics: `http://localhost:8080/metrics`

All settings (database URL, gateway pricing, retry backoff, `WEB_FETCH_ALLOWLIST`, worker lease/heartbeat intervals, and OpenTelemetry exporter) are documented in [`.env.example`](.env.example) and [`durableagent/config.py`](durableagent/config.py).

### Minimal Workflow

```bash
# Create an agent
curl -X POST http://localhost:8080/agents -H "Content-Type: application/json" -d '{
  "name": "ops-assistant",
  "system_prompt": "Answer clearly and use tools when needed.",
  "allowed_tools": ["calculator", "web_fetch", "send_email"],
  "budget": {"max_steps": 10, "max_tokens": 25000, "max_cost_usd": 0.5, "max_wall_clock_seconds": 120}
}'

# Enqueue a run and stream updates (replace AGENT_ID / RUN_ID)
curl -X POST http://localhost:8080/runs -H "Content-Type: application/json" \
  -d '{"agent_definition_id": "AGENT_ID", "input": {"prompt": "Compute (184 * 27) + 92."}}'
curl -N http://localhost:8080/runs/RUN_ID/events

# Replay deterministically without calling the LLM gateway
curl -X POST http://localhost:8080/runs/RUN_ID/replay -H "Content-Type: application/json" \
  -d '{"execute_readonly_tools": false}'
```

---

## API Reference

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health`, `/ready` | Liveness and PostgreSQL readiness probes |
| `GET` | `/metrics` | DB-backed Prometheus metrics |
| `GET` | `/`, `/ui` | Zero-build run timeline UI |
| `POST/GET` | `/agents`, `/agents/{agent_id}` | Create, list, or fetch agent definitions |
| `GET` | `/tools` | List tools, schemas, timeouts, and safety flags |
| `POST/GET` | `/runs`, `/runs/{run_id}` | Enqueue, list, or inspect runs and steps |
| `POST` | `/runs/{run_id}/execute` | Synchronously execute a `pending` run (`409` otherwise) |
| `POST` | `/runs/{run_id}/approve` | Approve a `waiting_approval` step and re-enqueue |
| `POST` | `/runs/{run_id}/reject` | Reject a paused step with structured feedback to the LLM |
| `POST` | `/runs/{run_id}/cancel` | Cancel immediately or signal `cancel_requested` |
| `POST` | `/runs/{run_id}/replay` | Replay a terminal run and return `step_diffs` |
| `GET` | `/runs/{run_id}/events` | Stream `run.status`, `step.updated`, and `run.done` via SSE |

---

## Testing

```bash
docker compose exec -T api ruff check .
docker compose exec -T db psql -U durableagent -d postgres -c "CREATE DATABASE durableagent_test;"
docker compose exec -T -e TEST_DATABASE_URL=postgresql+psycopg://durableagent:durableagent@db:5432/durableagent_test api pytest
docker compose exec -T db psql -U durableagent -d postgres -c "DROP DATABASE durableagent_test;"
```

For unit, API, and replay tests without PostgreSQL, run `pytest` directly (defaults to SQLite when `TEST_DATABASE_URL` is unset).

---

## Docs

- **Architecture & fencing protocol:** [`docs/architecture.md`](docs/architecture.md)
- **Azure deployment guide:** [`docs/deploy-azure.md`](docs/deploy-azure.md) (Container Apps Consumption + PostgreSQL Flexible Server `Standard_B1ms`, free-grant vCPU-s math, and `35`-connection pool limits)
- **Load & chaos script:** [`scripts/load_test.py`](scripts/load_test.py)
- **Build & packaging:** [`Dockerfile`](Dockerfile) · [`pyproject.toml`](pyproject.toml)
