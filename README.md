# DurableAgent

A crash-resilient execution runtime for LLM agents built with Python, FastAPI, PostgreSQL 16, and horizontally scalable worker processes—delivering write-ahead step durability, zombie-worker fencing, idempotent side-effect protection, hard budget guardrails, and deterministic replay without an external message broker.

---

## Problem

Most AI agent frameworks execute tool-calling loops inside a single process's memory. That breaks down immediately in production:

- **Lost progress on crashes and restarts:** A container kill, OOM, deploy, or network drop mid-run discards prior LLM turns and tool outputs.
- **Duplicate external side effects:** Restarting a failed script from scratch re-executes non-idempotent actions (sending duplicate emails, creating duplicate tickets, or charging twice).
- **Split-brain / zombie workers:** Without lease fencing, a stalled worker resuming after a GC pause or network partition can overwrite state already reclaimed by another worker.
- **Runaway cost and latency:** Unbounded retry storms, infinite tool loops, and missing token/USD/wall-clock caps turn transient gateway blips into expensive outages.
- **Blocked compute during human approvals:** Holding a worker thread open while waiting for a human to approve a sensitive tool call starves execution capacity.
- **Unreproducible failures:** Live, non-deterministic LLM responses make debugging production regressions expensive and unreliable.

## Project Statement

DurableAgent treats agent execution as a durable distributed workflow rather than an ephemeral script. PostgreSQL 16 serves as both the **write-ahead execution ledger** and the **worker coordination bus**—removing the operational overhead of Redis, RabbitMQ, or Celery while preserving strong transactional guarantees. Stateless FastAPI servers handle submission, approvals, cancellation, streaming, and replay; independent OS worker processes claim and execute runs using row-level locks, renewable heartbeats, and conditional fencing checks.

---

## Engineering Highlights

- **Crash Recovery Verified Under `SIGKILL` — `1.952 s` takeover, `2.604 s` recovery:** Under real multi-process `SIGKILL` chaos (`lease_seconds=2.0`, `heartbeat=0.5s`, 3 worker processes), a surviving worker reclaimed the expired lease, replayed completed steps from PostgreSQL, and re-executed only the interrupted step (`attempts: {0: 2, 1: 1, 2: 1}`), finishing with `completed` status and `0` duplicate completed steps.
- **Measured Concurrent Throughput — `26.07 runs/s` & `78.21 steps/s` with `0` failures:** Across a 200-run burst (600 persisted steps, 3 real `python -m durableagent.worker` OS processes, PostgreSQL 16, `5 ms` simulated LLM latency), DurableAgent achieved `76.48 ms` p50 / `92.50 ms` p95 execution latency, `0` failed runs, `0` duplicate step sequences, and `0` spurious lease takeovers.
- **At-Most-Once Side-Effect Protection (Fail-Closed):** Side-effecting tools atomically claim a deterministic `idempotency_key` in `tool_effects` (`INSERT ... ON CONFLICT DO NOTHING`) before executing. If a worker crashes after committing `completed` but before updating `steps`, the next worker recovers the saved result without re-running the tool; if stuck in `claimed` (mid-flight kill or timeout), it fails closed with `AmbiguousSideEffectError` instead of risking a duplicate external action.
- **Zero-Broker Horizontal Scaling & Zombie-Worker Fencing:** Workers coordinate purely via PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED`. A background `LeaseHeartbeat` daemon thread renews leases on an isolated SQLAlchemy session, while conditional updates (`WHERE id = :run_id AND lease_owner = :worker_id AND status = 'running'`) reject stale writes from partitioned or paused workers (`LeaseLostError`).
- **Bounded Cost, Retries & Dead-Lettering:** Transient LLM errors (`408`/`409`/`429`/`5xx`, timeouts, connection drops) and transient read-only tool errors reschedule non-blockingly via `next_attempt_at` using exponential backoff with symmetric jitter, routing exhausted failures to `dead_letter`. Side-effecting tools are never auto-retried. Hard limits enforce `max_steps`, `max_tokens`, `max_cost_usd`, and `max_wall_clock_seconds` (preserving original `started_at` across lease takeovers) with terminal `budget_exceeded` transitions.
- **Non-Blocking Human-in-the-Loop Approvals & Cooperative Cancellation:** Tools flagged `requires_approval=True` pause runs in `waiting_approval` and release their worker lease immediately—holding zero worker slots while awaiting humans. `POST /approve` resumes the validated step; `POST /reject` feeds a structured rejection back to the LLM; `POST /cancel` stops idle/paused/expired runs immediately and signals active workers via `cancel_requested` checkpoints.
- **Deterministic Replay & Cross-Process Observability:** `POST /runs/{run_id}/replay` re-executes any terminal run from recorded LLM outputs without calling the live gateway or triggering side effects, returning `matched_status`, `matched_output`, and field-level `step_diffs`. OpenTelemetry traces persist `trace_id` per run (continued across worker takeovers) and `span_id` per step, paired with PostgreSQL-backed Prometheus `/metrics`, cross-process SSE streaming (`/runs/{run_id}/events`), and a zero-build timeline UI (`/ui`).
- **Security-Minded Tool Sandbox & Production Packaging:** Built-in tools enforce Draft 2020-12 JSON Schema validation at both registration and call time, AST-based arithmetic evaluation (no `eval`, bounded depth and exponent), and host-allowlisted `web_fetch` (default deny-all, redirects disabled, embedded credentials rejected). Ships with 55 automated tests across 10 modules (including 4 real multi-process PostgreSQL `SIGKILL` chaos and `SKIP LOCKED` race tests), `ruff` linting, a multi-stage non-root `Dockerfile`, and an Azure deployment guide documenting Free Tier vCPU-s and connection-pool limits.

---

## Tech Stack

| Layer | Technology | Role & Design Rationale |
| --- | --- | --- |
| API & Streaming | Python 3.11+ (`3.12-slim`), FastAPI, Uvicorn | Typed Pydantic v2 contracts, dependency injection, OpenAPI docs, and SSE streaming |
| State, Queue & Ledger | PostgreSQL 16, SQLAlchemy 2.0, `psycopg` v3, Alembic | Single stateful dependency powering durable logs, `JSONB` payloads, `CHECK`/`UNIQUE` invariants, `SKIP LOCKED` queueing, and `ON CONFLICT` idempotency |
| LLM Integration | `openai` SDK (OpenAI-compatible base URL) | Provider-agnostic gateway client (OpenAI, Gemini OpenAI-compat, LiteLLM, self-hosted gateways) configured via env vars |
| Tool Safety | `jsonschema` (Draft 2020-12), `httpx`, `ast`, `ThreadPoolExecutor` | Strict schema validation, allowlisted HTTP fetches, `eval`-free arithmetic, and per-tool execution timeouts |
| Observability | OpenTelemetry API/SDK, `prometheus-client`, SSE | Run-level `trace_id` / step-level `span_id` continuity, authoritative DB-scraped Prometheus metrics across workers, live event stream |
| UI | Self-contained HTML/CSS/JS (`/ui`) | Zero-build run timeline with live SSE updates, cost/latency inspection, Replay, Approve/Reject, and Cancel actions |
| Packaging & QA | Docker (multi-stage, non-root), Docker Compose, `pytest`, `ruff` | Separates minimal `runtime` image from `dev` tooling; enforces `E, F, I, B, UP` lint rules and multi-process chaos testing |

---

## System Design & Architecture

### Component Topology

```mermaid
flowchart LR
    Client["Client / Timeline UI (/ui)"] --> API["FastAPI API"]
    API -->|"enqueue / approve / reject / cancel / replay"| PG[("PostgreSQL 16")]
    API -->|"SSE poll / Prometheus scrape"| PG
    W1["Worker Process 1"] -->|"FOR UPDATE SKIP LOCKED"| PG
    W2["Worker Process 2"] -->|"FOR UPDATE SKIP LOCKED"| PG
    WN["Worker Process N"] -->|"FOR UPDATE SKIP LOCKED"| PG
    W1 --> LLM["OpenAI-Compatible LLM Gateway"]
    W1 --> Tools["Tool Registry"]
    Tools -->|"side_effecting=True"| Effects["tool_effects Ledger"]
```

### Lease Acquisition, Heartbeat & Zombie Fencing

Stateless workers poll `runs` with `SELECT ... FOR UPDATE SKIP LOCKED` ordered by `(created_at, id)`, claiming either a ready `pending` run (not cancelled, `next_attempt_at` elapsed) or a `running` run whose `lease_expires_at < now` (atomically incrementing `lease_takeovers`).

```mermaid
sequenceDiagram
    participant W1 as Worker 1
    participant PG as PostgreSQL (runs)
    participant W2 as Worker 2
    W1->>PG: SELECT ... FOR UPDATE SKIP LOCKED
    PG-->>W1: Run R (lease_owner=W1, lease_expires_at=now+L)
    loop Every heartbeat_interval (< L)
        W1->>PG: UPDATE runs SET heartbeat_at=now, lease_expires_at=now+L WHERE id=R AND lease_owner=W1 AND status='running'
    end
    Note over W1: SIGKILL / crash / network partition
    Note over PG: lease_expires_at < now
    W2->>PG: SELECT ... FOR UPDATE SKIP LOCKED
    PG-->>W2: Run R (lease_owner=W2, lease_takeovers += 1)
    Note over W1: If W1 resumes as a zombie
    W1->>PG: UPDATE runs ... WHERE id=R AND lease_owner=W1 AND status='running'
    PG-->>W1: 0 rows affected -> rollback + LeaseLostError
```

`LeaseHeartbeat` executes renewals on a dedicated SQLAlchemy session inside a daemon thread (`WORKER_HEARTBEAT_INTERVAL_SECONDS < WORKER_LEASE_SECONDS`). Before and after LLM calls, tool executions, effect claims, approval pauses, retry scheduling, and run finalization, `AgentRunner` verifies lease ownership (`rowcount == 1`), rolling back and raising `LeaseLostError` on ownership loss.

### Run State Machine

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> running: worker claim / sync execute
    pending --> cancelled: POST /cancel
    running --> completed: final LLM response
    running --> pending: transient retry (next_attempt_at)
    running --> waiting_approval: requires_approval tool
    running --> budget_exceeded: step / token / cost / wall-clock cap
    running --> dead_letter: retries exhausted
    running --> cancelled: cancel_requested checkpoint
    running --> failed: non-retryable or ambiguous side effect
    waiting_approval --> pending: POST /approve or POST /reject
    waiting_approval --> cancelled: POST /cancel
    completed --> [*]
    failed --> [*]
    cancelled --> [*]
    budget_exceeded --> [*]
    dead_letter --> [*]
```

### Data Model

Managed through Alembic migrations `0001`–`0004`:

| Table | Purpose | Key Constraints & Columns |
| --- | --- | --- |
| `agent_definitions` | Reusable agent specs | `system_prompt`, `allowed_tools` (`JSONB`), `budget` (`max_steps`, `max_tokens`, `max_cost_usd`, `max_wall_clock_seconds`), optional `model` override |
| `runs` | Queue, lease & lifecycle state | `CHECK` on 8 statuses, `budget_used`, `lease_owner`, `lease_expires_at`, `heartbeat_at`, `lease_takeovers`, `next_attempt_at`, `cancel_requested`, `dead_letter_reason`, `trace_id`, `replayed_from_run_id` |
| `steps` | Write-ahead execution log | `UNIQUE(run_id, seq)`, `UNIQUE(run_id, idempotency_key)`, `CHECK` on type (`llm` \| `tool`), status, `seq >= 0`, `attempt >= 1`, `span_id`, approval metadata, `next_retry_at`, `last_error` |
| `tool_effects` | Side-effect idempotency ledger | `idempotency_key` (`PK`), `run_id`, `step_id`, `tool_name`, `status` (`claimed` \| `completed` \| `failed`), JSON `result` |

### Failure Modes & Guarantees

| Failure Mode | Detection | Recovery Behavior | Guarantee |
| --- | --- | --- | --- |
| Worker `SIGKILL` before tool execution | `lease_expires_at < now` | Next worker increments `lease_takeovers`, replays `completed` steps, retries interrupted `llm`/read-only step with `attempt + 1` | No duplicate completed steps |
| Worker `SIGKILL` after `tool_effects` committed `completed`, before `steps` updated | Expired lease + `ON CONFLICT DO NOTHING` finds `completed` | Copies recorded effect result into `steps` without re-invoking the tool | Zero duplicate side effects |
| Worker `SIGKILL` mid side-effecting tool (`tool_effects` stuck in `claimed`) | Expired lease + `ON CONFLICT DO NOTHING` finds `claimed` | Fails run closed with `AmbiguousSideEffectError` | Prevents duplicate external execution; surfaces for operator review |
| Side-effecting tool timeout | `ToolTimeoutError` | Leaves `tool_effects` in `claimed` and fails immediately without retry | Never blindly retries ambiguous actions |
| Zombie worker after GC pause or partition | Conditional `UPDATE` affects `0` rows | Rolls back, stops heartbeat, raises `LeaseLostError` | Cannot clobber reclaimed run state |
| Transient LLM or read-only tool failure | Error classifier (`408`/`409`/`429`/`5xx`, timeouts, transport errors) | Schedules non-blocking retry via `next_attempt_at` with exponential backoff + jitter; transitions to `dead_letter` at `max_attempts` | Resilient without stalling worker pool |
| Budget or wall-clock overrun | Checked before new LLM steps and after step updates | Transitions to `budget_exceeded` and releases lease | Hard cap on steps, tokens, USD, and elapsed time |

### Notable Implementation Details

- **Vendor extension fidelity on tool calls:** Serialized `tool_calls` preserve provider-specific `extra_content` payloads (e.g., Gemini's `extra_content.google.thought_signature`), ensuring multi-turn resumption works cleanly across heterogeneous OpenAI-compatible gateways.
- **Authoritative cross-process metrics:** `/metrics` collects `durableagent_runs_by_status`, `durableagent_step_duration_seconds`, `durableagent_retries_total`, and `durableagent_lease_takeovers_total` directly from PostgreSQL on scrape—eliminating stale per-worker in-memory counters.
- **Fresh approval attempt accounting & wall-clock continuity:** Resuming an approved tool step keeps `attempt = 1` instead of penalizing it as a retry, and lease takeovers preserve the original `started_at` timestamp so `max_wall_clock_seconds` cannot be bypassed by crashes.
- **Honest production trade-offs:**
  - *PostgreSQL polling* keeps deployment to one stateful dependency at the cost of extra read traffic at very high idle fan-out (compared to `LISTEN/NOTIFY` or a dedicated broker).
  - *Fail-closed ambiguous effects* acknowledge that exact-once execution across arbitrary external APIs without upstream idempotency keys is impossible; DurableAgent chooses safety over silent duplication.
  - *Built-in `send_email`* writes to an in-memory mock outbox for local development and tests; production tools should integrate with a real provider and forward `idempotency_key` upstream.

For full protocol details, see [docs/architecture.md](docs/architecture.md).

---

## Benchmarks

Measured in Docker Compose against PostgreSQL 16 with **3 real `python -m durableagent.worker` OS processes** and the embedded local OpenAI-compatible mock gateway in [scripts/load_test.py](scripts/load_test.py) (2 LLM turns + 1 `calculator` tool call = 3 persisted steps per run, `5 ms` simulated LLM latency per turn). Production throughput with a live LLM gateway will be bounded by gateway latency and rate limits.

### Concurrent Throughput (200 runs, 3 workers, 600 steps)

| Metric | Value |
| --- | --- |
| Wall-clock time | `7.671 s` |
| Run throughput | `26.07 runs/s` |
| Step throughput | `78.21 steps/s` |
| Completed / failed | `200 / 0` |
| Duplicate step sequences / lease takeovers | `0 / 0` |
| Execution latency (`started_at` -> `finished_at`) | min `70.29 ms`, p50 `76.48 ms`, p95 `92.50 ms`, p99 `694.41 ms`, max `737.55 ms` |
| End-to-end latency (`created_at` -> `finished_at`, 200-run burst) | min `1742.11 ms`, p50 `4665.76 ms`, p95 `7338.29 ms`, p99 `7540.21 ms`, max `7620.92 ms` |

### Worker Crash Recovery (`SIGKILL` mid-LLM call, 3 workers)

Config: `lease_seconds=2.0`, `heartbeat_interval_seconds=0.5`, `poll_interval_seconds=0.05`.

| Metric | Value |
| --- | --- |
| Killed worker -> takeover worker | `lt-rec-1` -> `lt-rec-0` |
| Kill -> lease takeover | `1.952 s` |
| Kill -> run completion | `2.604 s` |
| `lease_takeovers` | `1` |
| Final status / completed steps | `completed` / `3` |
| Step attempts by `seq` | `{0: 2, 1: 1, 2: 1}` (interrupted step 0 retried; steps 1–2 ran once) |

### Reproduce Benchmarks

```bash
docker compose exec -T db psql -U durableagent -d durableagent -c "CREATE DATABASE durableagent_loadtest;"
docker compose exec -T -e DATABASE_URL=postgresql+psycopg://durableagent:durableagent@db:5432/durableagent_loadtest api alembic upgrade head
docker compose exec -T -e DATABASE_URL=postgresql+psycopg://durableagent:durableagent@db:5432/durableagent_loadtest api python scripts/load_test.py --runs 200 --workers 3 --llm-latency-ms 5
docker compose exec -T db psql -U durableagent -d durableagent -c "DROP DATABASE durableagent_loadtest;"
```

---

## API Reference

| Method & Path | Purpose |
| --- | --- |
| `GET /health` | Liveness probe |
| `GET /ready` | Readiness probe (verifies PostgreSQL connectivity) |
| `GET /metrics` | Prometheus exposition endpoint (DB-backed) |
| `GET /` \| `GET /ui` | Self-contained run timeline UI with live SSE updates |
| `POST /agents` | Create an agent definition (`system_prompt`, `allowed_tools`, `budget`, `model`) |
| `GET /agents` | List agent definitions |
| `GET /agents/{agent_id}` | Fetch an agent definition |
| `GET /tools` | List registered tools, JSON Schemas, timeouts, `side_effecting`, and `requires_approval` flags |
| `POST /runs` | Enqueue a `pending` run for background workers |
| `GET /runs` | List runs (filterable by `agent_definition_id` and `status`) |
| `GET /runs/{run_id}` | Fetch run metadata and ordered execution steps (including `latency_ms` and `cost_usd`) |
| `POST /runs/{run_id}/execute` | Claim and execute a `pending` run synchronously via row-level lock (`409` if not `pending`) |
| `POST /runs/{run_id}/approve` | Approve a paused `waiting_approval` step and re-enqueue the run |
| `POST /runs/{run_id}/reject` | Reject a paused step and re-enqueue so the LLM receives structured rejection context |
| `POST /runs/{run_id}/cancel` | Cancel immediately if idle/paused/expired, or flag `cancel_requested` on an active run |
| `POST /runs/{run_id}/replay` | Deterministically replay a terminal run (`execute_readonly_tools: false` by default) and return `step_diffs` |
| `GET /runs/{run_id}/events` | Stream `run.status`, `step.updated`, and `run.done` over Server-Sent Events (`text/event-stream`) |

Interactive OpenAPI docs are served at `http://localhost:8080/docs`.

---

## Quickstart

### 1. Configure Environment & Start Services

```bash
cp .env.example .env
# Edit .env with your OpenAI-compatible LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL
# (.env.example includes a ready-to-edit Google Gemini OpenAI-compatible endpoint.)

docker compose up -d --build
```

The API container automatically runs `alembic upgrade head` on startup and listens on `http://localhost:8080` (timeline UI at `http://localhost:8080/ui`). Scale workers horizontally with:

```bash
docker compose up -d --scale worker=3
```

### 2. Example Workflow

Built-in registered tools are `calculator` (read-only), `web_fetch` (read-only, allowlisted via `WEB_FETCH_ALLOWLIST`), and `send_email` (side-effecting mock requiring approval by default).

```bash
# Create an agent definition
curl -X POST http://localhost:8080/agents \
  -H "Content-Type: application/json" \
  -d '{
    "name": "ops-assistant",
    "system_prompt": "Answer clearly and use tools when needed.",
    "allowed_tools": ["calculator", "web_fetch", "send_email"],
    "budget": {
      "max_steps": 10,
      "max_tokens": 25000,
      "max_cost_usd": 0.5,
      "max_wall_clock_seconds": 120
    }
  }'

# Enqueue a run for background workers (replace AGENT_ID)
curl -X POST http://localhost:8080/runs \
  -H "Content-Type: application/json" \
  -d '{
    "agent_definition_id": "AGENT_ID",
    "input": {"prompt": "Compute (184 * 27) + 92 and summarize the result."}
  }'

# Stream live status and step updates over SSE (replace RUN_ID)
curl -N http://localhost:8080/runs/RUN_ID/events

# Inspect full run and ordered steps
curl http://localhost:8080/runs/RUN_ID

# Deterministically replay a completed run without calling the LLM gateway
curl -X POST http://localhost:8080/runs/RUN_ID/replay \
  -H "Content-Type: application/json" \
  -d '{"execute_readonly_tools": false}'
```

For synchronous local debugging without waiting for a worker, call `POST /runs/RUN_ID/execute` on a `pending` run.

### 3. Tests & Linting

Run the full suite (55 tests across 10 modules, including real multi-process `SIGKILL` chaos tests and concurrent `SKIP LOCKED` race tests) against PostgreSQL 16 inside Docker Compose:

```bash
docker compose exec -T api ruff check .
docker compose exec -T db psql -U durableagent -d postgres -c "CREATE DATABASE durableagent_test;"
docker compose exec -T -e TEST_DATABASE_URL=postgresql+psycopg://durableagent:durableagent@db:5432/durableagent_test api pytest
docker compose exec -T db psql -U durableagent -d postgres -c "DROP DATABASE durableagent_test;"
```

Or run unit/API/replay tests directly against SQLite (when `TEST_DATABASE_URL` is unset):

```bash
pytest
```

---

## Configuration Reference

Settings are loaded from environment variables / `.env` via [durableagent/config.py](durableagent/config.py):

| Variable | Description | Default |
| --- | --- | --- |
| `DATABASE_URL` | SQLAlchemy connection string | `postgresql+psycopg://durableagent:durableagent@localhost:5432/durableagent` |
| `LLM_BASE_URL` | OpenAI-compatible gateway base URL | `http://localhost:8000/v1` (`http://host.docker.internal:8000/v1` in Compose) |
| `LLM_API_KEY` | API key for the LLM gateway | `replace-with-your-gateway-key` |
| `LLM_MODEL` | Default model identifier | `gpt-4o-mini` |
| `LLM_TIMEOUT_SECONDS` | Gateway request timeout (seconds) | `60.0` |
| `LLM_INPUT_COST_PER_1K_USD` | Prompt token pricing per 1k tokens for budget tracking | `0.0` |
| `LLM_OUTPUT_COST_PER_1K_USD` | Completion token pricing per 1k tokens for budget tracking | `0.0` |
| `LLM_RETRY_MAX_ATTEMPTS` | Max attempts for transient LLM errors before `dead_letter` | `3` |
| `TOOL_RETRY_MAX_ATTEMPTS` | Max attempts for transient read-only tool errors before `dead_letter` | `3` |
| `RETRY_BASE_DELAY_SECONDS` | Initial exponential backoff delay (seconds) | `0.5` |
| `RETRY_MAX_DELAY_SECONDS` | Maximum backoff delay cap (seconds) | `30.0` |
| `RETRY_JITTER_RATIO` | Symmetric jitter ratio in `[0, 1]` | `0.2` |
| `WEB_FETCH_ALLOWLIST` | Comma-separated allowed hostnames for `web_fetch` (prefix `.` or `*.` for subdomains) | empty (deny all) |
| `WORKER_ID` | Optional explicit worker ID | auto-generated |
| `WORKER_POLL_INTERVAL_SECONDS` | Poll interval when no runs are claimable | `0.5` |
| `WORKER_LEASE_SECONDS` | Lease TTL before another worker may reclaim a run | `30.0` |
| `WORKER_HEARTBEAT_INTERVAL_SECONDS` | Heartbeat renewal interval (must be `< WORKER_LEASE_SECONDS`) | `5.0` |
| `OTEL_SERVICE_NAME` | OpenTelemetry service name | `durableagent` |
| `OTEL_EXPORTER` | Trace exporter (`none` or `console`) | `none` |
| `API_PORT` | Host port mapped to container port `8080` (Compose) | `8080` |

---

## Documentation & Deployment

- **Architecture & Protocol Deep Dive:** [docs/architecture.md](docs/architecture.md)
- **Azure Deployment Guide:** [docs/deploy-azure.md](docs/deploy-azure.md) — Azure Container Apps (Consumption plan) + PostgreSQL Flexible Server (`Standard_B1ms`), including `180,000 vCPU-s/mo` free-grant math for always-on workers and the `35`-connection pool limit
- **Load & Crash-Recovery Benchmark Script:** [scripts/load_test.py](scripts/load_test.py)
- **Container Build:** [Dockerfile](Dockerfile) — default `runtime` stage runs as non-root `appuser` without `pytest`, `ruff`, or `tests/`
- **Project & Lint Configuration:** [pyproject.toml](pyproject.toml)
