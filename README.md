# DurableAgent

A durable agent runtime built with Python, FastAPI, PostgreSQL, SQLAlchemy 2.0, Alembic, and Docker Compose. LLM calls go through an OpenAI-compatible LLM Gateway configured via environment variables.

## Status: Phase 6 (Complete)

Implemented in Phase 1:

- **Database models & initial Alembic migration** (`0001_initial_schema`)
  - `AgentDefinition`: `id`, `name`, `description`, `system_prompt`, `allowed_tools`, `budget`, `model`, timestamps
  - `Run`: `id`, `agent_definition_id`, `status`, `input`, `output`, `budget_used`, `error`, `started_at`, `finished_at`, timestamps
  - `Step`: `id`, `run_id`, `seq`, `type` (`llm` | `tool`), `input`, `output`, `status`, `attempt`, `idempotency_key`, `started_at`, `finished_at`, `created_at`
  - Check constraints for valid statuses, step types, `seq >= 0`, and `attempt >= 1`
  - Unique constraints on `(run_id, seq)` and `(run_id, idempotency_key)`
- **OpenAI-compatible LLM Gateway client** (`durableagent/llm.py`)
  - Configured via `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, and `LLM_TIMEOUT_SECONDS`
- **FastAPI endpoints**
  - `GET /health` — liveness probe
  - `GET /ready` — readiness probe (checks database connectivity)
  - `POST /agents` — create an agent definition
  - `GET /agents` — list agent definitions
  - `GET /agents/{agent_id}` — fetch an agent definition
  - `POST /runs` — create a `pending` run for an agent definition
  - `GET /runs` — list runs (optional `agent_definition_id` and `status` filters)
  - `GET /runs/{run_id}` — fetch run details including ordered `steps`

Implemented in Phase 2:

- **Tool registry** (`durableagent/tools/registry.py`)
  - Decorator-based registration (`@registry.register(...)`)
  - JSON Schema (Draft 2020-12) validation for both registration and call arguments
  - Per-tool execution timeouts
  - `side_effecting` flag distinguishing read-only vs. side-effecting tools
- **Sample tools** (`durableagent/tools/builtin.py`)
  - `web_fetch` (read-only) — HTTP(S) fetch restricted by `WEB_FETCH_ALLOWLIST` with redirects disabled and body truncation
  - `calculator` (read-only) — AST-based arithmetic evaluator (no `eval`)
  - `send_email` (side-effecting) — mock email sender recording messages in an in-memory outbox
- **Agent execution loop** (`durableagent/runner.py`)
  - Calls the LLM Gateway with OpenAI-compatible tool definitions filtered to `allowed_tools`
  - Parses tool calls, validates permissions and JSON-schema arguments, executes tools, appends tool results, and repeats until a final answer or `max_steps`
  - Writes every `llm` and `tool` step to the `steps` table **before** (`status=running`) and **after** (`completed` or `failed`) execution
- **New endpoints**
  - `GET /tools` — list registered tools, schemas, timeouts, and `side_effecting` flags
  - `POST /runs/{run_id}/execute` — execute a `pending` run synchronously (returns `409` if not `pending`)

Implemented in Phase 3:

- **Worker processes & row-level leases** (`durableagent/worker.py`, migration `0002_leases_and_effects`)
  - Separate `worker` service in Docker Compose (`python -m durableagent.worker`, scalable with `--scale worker=N`)
  - Claims `pending` runs and expired `running` leases with PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED`
  - `LeaseHeartbeat` background daemon thread renews `heartbeat_at` and `lease_expires_at` on a separate DB session and detects lease loss
  - Fencing checks on step commits, tool claims, and run finalization prevent zombie workers from overwriting a reclaimed run
  - `POST /runs/{run_id}/execute` now acquires a row-level lease via `SELECT ... FOR UPDATE` so it cannot race background workers
- **Step replay & idempotent side effects** (`durableagent/runner.py`, `tool_effects` table)
  - Resuming workers replay completed `llm` and `tool` steps from the DB without re-executing them
  - Crashed in-flight `llm` and read-only `tool` steps increment `attempt` and retry safely
  - Side-effecting tools atomically claim `idempotency_key` in `tool_effects` (`ON CONFLICT DO NOTHING`) before executing: completed effects are recovered without re-execution, and unresolved `claimed` effects fail closed (`AmbiguousSideEffectError`) instead of duplicating side effects
- **Chaos tests** (`tests/test_chaos.py`)
  - Real multi-process `SIGKILL` tests against PostgreSQL 16 verifying mid-run crash recovery, effect-log recovery before step completion, fail-closed handling on mid-side-effect kills, and concurrent `SKIP LOCKED` races

Implemented in Phase 4:

- **Per-run budget & wall-clock limits** (`budget_exceeded`, migration `0003_budget_retry_approval`)
  - Enforces `max_steps`, `max_tokens`, `max_cost_usd` (configurable per-1k token pricing or gateway-reported `usage.cost`/`cost_usd`), and `max_wall_clock_seconds`
  - Tracks `elapsed_seconds` in `budget_used` alongside `steps`, `tokens`, and `cost_usd`
  - Transitions cleanly to terminal status `budget_exceeded` and releases leases
- **Retry policies with exponential backoff & jitter + dead-letter** (`durableagent/retry.py`)
  - Bounded `RetryPolicy` with symmetric jitter for transient LLM failures (`408`/`409`/`429`/`5xx`, connection/timeout errors) and transient read-only tool failures (`ToolTimeoutError`, transport/timeout errors)
  - Side-effecting tools are never automatically retried after claiming an idempotency key
  - Schedules non-blocking retries using `runs.next_attempt_at` and `steps.next_retry_at` (`claim_next_run` skips runs until backoff expires); moves runs/steps to `dead_letter` once `max_attempts` is exhausted
- **Human-in-the-loop approvals** (`requires_approval`, `waiting_approval`)
  - Tools marked `requires_approval=True` (enabled by default on `send_email`) pause the run in `waiting_approval` and release the worker lease after validating permissions and arguments
  - `POST /runs/{run_id}/approve` records approver metadata and re-enqueues the run to execute the approved step
  - `POST /runs/{run_id}/reject` records rejection metadata, marks the step `rejected`, and re-enqueues the run so the LLM receives the structured rejection
- **Cancellation** (`POST /runs/{run_id}/cancel`)
  - Immediately cancels `pending`, `waiting_approval` (marking the waiting step `skipped`), or lease-expired `running` runs
  - Sets `cancel_requested=true` on actively leased `running` runs for cooperative cancellation at the next runner checkpoint

Implemented in Phase 5:

- **SSE run event streaming** (`GET /runs/{run_id}/events`)
  - Streams `run.status`, `step.updated` (with `latency_ms`, `cost_usd`, `span_id`, `input`, `output`), and `run.done` events over `text/event-stream`
  - Works across separate `api` and `worker` processes by polling PostgreSQL with a short-lived session per tick
- **OpenTelemetry tracing** (`durableagent/tracing.py`, migration `0004_observability_and_replay`)
  - One trace per run (`durableagent.run` persisted in `runs.trace_id`) and one child span per step (`durableagent.step.llm`, `durableagent.step.tool` persisted in `steps.span_id`)
  - Resumed workers continue under the same `trace_id`; replay traces link back to the source run's trace
- **Deterministic replay endpoint** (`POST /runs/{run_id}/replay`)
  - Re-runs any terminal run from recorded LLM outputs without calling the live LLM Gateway and without re-executing side-effecting tools (optional `execute_readonly_tools: true` to test read-only tool changes)
  - Persists the new replay run with `replayed_from_run_id` and returns `matched_status`, `matched_output`, and `step_diffs`
- **Prometheus metrics** (`GET /metrics`, `durableagent/metrics.py`)
  - Exposes `durableagent_runs_by_status`, `durableagent_step_duration_seconds`, `durableagent_retries_total`, and `durableagent_lease_takeovers_total` computed authoritatively from the database
- **Minimal run timeline UI** (`GET /`, `GET /ui`, `durableagent/ui.py`)
  - Self-contained HTML/JS timeline showing step inputs/outputs, cost, latency, trace/span IDs, SSE live updates, Replay, Approve/Reject, and Cancel actions

Implemented in Phase 6:

- **Load & recovery benchmark** ([scripts/load_test.py](scripts/load_test.py))
  - Spawns real `python -m durableagent.worker` OS processes against PostgreSQL 16 and an embedded OpenAI-compatible mock HTTP gateway
  - Measures 200-run concurrent throughput (`FOR UPDATE SKIP LOCKED`), step/run latencies, and `SIGKILL` lease-takeover recovery time
- **Architecture documentation** ([docs/architecture.md](docs/architecture.md))
  - Covers component topology, `SELECT ... FOR UPDATE SKIP LOCKED` lease protocol, heartbeat fencing, run state machine, write-ahead + `tool_effects` idempotency guarantees, and failure modes
- **Production Dockerfile & Azure free-tier deploy guide** ([Dockerfile](Dockerfile), [.dockerignore](.dockerignore), [docs/deploy-azure.md](docs/deploy-azure.md))
  - Multi-stage non-root Dockerfile whose default `runtime` stage excludes `pytest`, `ruff`, and `tests/` (`dev` target used by Docker Compose)
  - Azure CLI guide for Azure Database for PostgreSQL Flexible Server (`Standard_B1ms` 12-month free tier) + Azure Container Apps Consumption plan (with free-grant math for always-on workers and 35-connection pool limits)
- **Linting** (`ruff check .` configured in [pyproject.toml](pyproject.toml))

Note: `POST /runs` enqueues a `pending` run for worker processes to pick up; `POST /runs/{run_id}/execute` remains available for synchronous local execution.

## Configuration

Copy `.env.example` to `.env` and configure your LLM Gateway connection:

```bash
cp .env.example .env
```

Key environment variables:

| Variable | Description | Default |
| --- | --- | --- |
| `DATABASE_URL` | SQLAlchemy connection string | `postgresql+psycopg://durableagent:durableagent@localhost:5432/durableagent` |
| `LLM_BASE_URL` | OpenAI-compatible gateway base URL | `http://host.docker.internal:8000/v1` |
| `LLM_API_KEY` | API key for the LLM gateway | `replace-with-your-gateway-key` |
| `LLM_MODEL` | Default model name | `gpt-4o-mini` |
| `LLM_TIMEOUT_SECONDS` | Request timeout in seconds | `60` |
| `LLM_INPUT_COST_PER_1K_USD` | Prompt token cost per 1k tokens for budget tracking | `0.0` |
| `LLM_OUTPUT_COST_PER_1K_USD` | Completion token cost per 1k tokens for budget tracking | `0.0` |
| `LLM_RETRY_MAX_ATTEMPTS` | Max attempts for transient LLM failures before `dead_letter` | `3` |
| `TOOL_RETRY_MAX_ATTEMPTS` | Max attempts for transient read-only tool failures before `dead_letter` | `3` |
| `RETRY_BASE_DELAY_SECONDS` | Initial exponential backoff delay | `0.5` |
| `RETRY_MAX_DELAY_SECONDS` | Maximum backoff delay cap | `30` |
| `RETRY_JITTER_RATIO` | Symmetric jitter ratio in `[0, 1]` | `0.2` |
| `WEB_FETCH_ALLOWLIST` | Comma-separated hostnames allowed for `web_fetch` (prefix `.` or `*.` for subdomains) | empty (deny all) |
| `OTEL_SERVICE_NAME` | OpenTelemetry service name | `durableagent` |
| `OTEL_EXPORTER` | OpenTelemetry exporter (`none` or `console`) | `none` |
| `WORKER_ID` | Optional explicit worker ID (auto-generated if empty) | auto |
| `WORKER_POLL_INTERVAL_SECONDS` | Poll interval when idle | `0.5` |
| `WORKER_LEASE_SECONDS` | Lease duration before another worker can reclaim a run | `30` |
| `WORKER_HEARTBEAT_INTERVAL_SECONDS` | Heartbeat renewal interval (must be `< WORKER_LEASE_SECONDS`) | `5` |
| `API_PORT` | Host port mapped to API container port `8080` | `8080` |

## Running with Docker Compose

```bash
docker compose up -d --build
```

The API container runs `alembic upgrade head` on startup and serves on `http://localhost:8080` (interactive docs at `http://localhost:8080/docs`).

## Running Tests & Lint

Run against PostgreSQL inside Docker Compose:

```bash
docker compose exec -T api ruff check .
docker compose exec -T db psql -U durableagent -d postgres -c "CREATE DATABASE durableagent_test;"
docker compose exec -T -e TEST_DATABASE_URL=postgresql+psycopg://durableagent:durableagent@db:5432/durableagent_test api pytest
docker compose exec -T db psql -U durableagent -d postgres -c "DROP DATABASE durableagent_test;"
```

Or run directly with SQLite (when `TEST_DATABASE_URL` is unset):

```bash
pytest
```

## Load Test & Recovery Benchmarks

Measured in Docker Compose against PostgreSQL 16 with 3 real `python -m durableagent.worker` OS processes and the embedded local OpenAI-compatible mock gateway (`scripts/load_test.py`, 2 LLM turns + 1 `calculator` tool step = 3 steps per run, `5 ms` simulated LLM latency per turn). Actual throughput with a live LLM gateway will be bounded by gateway latency and rate limits.

Reproduce:

```bash
docker compose exec -T db psql -U durableagent -d durableagent -c "CREATE DATABASE durableagent_loadtest;"
docker compose exec -T -e DATABASE_URL=postgresql+psycopg://durableagent:durableagent@db:5432/durableagent_loadtest api alembic upgrade head
docker compose exec -T -e DATABASE_URL=postgresql+psycopg://durableagent:durableagent@db:5432/durableagent_loadtest api python scripts/load_test.py --runs 200 --workers 3 --llm-latency-ms 5
docker compose exec -T db psql -U durableagent -d durableagent -c "DROP DATABASE durableagent_loadtest;"
```

### Throughput (200 concurrent runs, 3 workers, 600 steps)

| Metric | Value |
| --- | --- |
| Wall-clock time | `7.671 s` |
| Run throughput | `26.07 runs/s` |
| Step throughput | `78.21 steps/s` |
| Completed / failed | `200 / 0` |
| Duplicate step seqs / lease takeovers | `0 / 0` |
| Exec latency (`started_at` -> `finished_at`) | min `70.29 ms`, p50 `76.48 ms`, p95 `92.50 ms`, p99 `694.41 ms`, max `737.55 ms` |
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
| Step attempts by `seq` | `{0: 2, 1: 1, 2: 1}` (in-flight step 0 retried; steps 1–2 ran once) |

## Example Requests

```bash
# Create an agent definition
curl -X POST http://localhost:8080/agents \
  -H "Content-Type: application/json" \
  -d '{
    "name": "research-agent",
    "system_prompt": "Answer clearly and concisely.",
    "allowed_tools": ["web_search"],
    "budget": {"max_steps": 10, "max_tokens": 25000, "max_cost_usd": 0.5}
  }'

# Start a run (replace AGENT_ID)
curl -X POST http://localhost:8080/runs \
  -H "Content-Type: application/json" \
  -d '{
    "agent_definition_id": "AGENT_ID",
    "input": {"prompt": "Summarize durable execution."}
  }'

# Execute a pending run (replace RUN_ID)
curl -X POST http://localhost:8080/runs/RUN_ID/execute

# Fetch run details (replace RUN_ID)
curl http://localhost:8080/runs/RUN_ID

# List registered tools
curl http://localhost:8080/tools
```
