# DurableAgent

A durable agent runtime built with Python, FastAPI, PostgreSQL, SQLAlchemy 2.0, Alembic, and Docker Compose. LLM calls go through an OpenAI-compatible LLM Gateway configured via environment variables.

## Status: Phase 2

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

Note: Crash recovery/replay, automatic retries, idempotent deduplication, and background workers are deferred to Phase 3.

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
| `WEB_FETCH_ALLOWLIST` | Comma-separated hostnames allowed for `web_fetch` (prefix `.` or `*.` for subdomains) | empty (deny all) |
| `API_PORT` | Host port mapped to API container port `8080` | `8080` |

## Running with Docker Compose

```bash
docker compose up -d --build
```

The API container runs `alembic upgrade head` on startup and serves on `http://localhost:8080` (interactive docs at `http://localhost:8080/docs`).

## Running Tests

Run against PostgreSQL inside Docker Compose:

```bash
docker compose exec -T db psql -U durableagent -d postgres -c "CREATE DATABASE durableagent_test;"
docker compose exec -T -e TEST_DATABASE_URL=postgresql+psycopg://durableagent:durableagent@db:5432/durableagent_test api pytest
docker compose exec -T db psql -U durableagent -d postgres -c "DROP DATABASE durableagent_test;"
```

Or run directly with SQLite (when `TEST_DATABASE_URL` is unset):

```bash
pytest
```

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
