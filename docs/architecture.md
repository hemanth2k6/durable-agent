# DurableAgent Architecture

DurableAgent is a crash-resilient agent runtime built with FastAPI, PostgreSQL 16, SQLAlchemy 2.0, and Alembic. PostgreSQL serves as both the durable execution ledger and the coordination bus between stateless API servers and horizontally scalable worker processes.

## System Overview

```mermaid
flowchart LR
    Client["Client / Timeline UI"] --> API["FastAPI API"]
    API -->|"enqueue / approve / reject / cancel / replay"| PG[("PostgreSQL 16")]
    API -->|"SSE poll / metrics"| PG
    Worker1["Worker Process 1"] -->|"FOR UPDATE SKIP LOCKED"| PG
    Worker2["Worker Process 2"] -->|"FOR UPDATE SKIP LOCKED"| PG
    Worker3["Worker Process N"] -->|"FOR UPDATE SKIP LOCKED"| PG
    Worker1 --> LLM["OpenAI-Compatible LLM Gateway"]
    Worker1 --> Tools["Tool Registry"]
    Tools -->|"side_effecting"| Effects["tool_effects table"]
```

### Core Components

| Component | Module | Responsibility |
| --- | --- | --- |
| API Server | `durableagent/main.py`, `durableagent/api/` | Agent CRUD, run enqueueing, synchronous local execute, HITL approve/reject, cancel, deterministic replay, SSE event streaming, Prometheus `/metrics`, and timeline UI (`/ui`) |
| Worker Pool | `durableagent/worker.py` | Stateless OS processes claiming pending or lease-expired runs via row-level leases and renewing heartbeats in a background thread |
| Agent Runner | `durableagent/runner.py` | Write-ahead step logging, budget enforcement, bounded retries with jitter, approval pauses, cooperative cancellation, lease fencing, step replay, and tracing |
| Tool Registry | `durableagent/tools/` | Decorator-based tool registration, JSON Schema Draft 2020-12 validation, per-tool timeouts, `side_effecting` and `requires_approval` flags |
| Replay Engine | `durableagent/replay.py` | Re-runs terminal runs deterministically from recorded LLM outputs without calling the live gateway or re-executing side-effecting tools |
| Observability | `durableagent/tracing.py`, `durableagent/metrics.py` | OpenTelemetry spans (`trace_id` per run, `span_id` per step) and DB-backed Prometheus exposition across processes |

## Data Model

Migrations `0001` through `0004` define four tables:

- **`agent_definitions`**: System prompt, `allowed_tools` allowlist, `budget` limits (`max_steps`, `max_tokens`, `max_cost_usd`, `max_wall_clock_seconds`), and optional model override.
- **`runs`**: Execution state (`status`), `input`/`output`, `budget_used` (`steps`, `tokens`, `cost_usd`, `elapsed_seconds`), lease metadata (`lease_owner`, `lease_expires_at`, `heartbeat_at`, `lease_takeovers`), retry scheduling (`next_attempt_at`), cancellation (`cancel_requested`), `dead_letter_reason`, `trace_id`, and replay lineage (`replayed_from_run_id`).
- **`steps`**: Ordered execution log with unique constraints on `(run_id, seq)` and `(run_id, idempotency_key)`, `type` (`llm` | `tool`), `input`/`output`, `status`, `attempt`, `span_id`, approval metadata (`approval_status`, `approved_by`, `approval_note`, `approved_at`), `next_retry_at`, and `last_error`.
- **`tool_effects`**: Idempotency ledger keyed by `idempotency_key` (`PK`) recording `claimed`, `completed`, or `failed` outcomes for side-effecting tools.

## Lease Protocol

Workers coordinate purely through PostgreSQL row-level locks—no external broker (Redis/RabbitMQ) is required.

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
    Note over W1: If W1 wakes up as a zombie
    W1->>PG: UPDATE runs ... WHERE id=R AND lease_owner=W1
    PG-->>W1: 0 rows affected -> LeaseLostError
```

### Claiming (`claim_next_run` & `claim_run_by_id`)

`claim_next_run` selects at most one row ordered by `(created_at, id)` using `SELECT ... FOR UPDATE SKIP LOCKED`:

- A run is claimable when either:
  1. `status = 'pending'`, `cancel_requested = false`, and `next_attempt_at IS NULL OR next_attempt_at <= now`
  2. `status = 'running'`, `lease_expires_at IS NOT NULL`, and `lease_expires_at < now` (expired lease takeover)
- When reclaiming an expired `running` lease, `lease_takeovers` is incremented atomically in the same transaction.
- `claim_run_by_id` (used by `POST /runs/{run_id}/execute`) acquires a blocking `SELECT ... FOR UPDATE` on a specific `pending` run so synchronous API execution cannot race background workers.

### Heartbeat Renewal & Fencing

- **`LeaseHeartbeat`**: Runs a daemon thread on an isolated SQLAlchemy session, calling `renew_lease` every `WORKER_HEARTBEAT_INTERVAL_SECONDS` (validated strictly `< WORKER_LEASE_SECONDS`).
- **Conditional Fencing**: Before and after side effects, step writes, approval pauses, retry scheduling, and run termination, `AgentRunner` checks lease ownership (`_assert_lease_held` / `_assert_lease_and_read_cancel`) and issues conditional updates `WHERE id = :run_id AND lease_owner = :worker_id AND status = 'running'`. If `rowcount != 1`, the worker rolls back and raises `LeaseLostError`, ensuring zombie workers cannot overwrite a reclaimed run's state.

### Run State Machine

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> running: claim_next_run / claim_run_by_id
    pending --> cancelled: POST /cancel
    running --> completed: final LLM response
    running --> pending: retry backoff (next_attempt_at)
    running --> waiting_approval: requires_approval tool
    running --> budget_exceeded: steps / tokens / cost / wall-clock limit
    running --> dead_letter: transient retries exhausted
    running --> cancelled: cancel_requested checkpoint
    running --> failed: non-retryable or ambiguous side-effect error
    waiting_approval --> pending: POST /approve or POST /reject
    waiting_approval --> cancelled: POST /cancel
    completed --> [*]
    failed --> [*]
    cancelled --> [*]
    budget_exceeded --> [*]
    dead_letter --> [*]
```

## Idempotency Guarantees

1. **Deterministic Idempotency Keys**: Every step receives a stable key derived from its run and sequence number: `{run_id}:{seq}:{type}` (unique per run via DB constraint).
2. **Write-Ahead Step Persistence**: Before invoking the LLM Gateway or executing a tool, `AgentRunner` commits a `steps` row (`status = 'running'`). After execution finishes, it updates the row with `output`, `status`, `finished_at`, and `span_id`.
3. **Completed-Step Replay on Resume**: When a new worker takes over an expired lease, `_load_existing_steps` reads all persisted steps ordered by `seq`:
   - `completed` `llm` and `tool` steps are replayed directly into the conversation message history without calling the LLM Gateway or tool again.
   - `rejected` tool steps replay their recorded rejection message.
   - Interrupted `running` `llm` and read-only `tool` steps increment `attempt` and re-execute safely.
4. **Atomic Side-Effect Claiming (`tool_effects`)**: Before executing any tool with `side_effecting=True`, the runner inserts into `tool_effects` using `INSERT ... ON CONFLICT (idempotency_key) DO NOTHING RETURNING idempotency_key`:
   - **Won claim**: Executes the tool and updates `tool_effects` to `completed` (with JSON result) or `failed` (with error payload).
   - **Lost claim + `completed` record**: Recovers the recorded result into `steps` without re-executing the external side effect (handles crashes between effect commit and step update).
   - **Lost claim + `failed` record**: Replays the recorded failure without re-executing.
   - **Lost claim + `claimed` record**: Fails closed with `AmbiguousSideEffectError` rather than risking a duplicate side effect (at-most-once external execution).
5. **Deterministic Debug Replay**: `POST /runs/{run_id}/replay` substitutes `ReplayLLMClient` and `ReplayToolRegistry` (forcing `side_effecting=False` and `requires_approval=False`), returning recorded tool outputs without triggering side effects or calling the live gateway.

## Failure Modes & Mitigations

| Failure Mode | Detection | System Behavior | Outcome / Guarantee |
| --- | --- | --- | --- |
| Worker `SIGKILL` before tool execution | `lease_expires_at < now` | Another worker reclaims run (`lease_takeovers += 1`), replays completed steps, retries interrupted `llm`/read-only step with `attempt + 1` | Completes cleanly; no duplicate completed steps |
| Worker `SIGKILL` after `tool_effects` committed `completed`, before `steps` updated | Expired lease + `ON CONFLICT DO NOTHING` finds `completed` | Resuming worker copies recorded result from `tool_effects` into `steps` without re-running tool | Zero duplicate side effects |
| Worker `SIGKILL` mid side-effecting tool (`tool_effects` stuck in `claimed`) | Expired lease + `ON CONFLICT DO NOTHING` finds `claimed` | Resuming worker fails closed with `AmbiguousSideEffectError` | Prevents duplicate external effects; flags operator review |
| Side-effecting tool timeout | `ToolTimeoutError` | Leaves `tool_effects` in `claimed` and fails run immediately without auto-retry | Never retries an ambiguous side effect blindly |
| Zombie worker after GC pause or network partition | Conditional fencing update returns `0` rows | Raises `LeaseLostError`, rolls back, stops heartbeat | Cannot clobber new owner's state |
| Transient LLM failure (`408`/`409`/`429`/`5xx`, timeout, connection error) | `is_transient_llm_error` | Schedules non-blocking retry via `next_attempt_at` with exponential backoff and symmetric jitter; moves to `dead_letter` when `attempt >= max_attempts` | Resilient to gateway blips without blocking workers |
| Transient read-only tool failure | `is_transient_tool_error` (`side_effecting=False`) | Same bounded backoff + jitter retry policy; `dead_letter` when exhausted | Retries safe tools only |
| Budget or wall-clock overrun | Checked before LLM steps and after tool/LLM updates | Transitions run to terminal `budget_exceeded` and releases lease | Hard cap on steps, tokens, USD cost, and elapsed time |
| Cancellation race while worker runs | `cancel_requested = true` on `runs` | Cooperative check before/after LLM calls and tool steps transitions run to `cancelled`; idle/expired runs cancel immediately | Stops work at the next safe checkpoint |
| Human approval pause | `requires_approval=True` tool | Pauses run in `waiting_approval` and releases lease; `approve` re-enqueues execution, `reject` feeds structured rejection to LLM | Zero worker slots held while waiting on humans |

## Known Design Trade-Offs

- **PostgreSQL Polling**: Workers and SSE streams poll PostgreSQL rather than using `LISTEN/NOTIFY` or a separate message broker. This keeps deployment simple (one stateful dependency) and guarantees crash safety, at the cost of extra read load at high idle fan-out.
- **At-Most-Once Ambiguous Effects**: External APIs without native idempotency keys cannot achieve exact-once execution across arbitrary process kills; DurableAgent deliberately fails closed on unresolved `claimed` records rather than duplicating side effects.
- **Cross-Process Metrics**: `/metrics` queries PostgreSQL on scrape for authoritative counts across all workers, avoiding stale per-process in-memory counters.
- **Mock Outbox**: Built-in `send_email` uses an in-memory outbox for local development and tests; production tools should integrate with an external provider (ideally forwarding `idempotency_key` upstream as well).
