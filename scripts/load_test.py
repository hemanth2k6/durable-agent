#!/usr/bin/env python3
"""Load and worker-recovery benchmark against real PostgreSQL and worker processes.

Starts an embedded OpenAI-compatible HTTP mock gateway, launches N real
``python -m durableagent.worker`` subprocesses, and measures:

1. Throughput: M concurrent pending runs (each executing 2 LLM turns + 1 calculator
   tool call = 3 persisted steps per run).
2. Recovery time: SIGKILLs the worker actively executing a run mid-LLM-call and
   measures kill-to-takeover and kill-to-completion latencies.

Usage:
    python scripts/load_test.py --runs 200 --workers 3 --llm-latency-ms 5
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from durableagent.db import create_db_engine
from durableagent.models import (
    TERMINAL_RUN_STATUSES,
    AgentDefinition,
    Run,
    RunStatus,
    Step,
    ToolEffect,
    default_budget_used,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


class MockGatewayState:
    """Shared synchronization state for the embedded OpenAI-compatible mock server."""

    def __init__(self, *, llm_latency_ms: float) -> None:
        self.llm_latency_seconds = max(0.0, llm_latency_ms / 1000.0)
        self.recovery_armed = False
        self.recovery_hit = threading.Event()
        self.recovery_release = threading.Event()
        self._lock = threading.Lock()
        self._recovery_triggered = False

    def should_block_recovery(self, messages: list[dict[str, Any]]) -> bool:
        if not self.recovery_armed:
            return False
        if not any("RECOVERY_PROBE" in str(m.get("content") or "") for m in messages):
            return False
        with self._lock:
            if self._recovery_triggered:
                return False
            self._recovery_triggered = True
            return True


def _start_mock_gateway(state: MockGatewayState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self.send_response(404)
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            messages = payload.get("messages") or []

            if state.should_block_recovery(messages):
                state.recovery_hit.set()
                state.recovery_release.wait(timeout=15.0)
                return

            if state.llm_latency_seconds > 0:
                time.sleep(state.llm_latency_seconds)

            last_role = messages[-1].get("role") if messages else "user"
            if last_role == "tool":
                response = {
                    "id": f"chatcmpl-{uuid.uuid4().hex}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": payload.get("model") or "loadtest-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Computed result is 437.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
                }
            else:
                response = {
                    "id": f"chatcmpl-{uuid.uuid4().hex}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": payload.get("model") or "loadtest-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"call_{uuid.uuid4().hex[:12]}",
                                        "type": "function",
                                        "function": {
                                            "name": "calculator",
                                            "arguments": json.dumps({"expression": "19 * 23"}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 24, "completion_tokens": 12, "total_tokens": 36},
                }

            body = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1"


def _spawn_workers(
    *,
    count: int,
    prefix: str,
    database_url: str,
    llm_base_url: str,
    poll_interval_seconds: float,
    lease_seconds: float,
    heartbeat_interval_seconds: float,
) -> dict[str, subprocess.Popen[str]]:
    workers: dict[str, subprocess.Popen[str]] = {}
    for idx in range(count):
        worker_id = f"{prefix}-{idx}"
        env = os.environ.copy()
        env.update(
            {
                "DATABASE_URL": database_url,
                "LLM_BASE_URL": llm_base_url,
                "LLM_API_KEY": "loadtest-key",
                "LLM_MODEL": "loadtest-model",
                "LLM_TIMEOUT_SECONDS": "15",
                "WORKER_ID": worker_id,
                "WORKER_POLL_INTERVAL_SECONDS": str(poll_interval_seconds),
                "WORKER_LEASE_SECONDS": str(lease_seconds),
                "WORKER_HEARTBEAT_INTERVAL_SECONDS": str(heartbeat_interval_seconds),
                "OTEL_EXPORTER": "none",
                "LOG_LEVEL": "WARNING",
            }
        )
        proc = subprocess.Popen(
            [sys.executable, "-m", "durableagent.worker"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        workers[worker_id] = proc
    return workers


def _stop_workers(workers: dict[str, subprocess.Popen[str]]) -> None:
    for proc in workers.values():
        if proc.poll() is None:
            proc.terminate()
    for proc in workers.values():
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)


def _create_agent(session: Session, name: str) -> AgentDefinition:
    agent = AgentDefinition(
        name=name,
        system_prompt="Use calculator when asked to multiply.",
        allowed_tools=["calculator"],
        budget={
            "max_steps": 10,
            "max_tokens": 50000,
            "max_cost_usd": 1.0,
            "max_wall_clock_seconds": 120.0,
        },
        model="loadtest-model",
    )
    session.add(agent)
    session.commit()
    session.refresh(agent)
    return agent


def _cleanup_agent_and_runs(session: Session, agent_id: uuid.UUID) -> None:
    run_ids = list(
        session.scalars(select(Run.id).where(Run.agent_definition_id == agent_id)).all()
    )
    if run_ids:
        session.query(ToolEffect).filter(ToolEffect.run_id.in_(run_ids)).delete(
            synchronize_session=False
        )
        session.query(Step).filter(Step.run_id.in_(run_ids)).delete(
            synchronize_session=False
        )
        session.query(Run).filter(Run.id.in_(run_ids)).delete(synchronize_session=False)
    agent = session.get(AgentDefinition, agent_id)
    if agent is not None:
        session.delete(agent)
    session.commit()


def run_throughput_benchmark(
    *,
    database_url: str,
    llm_base_url: str,
    num_runs: int,
    num_workers: int,
    llm_latency_ms: float,
    poll_interval_seconds: float,
    lease_seconds: float,
    heartbeat_interval_seconds: float,
    keep_data: bool,
) -> dict[str, Any]:
    engine = create_db_engine(database_url)
    agent_id: uuid.UUID | None = None
    workers: dict[str, subprocess.Popen[str]] = {}
    try:
        with Session(engine) as session:
            agent = _create_agent(session, f"loadtest-{uuid.uuid4().hex[:8]}")
            agent_id = agent.id

        workers = _spawn_workers(
            count=num_workers,
            prefix="lt-worker",
            database_url=database_url,
            llm_base_url=llm_base_url,
            poll_interval_seconds=poll_interval_seconds,
            lease_seconds=lease_seconds,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
        )
        # Wait for all worker processes to initialize and enter their polling loop.
        time.sleep(1.5)
        for worker_id, proc in workers.items():
            if proc.poll() is not None:
                stderr = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"Worker {worker_id} exited prematurely: {stderr}")

        run_ids: list[uuid.UUID] = []
        enqueue_start = _utcnow()
        t0 = time.perf_counter()
        with Session(engine) as session:
            runs = [
                Run(
                    agent_definition_id=agent_id,
                    status=RunStatus.PENDING.value,
                    input={"prompt": f"Compute 19 * 23 (run {i})"},
                    budget_used=default_budget_used(),
                    created_at=enqueue_start,
                    updated_at=enqueue_start,
                )
                for i in range(num_runs)
            ]
            session.add_all(runs)
            session.commit()
            run_ids = [r.id for r in runs]

        deadline = time.perf_counter() + max(60.0, num_runs * 0.5)
        while time.perf_counter() < deadline:
            with Session(engine) as session:
                remaining = session.scalar(
                    select(func.count(Run.id)).where(
                        Run.id.in_(run_ids),
                        Run.status.notin_(TERMINAL_RUN_STATUSES),
                    )
                )
                if (remaining or 0) == 0:
                    break
            time.sleep(0.1)
        else:
            raise TimeoutError(f"Timed out waiting for {num_runs} runs to reach terminal status")

        wall_clock = time.perf_counter() - t0

        with Session(engine) as session:
            completed_runs = list(
                session.scalars(
                    select(Run)
                    .options(selectinload(Run.steps))
                    .where(Run.id.in_(run_ids))
                ).all()
            )
            status_counts = dict(Counter(r.status for r in completed_runs))
            total_steps = sum(len(r.steps) for r in completed_runs)
            duplicate_step_seqs = sum(
                len(r.steps) - len({s.seq for s in r.steps}) for r in completed_runs
            )
            lease_takeovers = sum(r.lease_takeovers for r in completed_runs)
            end_to_end_ms = [
                (_as_utc(r.finished_at) - _as_utc(r.created_at)).total_seconds() * 1000.0
                for r in completed_runs
                if r.finished_at is not None
            ]
            exec_only_ms = [
                (_as_utc(r.finished_at) - _as_utc(r.started_at)).total_seconds() * 1000.0
                for r in completed_runs
                if r.finished_at is not None and r.started_at is not None
            ]

            return {
                "runs": num_runs,
                "workers": num_workers,
                "llm_latency_ms": llm_latency_ms,
                "poll_interval_seconds": poll_interval_seconds,
                "lease_seconds": lease_seconds,
                "total_steps": total_steps,
                "wall_clock_seconds": round(wall_clock, 3),
                "runs_per_second": round(num_runs / wall_clock, 2),
                "steps_per_second": round(total_steps / wall_clock, 2),
                "status_counts": status_counts,
                "duplicate_step_seqs": duplicate_step_seqs,
                "lease_takeovers": lease_takeovers,
                "end_to_end_latency_ms": {
                    "min": round(min(end_to_end_ms), 2) if end_to_end_ms else 0.0,
                    "p50": _percentile(end_to_end_ms, 50),
                    "p95": _percentile(end_to_end_ms, 95),
                    "p99": _percentile(end_to_end_ms, 99),
                    "max": round(max(end_to_end_ms), 2) if end_to_end_ms else 0.0,
                },
                "exec_latency_ms": {
                    "min": round(min(exec_only_ms), 2) if exec_only_ms else 0.0,
                    "p50": _percentile(exec_only_ms, 50),
                    "p95": _percentile(exec_only_ms, 95),
                    "p99": _percentile(exec_only_ms, 99),
                    "max": round(max(exec_only_ms), 2) if exec_only_ms else 0.0,
                },
            }
    finally:
        _stop_workers(workers)
        if agent_id is not None and not keep_data:
            with Session(engine) as session:
                _cleanup_agent_and_runs(session, agent_id)
        engine.dispose()


def run_recovery_benchmark(
    *,
    database_url: str,
    llm_base_url: str,
    state: MockGatewayState,
    num_workers: int,
    poll_interval_seconds: float,
    lease_seconds: float,
    heartbeat_interval_seconds: float,
    keep_data: bool,
) -> dict[str, Any]:
    engine = create_db_engine(database_url)
    agent_id: uuid.UUID | None = None
    workers: dict[str, subprocess.Popen[str]] = {}
    state.recovery_armed = True
    state.recovery_hit.clear()
    state.recovery_release.clear()
    try:
        with Session(engine) as session:
            agent = _create_agent(session, f"recovery-{uuid.uuid4().hex[:8]}")
            agent_id = agent.id

        workers = _spawn_workers(
            count=num_workers,
            prefix="lt-rec",
            database_url=database_url,
            llm_base_url=llm_base_url,
            poll_interval_seconds=poll_interval_seconds,
            lease_seconds=lease_seconds,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
        )
        time.sleep(1.5)

        with Session(engine) as session:
            run = Run(
                agent_definition_id=agent_id,
                status=RunStatus.PENDING.value,
                input={"prompt": "RECOVERY_PROBE: compute 19 * 23"},
                budget_used=default_budget_used(),
            )
            session.add(run)
            session.commit()
            run_id = run.id

        if not state.recovery_hit.wait(timeout=15.0):
            raise TimeoutError("Recovery probe run never reached the mock LLM gateway")

        with Session(engine) as session:
            row = session.get(Run, run_id)
            assert row is not None and row.lease_owner is not None
            killed_worker_id = row.lease_owner

        killed_proc = workers[killed_worker_id]
        kill_time = time.perf_counter()
        os.kill(killed_proc.pid, signal.SIGKILL)
        killed_proc.wait(timeout=5)
        state.recovery_release.set()

        takeover_time: float | None = None
        takeover_worker_id: str | None = None
        completion_time: float | None = None
        deadline = kill_time + max(30.0, lease_seconds * 5)

        while time.perf_counter() < deadline:
            with Session(engine) as session:
                row = session.get(Run, run_id)
                if row is not None:
                    if takeover_time is None and row.lease_takeovers >= 1:
                        takeover_time = time.perf_counter()
                        takeover_worker_id = row.lease_owner
                    if row.status in TERMINAL_RUN_STATUSES:
                        completion_time = time.perf_counter()
                        break
            time.sleep(0.025)
        else:
            raise TimeoutError("Timed out waiting for surviving worker to recover run")

        with Session(engine) as session:
            row = session.scalars(
                select(Run).options(selectinload(Run.steps)).where(Run.id == run_id)
            ).one()
            step_attempts = {s.seq: s.attempt for s in row.steps}
            return {
                "workers": num_workers,
                "lease_seconds": lease_seconds,
                "heartbeat_interval_seconds": heartbeat_interval_seconds,
                "poll_interval_seconds": poll_interval_seconds,
                "killed_worker_id": killed_worker_id,
                "takeover_worker_id": takeover_worker_id,
                "kill_to_takeover_seconds": round((takeover_time or completion_time) - kill_time, 3),
                "kill_to_completion_seconds": round(completion_time - kill_time, 3),
                "lease_takeovers": row.lease_takeovers,
                "final_status": row.status,
                "completed_steps": len(row.steps),
                "step_attempts": step_attempts,
            }
    finally:
        state.recovery_release.set()
        _stop_workers(workers)
        if agent_id is not None and not keep_data:
            with Session(engine) as session:
                _cleanup_agent_and_runs(session, agent_id)
        engine.dispose()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DurableAgent load and recovery benchmark")
    parser.add_argument(
        "--database-url",
        default=os.environ.get(
            "DATABASE_URL",
            "postgresql+psycopg://durableagent:durableagent@localhost:5432/durableagent",
        ),
    )
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--llm-latency-ms", type=float, default=5.0)
    parser.add_argument("--poll-interval-seconds", type=float, default=0.05)
    parser.add_argument("--lease-seconds", type=float, default=30.0)
    parser.add_argument("--heartbeat-interval-seconds", type=float, default=5.0)
    parser.add_argument("--recovery-lease-seconds", type=float, default=2.0)
    parser.add_argument("--recovery-heartbeat-seconds", type=float, default=0.5)
    parser.add_argument("--skip-recovery", action="store_true")
    parser.add_argument("--keep-data", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state = MockGatewayState(llm_latency_ms=args.llm_latency_ms)
    server, llm_base_url = _start_mock_gateway(state)
    try:
        results: dict[str, Any] = {
            "throughput": run_throughput_benchmark(
                database_url=args.database_url,
                llm_base_url=llm_base_url,
                num_runs=args.runs,
                num_workers=args.workers,
                llm_latency_ms=args.llm_latency_ms,
                poll_interval_seconds=args.poll_interval_seconds,
                lease_seconds=args.lease_seconds,
                heartbeat_interval_seconds=args.heartbeat_interval_seconds,
                keep_data=args.keep_data,
            )
        }
        if not args.skip_recovery:
            results["recovery"] = run_recovery_benchmark(
                database_url=args.database_url,
                llm_base_url=llm_base_url,
                state=state,
                num_workers=args.workers,
                poll_interval_seconds=args.poll_interval_seconds,
                lease_seconds=args.recovery_lease_seconds,
                heartbeat_interval_seconds=args.recovery_heartbeat_seconds,
                keep_data=args.keep_data,
            )
        print(json.dumps(results, indent=2))
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
