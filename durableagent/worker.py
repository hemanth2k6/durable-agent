"""Background worker process using PostgreSQL row-level leases."""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from durableagent.config import get_settings
from durableagent.db import get_session_factory
from durableagent.llm import LLMGatewayClient, get_llm_client
from durableagent.models import Run, RunStatus
from durableagent.tools import ToolRegistry, get_tool_registry

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def default_worker_id() -> str:
    """Generate a unique identifier for this worker process."""
    return f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def claim_next_run(
    session: Session,
    worker_id: str,
    *,
    lease_seconds: float = 30.0,
    now: datetime | None = None,
) -> Run | None:
    """Claim one pending run or expired running lease using SKIP LOCKED."""
    current_time = now or _utcnow()
    expires_at = current_time + timedelta(seconds=lease_seconds)

    stmt = (
        select(Run)
        .where(
            or_(
                and_(
                    Run.status == RunStatus.PENDING.value,
                    Run.cancel_requested.is_(False),
                    or_(
                        Run.next_attempt_at.is_(None),
                        Run.next_attempt_at <= current_time,
                    ),
                ),
                and_(
                    Run.status == RunStatus.RUNNING.value,
                    Run.lease_expires_at.is_not(None),
                    Run.lease_expires_at < current_time,
                ),
            )
        )
        .order_by(Run.created_at.asc(), Run.id.asc())
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    run = session.scalars(stmt).first()
    if run is None:
        session.rollback()
        return None

    is_takeover = run.status == RunStatus.RUNNING.value and run.lease_expires_at is not None
    run.status = RunStatus.RUNNING.value
    run.lease_owner = worker_id
    run.heartbeat_at = current_time
    run.lease_expires_at = expires_at
    run.next_attempt_at = None
    if is_takeover:
        run.lease_takeovers = (run.lease_takeovers or 0) + 1
    if run.started_at is None:
        run.started_at = current_time
    session.commit()
    session.refresh(run)
    return run


def claim_run_by_id(
    session: Session,
    run_id: uuid.UUID,
    worker_id: str,
    *,
    lease_seconds: float = 30.0,
    now: datetime | None = None,
) -> Run | None:
    """Atomically claim a specific pending run, returning None if missing."""
    from durableagent.runner import RunStateError

    current_time = now or _utcnow()
    expires_at = current_time + timedelta(seconds=lease_seconds)

    stmt = select(Run).where(Run.id == run_id).with_for_update()
    run = session.scalars(stmt).first()
    if run is None:
        session.rollback()
        return None
    if run.status != RunStatus.PENDING.value:
        status_value = run.status
        session.rollback()
        raise RunStateError(
            f"Run {run_id} is in status '{status_value}' and cannot be executed"
        )
    if run.cancel_requested:
        session.rollback()
        raise RunStateError(f"Run {run_id} has cancellation requested")
    if run.next_attempt_at is not None:
        retry_at = run.next_attempt_at
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        if retry_at > current_time:
            session.rollback()
            raise RunStateError(
                f"Run {run_id} is backing off until {retry_at.isoformat()}"
            )

    is_takeover = run.status == RunStatus.RUNNING.value and run.lease_expires_at is not None
    run.status = RunStatus.RUNNING.value
    run.lease_owner = worker_id
    run.heartbeat_at = current_time
    run.lease_expires_at = expires_at
    run.next_attempt_at = None
    if is_takeover:
        run.lease_takeovers = (run.lease_takeovers or 0) + 1
    if run.started_at is None:
        run.started_at = current_time
    session.commit()
    session.refresh(run)
    return run


def renew_lease(
    session: Session,
    run_id: uuid.UUID,
    worker_id: str,
    *,
    lease_seconds: float = 30.0,
    now: datetime | None = None,
) -> bool:
    """Extend a run lease if it is still owned by worker_id and running."""
    current_time = now or _utcnow()
    expires_at = current_time + timedelta(seconds=lease_seconds)

    stmt = (
        update(Run)
        .where(
            Run.id == run_id,
            Run.lease_owner == worker_id,
            Run.status == RunStatus.RUNNING.value,
        )
        .values(
            heartbeat_at=current_time,
            lease_expires_at=expires_at,
            updated_at=current_time,
        )
    )
    result = session.execute(stmt)
    session.commit()
    return result.rowcount == 1


class LeaseHeartbeat:
    """Background daemon thread periodically renewing a claimed run's lease."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        run_id: uuid.UUID,
        worker_id: str,
        *,
        lease_seconds: float,
        interval_seconds: float,
    ) -> None:
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        if interval_seconds <= 0 or interval_seconds >= lease_seconds:
            raise ValueError(
                "heartbeat interval_seconds must be positive and less than lease_seconds"
            )
        self._session_factory = session_factory
        self._run_id = run_id
        self._worker_id = worker_id
        self._lease_seconds = lease_seconds
        self._interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.lease_lost = False

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self._interval_seconds):
            session = self._session_factory()
            try:
                still_owned = renew_lease(
                    session,
                    self._run_id,
                    self._worker_id,
                    lease_seconds=self._lease_seconds,
                )
                if not still_owned:
                    self.lease_lost = True
                    logger.warning(
                        "Worker %s lost lease for run %s",
                        self._worker_id,
                        self._run_id,
                    )
                    return
            except Exception:
                session.rollback()
                logger.exception(
                    "Heartbeat failed for worker %s on run %s",
                    self._worker_id,
                    self._run_id,
                )
            finally:
                session.close()

    def start(self) -> None:
        """Start the heartbeat thread."""
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"heartbeat-{self._run_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the heartbeat thread and wait briefly for exit."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self._interval_seconds * 2))

    def __enter__(self) -> LeaseHeartbeat:
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()


class Worker:
    """Claims queued or expired runs and executes them with lease heartbeats."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        llm_client: LLMGatewayClient,
        registry: ToolRegistry,
        worker_id: str | None = None,
        poll_interval_seconds: float = 0.5,
        lease_seconds: float = 30.0,
        heartbeat_interval_seconds: float = 5.0,
    ) -> None:
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        if heartbeat_interval_seconds <= 0 or heartbeat_interval_seconds >= lease_seconds:
            raise ValueError(
                "heartbeat_interval_seconds must be positive and less than lease_seconds"
            )
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")

        self.session_factory = session_factory
        self.llm_client = llm_client
        self.registry = registry
        self.worker_id = worker_id or default_worker_id()
        self.poll_interval_seconds = poll_interval_seconds
        self.lease_seconds = lease_seconds
        self.heartbeat_interval_seconds = heartbeat_interval_seconds

    def run_once(self) -> Run | None:
        """Claim and execute a single available run, returning None if idle or lease lost."""
        from durableagent.runner import AgentRunner, LeaseLostError

        session = self.session_factory()
        try:
            claimed = claim_next_run(
                session,
                self.worker_id,
                lease_seconds=self.lease_seconds,
            )
            if claimed is None:
                return None

            run_id = claimed.id
            logger.info("Worker %s claimed run %s", self.worker_id, run_id)

            with LeaseHeartbeat(
                self.session_factory,
                run_id,
                self.worker_id,
                lease_seconds=self.lease_seconds,
                interval_seconds=self.heartbeat_interval_seconds,
            ):
                runner = AgentRunner(
                    db=session,
                    llm_client=self.llm_client,
                    registry=self.registry,
                )
                return runner.execute_run(run_id, lease_owner=self.worker_id)
        except LeaseLostError:
            session.rollback()
            logger.warning("Worker %s aborted run after losing lease", self.worker_id)
            return None
        finally:
            session.close()

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        """Poll continuously for claimable runs until stop_event is set."""
        event = stop_event or threading.Event()
        logger.info(
            "Worker %s started (lease=%.1fs, heartbeat=%.1fs, poll=%.2fs)",
            self.worker_id,
            self.lease_seconds,
            self.heartbeat_interval_seconds,
            self.poll_interval_seconds,
        )
        while not event.is_set():
            try:
                processed = self.run_once()
            except Exception:
                logger.exception("Worker %s hit unexpected error in run loop", self.worker_id)
                event.wait(self.poll_interval_seconds)
                continue

            if processed is None:
                event.wait(self.poll_interval_seconds)
        logger.info("Worker %s stopped", self.worker_id)


def main() -> None:
    """Entrypoint for `python -m durableagent.worker`."""
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        logger.info("Received signal %s; shutting down worker", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    worker = Worker(
        session_factory=get_session_factory(),
        llm_client=get_llm_client(),
        registry=get_tool_registry(),
        worker_id=settings.worker_id.strip() or default_worker_id(),
        poll_interval_seconds=settings.worker_poll_interval_seconds,
        lease_seconds=settings.worker_lease_seconds,
        heartbeat_interval_seconds=settings.worker_heartbeat_interval_seconds,
    )
    worker.run_forever(stop_event)


if __name__ == "__main__":
    main()
