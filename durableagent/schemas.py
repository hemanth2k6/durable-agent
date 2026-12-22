"""Pydantic request and response schemas for Phase 1 APIs."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from durableagent.models import ApprovalStatus, RunStatus, StepStatus, StepType


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


class BudgetConfig(BaseModel):
    """Execution limits configured on an AgentDefinition."""

    max_steps: int = Field(default=20, ge=1)
    max_tokens: int = Field(default=100000, ge=1)
    max_cost_usd: float = Field(default=1.0, ge=0.0)
    max_wall_clock_seconds: float = Field(default=300.0, gt=0.0)


class BudgetUsage(BaseModel):
    """Cumulative resource consumption recorded on a Run."""

    steps: int = Field(default=0, ge=0)
    tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)


class AgentDefinitionCreate(BaseModel):
    """Payload to create a new AgentDefinition."""

    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None
    system_prompt: str = Field(..., min_length=1)
    allowed_tools: list[str] = Field(default_factory=list)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    model: str | None = Field(default=None, max_length=255)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("name must not be blank")
        return stripped

    @field_validator("system_prompt")
    @classmethod
    def validate_system_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("system_prompt must not be blank")
        return value

    @field_validator("allowed_tools")
    @classmethod
    def validate_allowed_tools(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for tool in values:
            stripped = tool.strip()
            if not stripped:
                raise ValueError("allowed_tools entries must not be blank")
            if stripped not in seen:
                seen.add(stripped)
                cleaned.append(stripped)
        return cleaned


class AgentDefinitionRead(BaseModel):
    """Serialized AgentDefinition returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None
    system_prompt: str
    allowed_tools: list[str]
    budget: BudgetConfig
    model: str | None
    created_at: datetime
    updated_at: datetime


class StepRead(BaseModel):
    """Serialized Step belonging to a Run."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    run_id: uuid.UUID
    seq: int
    type: StepType
    input: dict[str, Any] | None
    output: dict[str, Any] | None
    status: StepStatus
    attempt: int
    idempotency_key: str
    span_id: str | None = None
    approval_status: ApprovalStatus | None = None
    approved_by: str | None = None
    approval_note: str | None = None
    approved_at: datetime | None = None
    next_retry_at: datetime | None = None
    last_error: str | None = None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime

    @computed_field
    @property
    def latency_ms(self) -> float | None:
        if self.started_at is None or self.finished_at is None:
            return None
        elapsed = (_as_utc(self.finished_at) - _as_utc(self.started_at)).total_seconds()
        return round(max(0.0, elapsed * 1000.0), 3)

    @computed_field
    @property
    def cost_usd(self) -> float | None:
        if not isinstance(self.output, dict):
            return None
        usage = self.output.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("cost_usd"), (int, float)):
            return round(float(usage["cost_usd"]), 10)
        return None


class RunCreate(BaseModel):
    """Payload to start (create) a new Run for an AgentDefinition."""

    agent_definition_id: uuid.UUID
    input: dict[str, Any]


class RunSummaryRead(BaseModel):
    """Run metadata without expanded step logs."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    agent_definition_id: uuid.UUID
    status: RunStatus
    input: dict[str, Any]
    output: dict[str, Any] | None
    budget_used: BudgetUsage
    error: str | None
    dead_letter_reason: str | None = None
    cancel_requested: bool = False
    next_attempt_at: datetime | None = None
    trace_id: str | None = None
    lease_takeovers: int = 0
    replayed_from_run_id: uuid.UUID | None = None
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    heartbeat_at: datetime | None = None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime
    updated_at: datetime


class RunRead(RunSummaryRead):
    """Full Run details including ordered execution steps."""

    steps: list[StepRead] = Field(default_factory=list)


class ReplayRequest(BaseModel):
    """Options controlling deterministic debug replay."""

    execute_readonly_tools: bool = False


class StepDiffRead(BaseModel):
    """Single difference between a source step and its replayed counterpart."""

    seq: int
    field: str
    source_value: Any
    replay_value: Any


class ReplayRead(BaseModel):
    """Response returned by POST /runs/{run_id}/replay."""

    source_run_id: uuid.UUID
    replay_run: RunRead
    matched_status: bool
    matched_output: bool
    step_diffs: list[StepDiffRead] = Field(default_factory=list)


class ApprovalDecision(BaseModel):
    """Optional metadata supplied when approving or rejecting a paused tool step."""

    actor: str | None = Field(default=None, max_length=255)
    note: str | None = Field(default=None, max_length=1000)


class ToolRead(BaseModel):
    """Serialized registered tool metadata."""

    name: str
    description: str
    parameters: dict[str, Any]
    timeout_seconds: float
    side_effecting: bool
    requires_approval: bool = False
