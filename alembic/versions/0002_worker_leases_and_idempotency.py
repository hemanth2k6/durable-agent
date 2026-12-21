"""Add worker lease columns on runs and tool_effects idempotency table.

Revision ID: 0002_leases_and_effects
Revises: 0001_initial_schema
Create Date: 2026-12-21 00:00:00.000000

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_leases_and_effects"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

json_type = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.add_column("runs", sa.Column("lease_owner", sa.String(length=255), nullable=True))
    op.add_column(
        "runs",
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "runs",
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(op.f("ix_runs_lease_owner"), "runs", ["lease_owner"], unique=False)
    op.create_index(
        op.f("ix_runs_lease_expires_at"),
        "runs",
        ["lease_expires_at"],
        unique=False,
    )
    op.create_index(
        "ix_runs_status_lease_expires_at",
        "runs",
        ["status", "lease_expires_at"],
        unique=False,
    )

    op.create_table(
        "tool_effects",
        sa.Column("idempotency_key", sa.String(length=255), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("step_id", sa.Uuid(), nullable=False),
        sa.Column("tool_name", sa.String(length=255), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("result", json_type, nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('claimed', 'completed', 'failed')",
            name=op.f("ck_tool_effects_status"),
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["runs.id"],
            name=op.f("fk_tool_effects_run_id_runs"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["step_id"],
            ["steps.id"],
            name=op.f("fk_tool_effects_step_id_steps"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("idempotency_key", name=op.f("pk_tool_effects")),
    )
    op.create_index(
        op.f("ix_tool_effects_run_id"),
        "tool_effects",
        ["run_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_tool_effects_step_id"),
        "tool_effects",
        ["step_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_tool_effects_step_id"), table_name="tool_effects")
    op.drop_index(op.f("ix_tool_effects_run_id"), table_name="tool_effects")
    op.drop_table("tool_effects")

    op.drop_index("ix_runs_status_lease_expires_at", table_name="runs")
    op.drop_index(op.f("ix_runs_lease_expires_at"), table_name="runs")
    op.drop_index(op.f("ix_runs_lease_owner"), table_name="runs")
    op.drop_column("runs", "heartbeat_at")
    op.drop_column("runs", "lease_expires_at")
    op.drop_column("runs", "lease_owner")
