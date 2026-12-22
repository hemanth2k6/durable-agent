"""Add trace/span IDs, lease_takeovers counter, and replay lineage.

Revision ID: 0004_observability_and_replay
Revises: 0003_budget_retry_approval
Create Date: 2026-12-21 12:55:00.000000

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_observability_and_replay"
down_revision: str | None = "0003_budget_retry_approval"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("runs", sa.Column("trace_id", sa.String(length=32), nullable=True))
    op.add_column(
        "runs",
        sa.Column(
            "lease_takeovers",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    op.add_column("runs", sa.Column("replayed_from_run_id", sa.Uuid(), nullable=True))
    op.create_index(op.f("ix_runs_trace_id"), "runs", ["trace_id"], unique=False)
    op.create_index(
        op.f("ix_runs_replayed_from_run_id"),
        "runs",
        ["replayed_from_run_id"],
        unique=False,
    )
    op.create_foreign_key(
        op.f("fk_runs_replayed_from_run_id_runs"),
        "runs",
        "runs",
        ["replayed_from_run_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.add_column("steps", sa.Column("span_id", sa.String(length=16), nullable=True))


def downgrade() -> None:
    op.drop_column("steps", "span_id")

    op.drop_constraint(
        op.f("fk_runs_replayed_from_run_id_runs"),
        "runs",
        type_="foreignkey",
    )
    op.drop_index(op.f("ix_runs_replayed_from_run_id"), table_name="runs")
    op.drop_index(op.f("ix_runs_trace_id"), table_name="runs")
    op.drop_column("runs", "replayed_from_run_id")
    op.drop_column("runs", "lease_takeovers")
    op.drop_column("runs", "trace_id")
