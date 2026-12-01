"""Store evaluation requests, leases and checked reports."""

from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE eval_runs (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            tenant_id bigint NOT NULL REFERENCES tenants(id),
            requested_by bigint NOT NULL REFERENCES users(id),
            baseline_id bigint REFERENCES eval_runs(id),
            top_k integer NOT NULL CHECK (top_k BETWEEN 1 AND 5),
            dataset_sha256 text NOT NULL,
            status text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued','running','completed','failed')),
            cases_done integer NOT NULL DEFAULT 0,
            case_count integer NOT NULL CHECK (case_count > 0),
            attempts integer NOT NULL DEFAULT 0,
            lease_token uuid,
            lease_until timestamptz,
            gate_passed boolean,
            report jsonb,
            error_code text,
            created_at timestamptz NOT NULL DEFAULT now(),
            started_at timestamptz,
            finished_at timestamptz,
            CHECK (cases_done BETWEEN 0 AND case_count)
        )
    """)
    op.execute("CREATE UNIQUE INDEX eval_runs_active_per_tenant ON eval_runs (tenant_id) WHERE status IN ('queued','running')")
    op.execute("CREATE UNIQUE INDEX eval_runs_single_runner ON eval_runs ((true)) WHERE status = 'running'")
    op.execute("CREATE INDEX eval_runs_tenant_history ON eval_runs (tenant_id, id DESC)")


def downgrade() -> None:
    op.drop_table("eval_runs")
