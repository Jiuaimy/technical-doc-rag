"""Persist the approval checkpoint and the local draft created from it."""

from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE agent_runs DROP CONSTRAINT agent_runs_status_check,
            ADD CONSTRAINT agent_runs_status_check
                CHECK (status IN ('running','waiting_approval','succeeded','failed','refused'))
    """)
    op.execute("CREATE INDEX ON agent_runs (tenant_id, owner_user_id, id DESC)")
    op.execute("""
        CREATE TABLE approvals (
            id uuid PRIMARY KEY,
            run_id bigint NOT NULL UNIQUE REFERENCES agent_runs(id) ON DELETE CASCADE,
            tool_name text NOT NULL,
            requested_args jsonb NOT NULL,
            requested_seq integer NOT NULL,
            decision text CHECK (decision IN ('approve','reject')),
            decision_seq integer,
            decided_by bigint REFERENCES users(id),
            decided_at timestamptz,
            FOREIGN KEY (run_id, requested_seq) REFERENCES agent_steps(run_id, seq),
            FOREIGN KEY (run_id, decision_seq) REFERENCES agent_steps(run_id, seq)
        )
    """)
    op.execute("""
        CREATE TABLE ticket_drafts (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            run_id bigint NOT NULL UNIQUE REFERENCES agent_runs(id) ON DELETE CASCADE,
            summary text NOT NULL CHECK (char_length(summary) BETWEEN 1 AND 500),
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)


def downgrade() -> None:
    op.drop_table("ticket_drafts")
    op.drop_table("approvals")
    op.execute("DROP INDEX agent_runs_tenant_id_owner_user_id_id_idx")
    op.execute("UPDATE agent_runs SET status = 'failed', finished_at = now() WHERE status = 'waiting_approval'")
    op.execute("""
        ALTER TABLE agent_runs DROP CONSTRAINT agent_runs_status_check,
            ADD CONSTRAINT agent_runs_status_check CHECK (status IN ('running','succeeded','failed','refused'))
    """)
