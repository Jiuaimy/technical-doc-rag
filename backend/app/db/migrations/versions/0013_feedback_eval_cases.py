"""Promote tested feedback reproductions into a tenant's evaluation suite."""

from alembic import op

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE eval_cases (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            tenant_id bigint NOT NULL REFERENCES tenants(id),
            source_message_id bigint NOT NULL UNIQUE REFERENCES feedback(message_id) ON DELETE CASCADE,
            source_revision integer NOT NULL,
            revision integer NOT NULL DEFAULT 1,
            question text NOT NULL CHECK (char_length(question) BETWEEN 1 AND 500),
            expect text NOT NULL CHECK (expect IN ('answer','refuse')),
            gold_anchor text CHECK (char_length(gold_anchor) BETWEEN 2 AND 160),
            updated_by bigint NOT NULL REFERENCES users(id),
            updated_at timestamptz NOT NULL DEFAULT now(),
            accepted_at timestamptz,
            CHECK ((expect = 'answer') = (gold_anchor IS NOT NULL))
        )
    """)
    op.execute("CREATE INDEX eval_cases_tenant_accepted ON eval_cases (tenant_id, id) WHERE accepted_at IS NOT NULL")
    op.execute("""
        ALTER TABLE eval_runs
            ADD COLUMN suite text NOT NULL DEFAULT 'fixed' CHECK (suite IN ('fixed','trial','expanded')),
            ADD COLUMN case_id bigint REFERENCES eval_cases(id) ON DELETE SET NULL,
            ADD COLUMN case_revision integer,
            ADD COLUMN case_snapshot jsonb
    """)
    op.execute("CREATE INDEX eval_runs_case_trial ON eval_runs (case_id, case_revision, id DESC) WHERE suite = 'trial'")


def downgrade() -> None:
    op.execute("ALTER TABLE eval_runs DROP COLUMN case_snapshot, DROP COLUMN case_revision, DROP COLUMN case_id, DROP COLUMN suite")
    op.drop_table("eval_cases")
