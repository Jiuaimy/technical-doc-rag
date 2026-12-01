"""Keep reviewed evidence-selection training examples and their partition."""

from alembic import op

revision = "0020"
down_revision = "0019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE training_examples (
            case_id bigint NOT NULL,
            case_revision integer NOT NULL,
            tenant_id bigint NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            question_key text NOT NULL,
            distractor_anchor text NOT NULL CHECK (char_length(distractor_anchor) BETWEEN 2 AND 160),
            evidence_sha256 text NOT NULL,
            approved_by bigint REFERENCES users(id) ON DELETE SET NULL,
            approved_at timestamptz NOT NULL DEFAULT now(),
            revoked_at timestamptz,
            PRIMARY KEY (case_id, case_revision)
        )
    """)
    op.execute("CREATE INDEX training_examples_tenant ON training_examples (tenant_id, question_key)")


def downgrade() -> None:
    op.drop_table("training_examples")
