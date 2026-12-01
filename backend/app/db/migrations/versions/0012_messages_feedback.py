"""Persist owner-scoped answers and their feedback."""

from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE messages (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            run_id bigint NOT NULL UNIQUE REFERENCES agent_runs(id) ON DELETE CASCADE,
            question text NOT NULL CHECK (char_length(question) BETWEEN 1 AND 500),
            citations jsonb NOT NULL,
            partial_citations jsonb NOT NULL,
            refusal jsonb,
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    op.execute("""
        CREATE TABLE feedback (
            message_id bigint PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
            verdict text NOT NULL CHECK (verdict IN ('useful','useless','wrong_citation','stale')),
            note text CHECK (char_length(note) <= 300),
            review_context text CHECK (char_length(review_context) <= 300),
            revision integer NOT NULL DEFAULT 1,
            quality text CHECK (quality IN ('excellent','acceptable','poor','severe')),
            issue text CHECK (issue IN ('unsupported','logic','off_topic','format','verbose')),
            reviewed_by bigint REFERENCES users(id),
            reviewed_at timestamptz,
            updated_at timestamptz NOT NULL DEFAULT now()
        )
    """)


def downgrade() -> None:
    op.drop_table("feedback")
    op.drop_table("messages")
