"""Persist bounded retrieval context for each user-owned conversation."""

from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE conversation_context (
            tenant_id bigint NOT NULL REFERENCES tenants(id),
            owner_user_id bigint NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            session_id uuid NOT NULL,
            last_run_id bigint NOT NULL,
            topic_question text NOT NULL,
            topic_identifiers text[] NOT NULL DEFAULT '{}',
            recent_questions text[] NOT NULL DEFAULT '{}',
            turn_count integer NOT NULL CHECK (turn_count >= 0),
            updated_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (tenant_id, owner_user_id, session_id)
        )
    """)


def downgrade() -> None:
    op.drop_table("conversation_context")
