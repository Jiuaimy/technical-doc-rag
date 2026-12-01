"""Register deployed prompt templates and their response schemas."""

from alembic import op

revision = "0021"
down_revision = "0020"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE prompt_versions (
            version text PRIMARY KEY,
            definition jsonb NOT NULL,
            sha256 text NOT NULL CHECK (sha256 ~ '^[a-f0-9]{64}$'),
            registered_at timestamptz NOT NULL DEFAULT now()
        )
    """)


def downgrade() -> None:
    op.drop_table("prompt_versions")
