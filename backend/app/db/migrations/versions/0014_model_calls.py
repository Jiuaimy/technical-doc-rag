"""Project completed gateway attempts from immutable steps into a usage ledger."""

from alembic import op

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None

INSERT_CALLS = """
    INSERT INTO model_calls
        (run_id, step_seq, attempt_no, step_type, created_at, model, tier, status,
         prompt_tokens, completion_tokens, latency_ms, estimated_usd)
    SELECT s.run_id, s.seq, a.ordinality,
           CASE WHEN s.step_type = 'error' AND s.output_json->>'code' = 'model_unavailable' THEN 'llm_call' ELSE s.step_type END,
           s.created_at, a.item->>'model',
           a.item->>'tier', a.item->>'status',
           CASE WHEN a.item->>'prompt_tokens' ~ '^[0-9]{{1,15}}$' THEN (a.item->>'prompt_tokens')::bigint END,
           CASE WHEN a.item->>'completion_tokens' ~ '^[0-9]{{1,15}}$' THEN (a.item->>'completion_tokens')::bigint END,
           (a.item->>'latency_ms')::integer,
           (s.output_json->'model_cost_estimates'->>(a.ordinality::integer - 1))::numeric
    FROM {steps} AS s
    CROSS JOIN LATERAL jsonb_array_elements(s.output_json->'model_attempts') WITH ORDINALITY AS a(item, ordinality)
    WHERE a.item->>'status' IN ('succeeded', 'invalid_output', 'unavailable')
"""


def upgrade() -> None:
    op.execute("""
        ALTER TABLE agent_runs ADD COLUMN tracks_model_usage boolean NOT NULL DEFAULT false
    """)
    op.execute("UPDATE agent_runs SET tracks_model_usage = true WHERE harness_version = '0.9.0'")
    op.execute("ALTER TABLE agent_runs ALTER COLUMN tracks_model_usage SET DEFAULT true")
    op.execute("""
        CREATE INDEX agent_runs_model_usage ON agent_runs (tenant_id, created_at) WHERE tracks_model_usage
    """)
    op.execute("""
        CREATE TABLE model_calls (
            run_id bigint NOT NULL,
            step_seq integer NOT NULL,
            attempt_no integer NOT NULL,
            step_type text NOT NULL,
            created_at timestamptz NOT NULL,
            model text NOT NULL,
            tier text NOT NULL,
            status text NOT NULL,
            prompt_tokens bigint,
            completion_tokens bigint,
            latency_ms integer,
            estimated_usd numeric CHECK (estimated_usd >= 0),
            PRIMARY KEY (run_id, step_seq, attempt_no),
            FOREIGN KEY (run_id, step_seq) REFERENCES agent_steps (run_id, seq) ON DELETE CASCADE
        )
    """)
    op.execute(INSERT_CALLS.format(steps="agent_steps"))
    op.execute(f"""
        CREATE FUNCTION record_step_model_calls() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            {INSERT_CALLS.format(steps="(SELECT NEW.*)")};
            RETURN NEW;
        END
        $$
    """)
    op.execute("""
        CREATE TRIGGER record_step_model_calls AFTER INSERT ON agent_steps FOR EACH ROW
        WHEN (jsonb_typeof(NEW.output_json->'model_attempts') = 'array')
        EXECUTE FUNCTION record_step_model_calls()
    """)


def downgrade() -> None:
    op.execute("DROP TRIGGER record_step_model_calls ON agent_steps")
    op.execute("DROP FUNCTION record_step_model_calls()")
    op.drop_table("model_calls")
    op.drop_index("agent_runs_model_usage")
    op.drop_column("agent_runs", "tracks_model_usage")
