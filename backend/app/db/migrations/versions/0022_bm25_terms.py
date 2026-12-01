"""Store normalized Han bigrams and identifiers for lexical search."""

from alembic import op

revision = "0022"
down_revision = "0021"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE FUNCTION knowforge_lexemes(source text) RETURNS text[]
        LANGUAGE sql IMMUTABLE PARALLEL SAFE STRICT AS $$
            WITH segments AS (
                SELECT matches[1] AS token, ordinal
                FROM regexp_matches(lower(normalize(source, NFKC) COLLATE "C"),
                    '([a-z0-9]+(?:[-_][a-z0-9]+)*|[㐀-鿿]+)', 'g')
                WITH ORDINALITY AS matched(matches, ordinal)
            ), classified AS (
                SELECT token, ordinal, token COLLATE "C" !~ '^[a-z0-9]' AND char_length(token) > 1 AS bigram
                FROM segments
            )
            SELECT coalesce(array_agg(CASE WHEN bigram THEN substr(token, offset_index, 2) ELSE token END
                ORDER BY ordinal, offset_index), ARRAY[]::text[])
            FROM classified CROSS JOIN LATERAL generate_series(
                1, CASE WHEN bigram THEN char_length(token) - 1 ELSE 1 END
            ) AS offsets(offset_index)
        $$
    """)
    op.execute("""
        CREATE FUNCTION knowforge_chunk_lexemes(headings text[], body text) RETURNS text[]
        LANGUAGE sql IMMUTABLE PARALLEL SAFE STRICT AS $$
            SELECT knowforge_lexemes(array_to_string(headings, ' ') || ' ' || body)
        $$
    """)
    op.execute("""
        ALTER TABLE chunks ADD COLUMN lexical_terms text[]
            GENERATED ALWAYS AS (knowforge_chunk_lexemes(heading_path, content)) STORED
    """)
    op.execute("CREATE INDEX chunks_lexical_terms_idx ON chunks USING gin(lexical_terms)")


def downgrade() -> None:
    op.drop_index("chunks_lexical_terms_idx", table_name="chunks")
    op.drop_column("chunks", "lexical_terms")
    op.execute("DROP FUNCTION knowforge_chunk_lexemes(text[], text)")
    op.execute("DROP FUNCTION knowforge_lexemes(text)")
