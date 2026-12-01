"""Advance tenant recall revisions when searchable data or permissions change."""

from alembic import op

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None

RESOLVE_TENANT = {
    "documents": "SELECT r.tenant_id FROM changed_rows AS r",
    "users": "SELECT r.tenant_id FROM changed_rows AS r",
    "chunks": "SELECT d.tenant_id FROM changed_rows AS r JOIN documents AS d ON d.id = r.document_id",
    "chunk_acl": """
        SELECT d.tenant_id FROM changed_rows AS r
        JOIN chunks AS c ON c.id = r.chunk_id JOIN documents AS d ON d.id = c.document_id
    """,
    "group_memberships": "SELECT u.tenant_id FROM changed_rows AS r JOIN users AS u ON u.id = r.user_id",
}
EVENTS = {
    "INSERT": "REFERENCING NEW TABLE AS recall_after",
    "UPDATE": "REFERENCING OLD TABLE AS recall_before NEW TABLE AS recall_after",
    "DELETE": "REFERENCING OLD TABLE AS recall_before",
    "TRUNCATE": "",
}


def upgrade() -> None:
    op.execute("CREATE SEQUENCE recall_revision_seq")
    op.execute("""
        CREATE TABLE recall_revisions (
            tenant_id bigint PRIMARY KEY REFERENCES tenants(id) ON DELETE CASCADE,
            revision bigint NOT NULL
        )
    """)
    op.execute("INSERT INTO recall_revisions SELECT id, nextval('recall_revision_seq') FROM tenants ORDER BY id")
    op.execute("CREATE INDEX chunk_acl_expiry ON chunk_acl (expires_at, chunk_id) WHERE expires_at IS NOT NULL")
    op.execute("""
        CREATE FUNCTION bump_recall_revision() RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE transition_query text;
        BEGIN
            IF TG_OP = 'TRUNCATE' THEN
                UPDATE recall_revisions SET revision = nextval('recall_revision_seq');
                RETURN NULL;
            ELSIF TG_OP = 'INSERT' THEN
                transition_query := 'SELECT * FROM recall_after';
            ELSIF TG_OP = 'DELETE' THEN
                transition_query := 'SELECT * FROM recall_before';
            ELSE
                transition_query := 'SELECT * FROM recall_before UNION ALL SELECT * FROM recall_after';
            END IF;
            EXECUTE format($query$
                WITH changed_rows AS (%s), affected AS (%s)
                INSERT INTO recall_revisions (tenant_id, revision)
                SELECT tenant_id, nextval('recall_revision_seq')
                FROM (SELECT DISTINCT tenant_id FROM affected ORDER BY tenant_id) AS tenants
                ON CONFLICT (tenant_id) DO UPDATE SET revision = nextval('recall_revision_seq')
            $query$, transition_query, TG_ARGV[0]);
            RETURN NULL;
        END
        $$
    """)
    for table, resolve_tenant in RESOLVE_TENANT.items():
        for operation, transitions in EVENTS.items():
            name = f"bump_recall_{operation.lower()}"
            op.execute(f"""
                CREATE TRIGGER {name} AFTER {operation} ON {table}
                {transitions} FOR EACH STATEMENT
                EXECUTE FUNCTION bump_recall_revision('{resolve_tenant.strip()}')
            """)


def downgrade() -> None:
    for table in RESOLVE_TENANT:
        for operation in EVENTS:
            op.execute(f"DROP TRIGGER bump_recall_{operation.lower()} ON {table}")
    op.execute("DROP FUNCTION bump_recall_revision()")
    op.drop_index("chunk_acl_expiry")
    op.drop_table("recall_revisions")
    op.execute("DROP SEQUENCE recall_revision_seq")
