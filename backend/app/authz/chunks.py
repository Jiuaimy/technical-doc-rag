from collections.abc import Sequence
from json import dumps
import re

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from ..retrieval.version_scope import visible_query


VISIBLE_CHUNKS = """
    principal AS (
        SELECT id, role, dept_code FROM users
        WHERE id = :user_id AND tenant_id = :tenant_id AND status = 'active'
    ), applicable_acl AS (
        SELECT a.chunk_id, a.effect
        FROM chunk_acl AS a CROSS JOIN principal AS u
        WHERE (a.expires_at IS NULL OR a.expires_at > statement_timestamp()) AND (
            (a.subject_type = 'user' AND a.subject_id = CAST(u.id AS text)) OR
            (a.subject_type = 'role' AND a.subject_id = u.role) OR
            (a.subject_type = 'dept' AND a.subject_id = u.dept_code) OR
            (a.subject_type = 'group' AND EXISTS (
                SELECT 1 FROM group_memberships AS g WHERE g.user_id = u.id AND g.group_code = a.subject_id
            ))
        )
    ), permitted_chunks AS (
        SELECT c.* FROM chunks AS c JOIN documents AS d ON d.id = c.document_id
        LEFT JOIN principal AS u ON TRUE
        WHERE d.tenant_id = :tenant_id
            AND (CAST(:user_id AS bigint) IS NULL OR (u.id IS NOT NULL AND u.role <> 'auditor'))
            AND NOT (coalesce(u.role, '') = 'platform_admin' AND c.classification IN ('confidential', 'restricted'))
            AND NOT EXISTS (SELECT 1 FROM applicable_acl AS a WHERE a.chunk_id = c.id AND a.effect = 'deny')
            AND (
                c.classification = 'public' OR
                (c.classification = 'internal' AND u.dept_code = d.owner_dept) OR
                EXISTS (SELECT 1 FROM applicable_acl AS a WHERE a.chunk_id = c.id AND a.effect = 'allow')
            )
    ), dated_documents AS (
        SELECT d.* FROM documents AS d WHERE d.tenant_id = :tenant_id
            AND (d.status = 'active' OR (CAST(:requested_version AS text) IS NOT NULL AND d.status = 'archived'))
            AND (d.effective_at IS NULL OR d.effective_at <= CAST((statement_timestamp() AT TIME ZONE 'UTC') AS date))
            AND (CAST(:requested_version AS text) IS NOT NULL OR d.expire_at IS NULL OR d.expire_at > CAST((statement_timestamp() AT TIME ZONE 'UTC') AS date))
    ), current_series AS (
        SELECT DISTINCT ON (dedupe_scope, series_key) id
        FROM dated_documents WHERE series_key IS NOT NULL
        ORDER BY dedupe_scope, series_key, effective_at DESC
    ), current_documents AS (
        SELECT d.* FROM dated_documents AS d
        WHERE (CAST(:requested_series AS text) IS NULL OR d.series_key = :requested_series)
          AND CASE WHEN CAST(:requested_version AS text) IS NOT NULL
              THEN lower(d.version) = lower(:requested_version) AND d.series_key IS NOT NULL
              ELSE (d.series_key IS NULL OR d.id IN (SELECT id FROM current_series)) END
          AND NOT EXISTS (
              SELECT 1 FROM dated_documents conflict
              WHERE d.series_key IS NOT NULL AND conflict.series_key = d.series_key
                AND ((conflict.effective_at = d.effective_at AND conflict.version IS DISTINCT FROM d.version)
                     OR (CAST(:requested_version AS text) IS NOT NULL AND lower(conflict.version) = lower(d.version)
                         AND conflict.effective_at IS DISTINCT FROM d.effective_at)
                     OR (CAST(:requested_version AS text) IS NULL AND conflict.id IN (SELECT id FROM current_series)
                         AND (conflict.version, conflict.effective_at) IS DISTINCT FROM (d.version, d.effective_at)))
          )
    ), visible_chunks AS (
        SELECT c.*, d.source_uri FROM permitted_chunks AS c JOIN current_documents AS d ON d.id = c.document_id
    )
"""


class VersionMetadataMissing(ValueError):
    pass


async def visible_chunk_ids(
    engine: AsyncEngine, tenant_id: int, user_id: int, chunk_ids: Sequence[int]
) -> set[int]:
    if not chunk_ids:
        return set()
    async with engine.connect() as connection:
        result = await connection.execute(
            visible_query(f"WITH {VISIBLE_CHUNKS} SELECT id FROM visible_chunks WHERE id = ANY(:chunk_ids)"),
            {"tenant_id": tenant_id, "user_id": user_id, "chunk_ids": list(chunk_ids)},
        )
        return set(result.scalars())


async def verified_evidence(
    engine: AsyncEngine, tenant_id: int, user_id: int, chunk_ids: Sequence[int], *, same_classification: bool = False,
    required_quotes: Sequence[tuple[int, str]] = (),
) -> tuple[set[int], list[dict], dict[int, int]]:
    async with engine.connect() as connection:
        rows = (await connection.execute(visible_query(f"""
            WITH {VISIBLE_CHUNKS}, quoted AS (
                SELECT chunk_id, snippet FROM jsonb_to_recordset(CAST(:quotes AS jsonb)) AS q(chunk_id bigint, snippet text)
            )
            SELECT array_agg(c.id) AS chunk_ids, array_agg(DISTINCT c.classification) AS classifications,
                d.id AS document_id, d.version, d.effective_at, d.series_key, d.source_priority,
                EXISTS (
                    SELECT 1 FROM dated_documents AS older JOIN permitted_chunks AS p ON p.document_id = older.id
                    WHERE older.dedupe_scope = d.dedupe_scope AND older.series_key = d.series_key
                        AND older.effective_at < d.effective_at
                ) AS has_previous
            FROM visible_chunks AS c JOIN current_documents AS d ON d.id = c.document_id
            WHERE c.id = ANY(:chunk_ids)
                AND NOT EXISTS (SELECT 1 FROM quoted AS q WHERE q.chunk_id = c.id AND strpos(c.content, q.snippet) = 0)
            GROUP BY d.id, d.version, d.effective_at, d.series_key, d.dedupe_scope, d.source_priority ORDER BY d.id
        """), {"tenant_id": tenant_id, "user_id": user_id, "chunk_ids": list(chunk_ids),
               "quotes": dumps([{"chunk_id": key, "snippet": quote} for key, quote in required_quotes])})).mappings().all()
    if same_classification and len({level for row in rows for level in row["classifications"]}) > 1:
        return set(), [], {}
    if any(re.fullmatch(r"[vV]\d+(?:\.\d+)*", row["version"] or "") and not row["series_key"] for row in rows):
        raise VersionMetadataMissing("Version-labelled evidence has no explicit document series")
    versions = [
        {"document_id": row["document_id"], "version": row["version"], "effective_at": row["effective_at"].isoformat(),
         "has_previous": row["has_previous"]}
        for row in rows if row["series_key"]
    ]
    return {chunk_id for row in rows for chunk_id in row["chunk_ids"]}, versions, {
        row["document_id"]: row["source_priority"] for row in rows
    }
