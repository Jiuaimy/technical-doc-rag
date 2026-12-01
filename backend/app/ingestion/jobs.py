import asyncio
from collections.abc import Mapping
from logging import getLogger
from typing import Any
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from .embedder import embed_passages
from .markdown import Section
from .parsers import InvalidDocument, prepare_chunks

logger = getLogger(__name__)
MAX_ATTEMPTS = 3


async def claim_job(engine: AsyncEngine):
    async with engine.begin() as connection:
        await connection.execute(text("""
            UPDATE ingest_jobs SET status = 'failed', error_code = 'worker_timeout',
                lease_token = NULL, lease_until = NULL, updated_at = now()
            WHERE status = 'processing' AND lease_until <= now() AND attempts >= :max_attempts
        """), {"max_attempts": MAX_ATTEMPTS})
        result = await connection.execute(text("""
            WITH candidate AS (
                SELECT id FROM ingest_jobs
                WHERE attempts < :max_attempts AND (
                    (status = 'queued' AND available_at <= now()) OR
                    (status = 'processing' AND lease_until <= now())
                )
                ORDER BY available_at, id LIMIT 1 FOR UPDATE SKIP LOCKED
            )
            UPDATE ingest_jobs AS j SET status = 'processing', attempts = j.attempts + 1,
                lease_token = :lease, lease_until = now() + interval '3 minutes', updated_at = now()
            FROM candidate, documents AS d WHERE j.id = candidate.id AND d.id = j.document_id
            RETURNING j.id, j.document_id, j.attempts, j.lease_token, j.source_bytes, d.source_name,
                d.initial_classification, d.created_by, d.tenant_id, d.owner_dept
        """), {"max_attempts": MAX_ATTEMPTS, "lease": uuid4()})
        return result.mappings().first()


async def complete_job(engine: AsyncEngine, job: Mapping[str, Any], title: str, sections: list[Section], vectors: list[str]) -> None:
    async with engine.begin() as connection:
        still_owned = await connection.scalar(text("""
            UPDATE ingest_jobs SET status = 'ready', lease_token = NULL, lease_until = NULL, error_code = NULL, updated_at = now()
            WHERE id = :id AND status = 'processing' AND lease_token = :lease AND lease_until > now()
            RETURNING document_id
        """), {"id": job["id"], "lease": job["lease_token"]})
        if still_owned is None:
            return
        await connection.execute(text("""
            INSERT INTO chunks (document_id, ordinal, heading_path, content, classification, page, embedding)
            VALUES (:doc, :ordinal, :headings, :content, :level, :page, CAST(:embedding AS vector))
        """), [
            {"doc": still_owned, "ordinal": ordinal, "headings": section.heading_path, "content": section.content,
             "level": job["initial_classification"], "page": section.page, "embedding": embedding}
            for ordinal, (section, embedding) in enumerate(zip(sections, vectors, strict=True))
        ])
        await connection.execute(text("UPDATE documents SET title = :title WHERE id = :id"), {"id": still_owned, "title": title})
        if job["initial_classification"] in {"confidential", "restricted"}:
            await connection.execute(text("""
                INSERT INTO chunk_acl (chunk_id, subject_type, subject_id, effect)
                SELECT c.id, 'user', CAST(u.id AS text), 'allow'
                FROM chunks AS c JOIN users AS u ON u.id = :creator
                WHERE c.document_id = :document_id AND u.tenant_id = :tenant
                    AND u.role = 'dept_admin' AND u.dept_code = :dept AND u.status = 'active'
            """), {"document_id": still_owned, "creator": job["created_by"], "tenant": job["tenant_id"], "dept": job["owner_dept"]})


async def fail_job(engine: AsyncEngine, job: Mapping[str, Any], code: str, *, retryable: bool) -> None:
    retry = retryable and job["attempts"] < MAX_ATTEMPTS
    async with engine.begin() as connection:
        await connection.execute(text("""
            UPDATE ingest_jobs SET status = :status, error_code = :code, lease_token = NULL, lease_until = NULL,
                available_at = now() + (:delay * interval '1 second'), updated_at = now()
            WHERE id = :id AND status = 'processing' AND lease_token = :lease AND lease_until > now()
        """), {"id": job["id"], "lease": job["lease_token"], "status": "queued" if retry else "failed",
                "code": code, "delay": 2 ** job["attempts"] if retry else 0})


async def process_next(engine: AsyncEngine) -> bool:
    job = await claim_job(engine)
    if job is None:
        return False
    try:
        title, sections = await asyncio.to_thread(prepare_chunks, job["source_bytes"], job["source_name"])
        passages = [" / ".join(section.heading_path)[:120] + "\n" + section.content for section in sections]
        vectors = await asyncio.wait_for(asyncio.to_thread(embed_passages, passages), timeout=120)
        await complete_job(engine, job, title, sections, vectors)
    except InvalidDocument as error:
        await fail_job(engine, job, str(error), retryable=False)
    except Exception as error:
        logger.warning("Ingestion job %s failed: %s", job["id"], type(error).__name__)
        await fail_job(engine, job, "processing_failed", retryable=True)
    return True
