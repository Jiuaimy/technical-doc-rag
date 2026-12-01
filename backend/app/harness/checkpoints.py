from contextlib import asynccontextmanager
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..auth.session import Principal
from .context import TopicContext
from .multihop import HopProgress, Plan
from .singlehop import SingleProgress
from .state import MAX_RESUMES


class Checkpoint(BaseModel):
    question: str
    search_query: str | None = None
    session_id: UUID
    top_k: int
    action: str | None
    plan: Plan | None = None
    prior_context: TopicContext | None = None
    context: TopicContext | None = None
    progress: HopProgress | None = None
    single: SingleProgress | None = None
    document_series: str | None = None
    document_version: str | None = None


class PendingRun(BaseModel):
    run_id: int
    seq: int
    question: str


async def latest_checkpoint(engine: AsyncEngine, user: Principal, session_id: UUID) -> PendingRun | None:
    async with engine.connect() as connection:
        row = (await connection.execute(text("""
            SELECT id AS run_id, step_count AS seq, state_snapshot->>'question' AS question
            FROM agent_runs WHERE tenant_id = :tenant AND owner_user_id = :owner AND session_id = :session
              AND status = 'running' AND state_snapshot IS NOT NULL AND resume_count < :limit
            ORDER BY created_at DESC, id DESC LIMIT 1
        """), {"tenant": user.tenant_id, "owner": user.id, "session": session_id, "limit": MAX_RESUMES})).mappings().first()
    return PendingRun.model_validate(row) if row else None


@asynccontextmanager
async def execution_lock(engine: AsyncEngine, run_id: int):
    # The transaction owns the lock across commits made by the Harness pipeline.
    # PostgreSQL releases it when the API connection or process dies.
    async with engine.begin() as connection:
        yield await connection.scalar(text("SELECT pg_try_advisory_xact_lock(-CAST(:run_id AS bigint))"), {"run_id": run_id})


async def checkpoint_target(engine: AsyncEngine, user: Principal, run_id: int, seq: int) -> str | None:
    async with engine.connect() as connection:
        return await connection.scalar(text("""
            SELECT status FROM agent_runs WHERE id = :run_id AND tenant_id = :tenant AND owner_user_id = :owner
              AND (state_snapshot IS NOT NULL OR resumed_from_seq = :seq)
        """), {"run_id": run_id, "tenant": user.tenant_id, "owner": user.id, "seq": seq})


async def claim_checkpoint(engine: AsyncEngine, user: Principal, run_id: int, seq: int) -> Checkpoint | None:
    async with engine.begin() as connection:
        snapshot = await connection.scalar(text("""
            UPDATE agent_runs SET resume_count = resume_count + 1, resumed_from_seq = :seq
            WHERE id = :run_id AND tenant_id = :tenant AND owner_user_id = :owner AND step_count = :seq
              AND status = 'running' AND state_snapshot IS NOT NULL AND resume_count < :limit
            RETURNING CAST(state_snapshot AS text)
        """), {"run_id": run_id, "tenant": user.tenant_id, "owner": user.id, "seq": seq, "limit": MAX_RESUMES})
    return Checkpoint.model_validate_json(snapshot) if snapshot else None
