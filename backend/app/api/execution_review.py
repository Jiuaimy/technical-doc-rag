from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from ..auth.session import PlatformAdmin

router = APIRouter(prefix="/api/v1/execution-review", tags=["execution review"])
Identifier = Annotated[int, Path(ge=1, le=2**63 - 1)]
Signal = Literal["execution_failed", "invalid_model_output", "invalid_citations", "retrieval_slow", "answer_slow", "output_changed"]


class ExecutionSample(BaseModel):
    run_id: int
    harness_version: str
    status: str
    created_at: datetime
    reviewed_at: datetime | None
    signals: list[Signal]
    retrieval_ms: int | None
    answer_ms: int | None
    related_run_id: int | None


class ExecutionQueue(BaseModel):
    items: list[ExecutionSample]
    next_before: int | None


async def review_samples(
    connection: AsyncConnection, tenant: int, *,
    before: int | None = None, run_id: int | None = None, include_reviewed: bool = False, limit: int = 21,
) -> list[ExecutionSample]:
    rows = (await connection.execute(text("""
        SELECT r.id AS run_id, r.harness_version, r.status, r.created_at, review.reviewed_at,
               flags.signals, timings.retrieval_ms, timings.answer_ms, previous.run_id AS related_run_id
        FROM agent_runs AS r
        LEFT JOIN messages AS m ON m.run_id = r.id
        LEFT JOIN execution_reviews AS review ON review.run_id = r.id
        CROSS JOIN LATERAL (
            SELECT max(s.latency_ms) FILTER (WHERE s.step_type = 'retrieval') AS retrieval_ms,
                   CASE WHEN r.resume_count = 0 THEN
                       cast(extract(epoch FROM (
                           min(s.created_at) FILTER (WHERE s.step_type = 'guardrail') - r.created_at
                       )) * 1000 AS bigint)
                   END AS answer_ms,
                   bool_or(s.output_json->>'selection' = 'invalid_citations') AS invalid_citations
            FROM agent_steps AS s WHERE s.run_id = r.id
        ) AS timings
        LEFT JOIN LATERAL (
            SELECT history.run_id
            FROM messages AS history JOIN agent_runs AS prior ON prior.id = history.run_id
            WHERE history.comparison_input = m.comparison_input AND history.id < m.id
              AND history.comparison_output <> m.comparison_output
              AND prior.tenant_id = r.tenant_id AND prior.owner_user_id = r.owner_user_id
              AND prior.harness_version = r.harness_version AND prior.created_at >= now() - interval '30 days'
            ORDER BY history.id DESC LIMIT 1
        ) AS previous ON true
        CROSS JOIN LATERAL (
            SELECT array_remove(ARRAY[
                CASE WHEN r.status = 'failed' THEN 'execution_failed' END,
                CASE WHEN EXISTS (SELECT 1 FROM model_calls AS c WHERE c.run_id = r.id AND c.status = 'invalid_output')
                     THEN 'invalid_model_output' END,
                CASE WHEN timings.invalid_citations THEN 'invalid_citations' END,
                CASE WHEN timings.retrieval_ms > 800 THEN 'retrieval_slow' END,
                CASE WHEN timings.answer_ms > 8000 THEN 'answer_slow' END,
                CASE WHEN previous.run_id IS NOT NULL THEN 'output_changed' END
            ], NULL) AS signals
        ) AS flags
        WHERE r.tenant_id = :tenant AND r.status <> 'running' AND r.created_at >= now() - interval '30 days'
          AND (CAST(:run_id AS bigint) IS NULL OR r.id = :run_id)
          AND (CAST(:before AS bigint) IS NULL OR r.id < :before)
          AND (:include_reviewed OR review.run_id IS NULL) AND cardinality(flags.signals) > 0
        ORDER BY r.id DESC LIMIT :limit
    """), {"tenant": tenant, "before": before, "run_id": run_id, "include_reviewed": include_reviewed, "limit": limit})).mappings().all()
    return [ExecutionSample.model_validate(row) for row in rows]


@router.get("")
async def queue(
    request: Request, response: Response, user: PlatformAdmin,
    before: Annotated[int | None, Query(ge=1, le=2**63 - 1)] = None,
    page_size: Annotated[int, Query(ge=1, le=50)] = 20,
    include_reviewed: bool = False,
) -> ExecutionQueue:
    async with request.app.state.engine.connect() as connection:
        rows = await review_samples(connection, user.tenant_id, before=before, limit=page_size + 1, include_reviewed=include_reviewed)
    response.headers["Cache-Control"] = "no-store"
    return ExecutionQueue(items=rows[:page_size], next_before=rows[page_size - 1].run_id if len(rows) > page_size else None)


@router.put("/{run_id}")
async def mark_reviewed(run_id: Identifier, request: Request, response: Response, user: PlatformAdmin) -> ExecutionSample:
    async with request.app.state.engine.begin() as connection:
        rows = await review_samples(connection, user.tenant_id, run_id=run_id, include_reviewed=True, limit=1)
        if not rows:
            raise HTTPException(404, "没有找到该执行异常。")
        await connection.execute(text("""
            INSERT INTO execution_reviews (run_id, reviewed_by) VALUES (:run_id, :user_id)
            ON CONFLICT (run_id) DO NOTHING
        """), {"run_id": run_id, "user_id": user.id})
        reviewed_at = await connection.scalar(text("SELECT reviewed_at FROM execution_reviews WHERE run_id = :run_id"),
                                              {"run_id": run_id})
    response.headers["Cache-Control"] = "no-store"
    return rows[0].model_copy(update={"reviewed_at": reviewed_at})
