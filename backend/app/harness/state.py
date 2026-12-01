from json import dumps, loads
from typing import Literal
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from ..llm.gateway import estimated_cost

HARNESS_VERSION = "0.27.1"
MAX_RESUMES = 2
RunStatus = Literal["running", "waiting_approval", "succeeded", "refused", "failed"]


class TraceStep(BaseModel):
    seq: int
    step_type: str
    details: dict
    latency_ms: int | None = None


class RunTrace(BaseModel):
    run_id: int
    status: str
    harness_version: str
    steps: list[TraceStep]
    resume_seq: int | None = None


async def start_run(engine: AsyncEngine, tenant_id: int, session_id: UUID, user_id: int) -> int:
    async with engine.begin() as connection:
        result = await connection.execute(
            text("""
                INSERT INTO agent_runs (tenant_id, session_id, harness_version, status, owner_user_id)
                VALUES (:tenant_id, :session_id, :version, 'running', :user_id) RETURNING id
            """),
            {"tenant_id": tenant_id, "session_id": session_id, "version": HARNESS_VERSION, "user_id": user_id},
        )
        return result.scalar_one()


async def append_step(
    engine: AsyncEngine,
    run_id: int,
    step_type: str,
    details: dict,
    latency_ms: int | None = None,
    final_status: RunStatus | None = None,
    *, snapshot: dict | None = None,
) -> TraceStep:
    async with engine.begin() as connection:
        return await append_step_on(connection, run_id, step_type, details, latency_ms, new_status=final_status, snapshot=snapshot)


async def append_step_on(
    connection: AsyncConnection, run_id: int, step_type: str, details: dict, latency_ms: int | None = None,
    *, expected_status: RunStatus = "running", new_status: RunStatus | None = None, snapshot: dict | None = None,
) -> TraceStep:
    seq = await connection.scalar(text("""
        UPDATE agent_runs
        SET step_count = step_count + 1, status = coalesce(CAST(:new_status AS text), status),
            state_snapshot = CASE
                WHEN CAST(:new_status AS text) IS NOT NULL AND :new_status <> 'running' THEN NULL
                ELSE coalesce(CAST(:snapshot AS jsonb), state_snapshot) END,
            finished_at = CASE WHEN CAST(:new_status AS text) IN ('succeeded','refused','failed') THEN now() ELSE finished_at END
        WHERE id = :run_id AND status = :expected_status RETURNING step_count
    """), {"run_id": run_id, "new_status": new_status, "expected_status": expected_status,
            "snapshot": dumps(snapshot) if snapshot is not None else None})
    if seq is None:
        raise ValueError("Run state changed before appending a step.")
    stored_details = details
    if attempts := details.get("model_attempts"):
        costs = [estimated_cost(item["tier"], item.get("prompt_tokens"), item.get("completion_tokens")) for item in attempts]
        stored_details = {**details, "model_cost_estimates": costs}
    await connection.execute(text("""
        INSERT INTO agent_steps (run_id, seq, step_type, output_json, latency_ms)
        VALUES (:run_id, :seq, :step_type, CAST(:details AS jsonb), :latency_ms)
    """), {"run_id": run_id, "seq": seq, "step_type": step_type, "details": dumps(stored_details), "latency_ms": latency_ms})
    return TraceStep(seq=seq, step_type=step_type, details=details, latency_ms=latency_ms)


async def get_trace(engine: AsyncEngine, run_id: int, tenant_id: int, user_id: int, *, auditor: bool) -> RunTrace | None:
    async with engine.connect() as connection:
        result = await connection.execute(
            text("""
                SELECT r.status, r.harness_version, s.seq, s.step_type,
                    CASE WHEN r.owner_user_id = :user_id AND r.status = 'running' AND r.state_snapshot IS NOT NULL
                        AND r.resume_count < :max_resumes THEN r.step_count END AS resume_seq,
                    CAST(s.output_json - 'model_cost_estimates' AS text) AS details, s.latency_ms
                FROM agent_runs AS r LEFT JOIN agent_steps AS s ON s.run_id = r.id
                WHERE r.id = :run_id AND r.tenant_id = :tenant_id
                    AND (r.owner_user_id = :user_id OR :auditor)
                ORDER BY s.seq
            """),
            {"run_id": run_id, "tenant_id": tenant_id, "user_id": user_id, "auditor": auditor, "max_resumes": MAX_RESUMES},
        )
        rows = result.mappings().all()
    if not rows:
        return None
    return RunTrace(
        run_id=run_id,
        status=rows[0]["status"],
        harness_version=rows[0]["harness_version"],
        resume_seq=rows[0]["resume_seq"],
        steps=[TraceStep(**{**row, "details": loads(row["details"])}) for row in rows if row["seq"] is not None],
    )
