from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from ..auth.session import PlatformAdmin, Principal
from ..evals.fixture import valid_public_anchor

router = APIRouter(prefix="/api/v1", tags=["feedback evaluation cases"])
Identifier = Annotated[int, Path(ge=1, le=2**63 - 1)]
SourceColumn = Literal["source_message_id", "source_run_id"]


class CandidateInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500)
    expect: Literal["answer", "refuse"]
    gold_anchor: str | None = Field(default=None, min_length=2, max_length=160)


class FeedbackCandidateInput(CandidateInput):
    feedback_revision: int = Field(ge=1, le=2**31 - 1, strict=True)


class Candidate(BaseModel):
    id: int
    source_message_id: int | None
    source_run_id: int | None
    revision: int
    question: str
    expect: Literal["answer", "refuse"]
    gold_anchor: str | None
    accepted_at: datetime | None
    source_current: bool
    trial_id: int | None
    trial_status: Literal["queued", "running", "completed", "failed"] | None
    trial_passed: bool | None


async def candidate_view(
    connection: AsyncConnection, identifier: int, tenant_id: int, column: Literal["id", "source_message_id", "source_run_id"],
) -> Candidate | None:
    row = (await connection.execute(text(f"""
        SELECT c.id, c.source_message_id, c.source_run_id, c.revision, c.question, c.expect, c.gold_anchor, c.accepted_at,
            validity.source_current,
            trial.id AS trial_id, trial.status AS trial_status, trial.gate_passed AS trial_passed
        FROM eval_cases AS c JOIN eval_case_validity AS validity ON validity.id = c.id
        LEFT JOIN LATERAL (
            SELECT id, status, gate_passed FROM eval_runs
            WHERE case_id = c.id AND case_revision = c.revision AND tenant_id = c.tenant_id AND suite = 'trial'
            ORDER BY id DESC LIMIT 1
        ) AS trial ON TRUE
        WHERE c.{column} = :identifier AND c.tenant_id = :tenant
    """), {"identifier": identifier, "tenant": tenant_id})).mappings().first()
    return Candidate.model_validate(row) if row else None


async def lock_feedback(connection: AsyncConnection, message_id: int, tenant_id: int) -> int:
    row = (await connection.execute(text("""
        SELECT f.revision, f.quality FROM feedback AS f JOIN messages AS m ON m.id = f.message_id JOIN agent_runs AS r ON r.id = m.run_id
        WHERE f.message_id = :id AND r.tenant_id = :tenant FOR UPDATE OF f
    """), {"id": message_id, "tenant": tenant_id})).mappings().first()
    if row is None:
        raise HTTPException(404, "没有找到该反馈样本。")
    if row["quality"] is None:
        raise HTTPException(409, "请先完成反馈复核。")
    return row["revision"]


async def lock_execution_review(connection: AsyncConnection, run_id: int, tenant_id: int) -> None:
    reviewed = await connection.scalar(text("""
        SELECT e.run_id FROM execution_reviews AS e JOIN agent_runs AS r ON r.id = e.run_id
        WHERE e.run_id = :id AND r.tenant_id = :tenant FOR UPDATE OF e
    """), {"id": run_id, "tenant": tenant_id})
    if reviewed is None:
        raise HTTPException(404, "没有找到该已复核的执行异常。")


def validate_reproduction(body: CandidateInput) -> None:
    if body.expect == "answer" and (not body.gold_anchor or not valid_public_anchor(body.gold_anchor)):
        raise HTTPException(422, "证据短语须唯一命中固定评测语料中当前有效的公开片段。")
    if body.expect == "refuse" and body.gold_anchor is not None:
        raise HTTPException(422, "预期拒答的用例请留空证据短语。")


async def store_candidate(
    connection: AsyncConnection, column: SourceColumn, identifier: int, revision: int, body: CandidateInput, user: Principal,
) -> Candidate:
    await connection.execute(text(f"""
        INSERT INTO eval_cases (tenant_id, {column}, source_revision, question, expect, gold_anchor, updated_by)
        VALUES (:tenant, :identifier, :source_revision, :question, :expect, :anchor, :user_id)
        ON CONFLICT ({column}) DO UPDATE SET
            source_revision = excluded.source_revision, question = excluded.question, expect = excluded.expect,
            gold_anchor = excluded.gold_anchor, updated_by = excluded.updated_by, revision = eval_cases.revision + 1,
            updated_at = now(), accepted_at = NULL
        WHERE eval_cases.tenant_id = excluded.tenant_id AND
            (eval_cases.source_revision, eval_cases.question, eval_cases.expect, eval_cases.gold_anchor)
            IS DISTINCT FROM (excluded.source_revision, excluded.question, excluded.expect, excluded.gold_anchor)
    """), {"tenant": user.tenant_id, "identifier": identifier, "source_revision": revision, "question": body.question,
            "expect": body.expect, "anchor": body.gold_anchor, "user_id": user.id})
    result = await candidate_view(connection, identifier, user.tenant_id, column)
    if result is None:
        raise HTTPException(409, "候选用例的来源已变化，请刷新后重试。")
    return result


@router.get("/feedback/{message_id}/eval-case")
async def get_candidate(message_id: Identifier, request: Request, response: Response, user: PlatformAdmin) -> Candidate | None:
    async with request.app.state.engine.connect() as connection:
        result = await candidate_view(connection, message_id, user.tenant_id, "source_message_id")
    response.headers["Cache-Control"] = "no-store"
    return result


@router.put("/feedback/{message_id}/eval-case")
async def save_candidate(message_id: Identifier, body: FeedbackCandidateInput, request: Request, response: Response, user: PlatformAdmin) -> Candidate:
    validate_reproduction(body)
    async with request.app.state.engine.begin() as connection:
        revision = await lock_feedback(connection, message_id, user.tenant_id)
        if revision != body.feedback_revision:
            raise HTTPException(409, "反馈已变化，请刷新复核记录。")
        result = await store_candidate(connection, "source_message_id", message_id, revision, body, user)
    response.headers["Cache-Control"] = "no-store"
    return result


@router.get("/execution-review/{run_id}/eval-case")
async def get_execution_candidate(run_id: Identifier, request: Request, response: Response, user: PlatformAdmin) -> Candidate | None:
    async with request.app.state.engine.connect() as connection:
        result = await candidate_view(connection, run_id, user.tenant_id, "source_run_id")
    response.headers["Cache-Control"] = "no-store"
    return result


@router.put("/execution-review/{run_id}/eval-case")
async def save_execution_candidate(run_id: Identifier, body: CandidateInput, request: Request, response: Response, user: PlatformAdmin) -> Candidate:
    validate_reproduction(body)
    async with request.app.state.engine.begin() as connection:
        await lock_execution_review(connection, run_id, user.tenant_id)
        result = await store_candidate(connection, "source_run_id", run_id, 1, body, user)
    response.headers["Cache-Control"] = "no-store"
    return result


@router.post("/evals/cases/{case_id}:accept")
async def accept_candidate(case_id: Identifier, request: Request, response: Response, user: PlatformAdmin) -> Candidate:
    async with request.app.state.engine.begin() as connection:
        source = (await connection.execute(text("""
            SELECT source_message_id, source_run_id FROM eval_cases WHERE id = :id AND tenant_id = :tenant
        """), {"id": case_id, "tenant": user.tenant_id})).mappings().first()
        if source is None:
            raise HTTPException(404, "没有找到该候选用例。")
        if source["source_message_id"] is not None:
            await lock_feedback(connection, source["source_message_id"], user.tenant_id)
        else:
            await lock_execution_review(connection, source["source_run_id"], user.tenant_id)
        candidate = await candidate_view(connection, case_id, user.tenant_id, "id")
        if candidate is None or not candidate.source_current or candidate.trial_status != "completed" or not candidate.trial_passed:
            raise HTTPException(409, "请复核当前样本，并先通过当前版本的单例试跑。")
        if candidate.gold_anchor and not valid_public_anchor(candidate.gold_anchor):
            raise HTTPException(409, "公开证据已变化，请更新候选用例。")
        await connection.execute(text("""
            UPDATE eval_cases SET accepted_at = coalesce(accepted_at, now()) WHERE id = :id AND tenant_id = :tenant
        """), {"id": case_id, "tenant": user.tenant_id})
        result = await candidate_view(connection, case_id, user.tenant_id, "id")
    response.headers["Cache-Control"] = "no-store"
    return result
