from datetime import datetime
from json import dumps
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from ..auth.session import PlatformAdmin
from ..evals.dataset import load_dataset, question_key
from ..evals.training_data import training_record

router = APIRouter(prefix="/api/v1/evals", tags=["training examples"])
CaseId = Annotated[int, Path(ge=1, le=2**63 - 1)]
EXPORT_HEADERS = {"Cache-Control": "no-store", "Content-Disposition": 'attachment; filename="knowforge-training.jsonl"'}

CASE_COLUMNS = "c.id, c.revision, c.question, c.expect, c.gold_anchor, c.source_run_id"


class TrainingInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    case_revision: int = Field(ge=1, le=2**31 - 1, strict=True)
    distractor_anchor: str = Field(min_length=2, max_length=160)
    confirm_reviewed: Literal[True]


class TrainingApproval(BaseModel):
    case_revision: int
    distractor_anchor: str
    approved_at: datetime
    revoked_at: datetime | None


def fixed_question_keys() -> set[str]:
    cases, _ = load_dataset()
    return {question_key(case[field]) for case in cases for field in ("question", "previous") if isinstance(case.get(field), str)}


async def training_approval(connection: AsyncConnection, case_id: int, tenant_id: int) -> TrainingApproval | None:
    row = (await connection.execute(text("""
        SELECT t.case_revision, t.distractor_anchor, t.approved_at, t.revoked_at
        FROM training_examples AS t JOIN eval_cases AS c ON c.id = t.case_id AND c.revision = t.case_revision
        WHERE t.case_id = :case_id AND t.tenant_id = :tenant AND c.tenant_id = :tenant
    """), {"case_id": case_id, "tenant": tenant_id})).mappings().first()
    return TrainingApproval.model_validate(row) if row else None


@router.get("/cases/{case_id}/training-example")
async def get_approval(case_id: CaseId, request: Request, response: Response, user: PlatformAdmin) -> TrainingApproval | None:
    async with request.app.state.engine.connect() as connection:
        approval = await training_approval(connection, case_id, user.tenant_id)
    response.headers["Cache-Control"] = "no-store"
    return approval


@router.put("/cases/{case_id}/training-example")
async def approve_training(case_id: CaseId, body: TrainingInput, request: Request, response: Response, user: PlatformAdmin) -> TrainingApproval:
    scope = {"case_id": case_id, "tenant": user.tenant_id}
    async with request.app.state.engine.begin() as connection:
        case = (await connection.execute(text(f"""
            SELECT {CASE_COLUMNS}, c.accepted_at, validity.source_current
            FROM eval_cases AS c JOIN eval_case_validity AS validity ON validity.id = c.id
            WHERE c.id = :case_id AND c.tenant_id = :tenant FOR UPDATE OF c
        """), scope)).mappings().first()
        if case is None:
            raise HTTPException(404, "没有找到该候选用例。")
        if not case["accepted_at"] or not case["source_current"] or case["revision"] != body.case_revision:
            raise HTTPException(409, "请先试跑并收录当前版本的用例。")
        key = question_key(case["question"])
        if key in fixed_question_keys():
            raise HTTPException(409, "该问题已在固定评测集中保留，不能用于训练导出。")
        example = training_record(case, body.distractor_anchor)
        if example is None:
            raise HTTPException(422, "干扰短语须唯一命中当前有效的公开原句，并与答案证据不同。")
        _, digest = example
        result = (await connection.execute(text("""
            INSERT INTO training_examples (case_id, case_revision, tenant_id, question_key, distractor_anchor,
                                           evidence_sha256, approved_by)
            VALUES (:case_id, :revision, :tenant, :key, :distractor, :digest, :user_id)
            ON CONFLICT (case_id, case_revision) DO UPDATE SET
                distractor_anchor = excluded.distractor_anchor, evidence_sha256 = excluded.evidence_sha256,
                approved_by = excluded.approved_by, approved_at = now(), revoked_at = NULL
            WHERE training_examples.tenant_id = excluded.tenant_id
              AND (training_examples.evidence_sha256 IS DISTINCT FROM excluded.evidence_sha256 OR training_examples.revoked_at IS NOT NULL)
            RETURNING case_revision, distractor_anchor, approved_at, revoked_at
        """), {**scope, "revision": case["revision"], "key": key, "distractor": body.distractor_anchor,
               "digest": digest, "user_id": user.id})).mappings().first()
        approval = TrainingApproval.model_validate(result) if result else await training_approval(connection, case_id, user.tenant_id)
        if approval is None:
            raise HTTPException(409, "训练样本已变化，请刷新后重试。")
    response.headers["Cache-Control"] = "no-store"
    return approval


@router.delete("/cases/{case_id}/training-example")
async def revoke_training(case_id: CaseId, request: Request, response: Response, user: PlatformAdmin) -> TrainingApproval:
    async with request.app.state.engine.begin() as connection:
        row = (await connection.execute(text("""
            UPDATE training_examples AS t SET revoked_at = coalesce(t.revoked_at, now())
            FROM eval_cases AS c WHERE c.id = t.case_id AND c.revision = t.case_revision AND c.tenant_id = :tenant
              AND t.case_id = :case_id AND t.tenant_id = :tenant
            RETURNING t.case_revision, t.distractor_anchor, t.approved_at, t.revoked_at
        """), {"case_id": case_id, "tenant": user.tenant_id})).mappings().first()
    if row is None:
        raise HTTPException(404, "没有找到该训练样本。")
    response.headers["Cache-Control"] = "no-store"
    return TrainingApproval.model_validate(row)


@router.get("/training-examples.jsonl", response_class=Response)
async def export_training(request: Request, user: PlatformAdmin) -> Response:
    async with request.app.state.engine.connect() as connection:
        rows = (await connection.execute(text(f"""
            SELECT {CASE_COLUMNS}, t.question_key, t.distractor_anchor, t.evidence_sha256
            FROM training_examples AS t JOIN eval_cases AS c ON c.id = t.case_id AND c.revision = t.case_revision
            JOIN eval_case_validity AS validity ON validity.id = c.id
            WHERE t.tenant_id = :tenant AND c.tenant_id = :tenant AND t.revoked_at IS NULL
              AND c.accepted_at IS NOT NULL AND validity.source_current
            ORDER BY c.id
        """), {"tenant": user.tenant_id})).mappings().all()
    seen = fixed_question_keys()
    lines = []
    for row in rows:
        if row["question_key"] in seen:
            continue
        example = training_record(row, row["distractor_anchor"])
        if example is None or example[1] != row["evidence_sha256"]:
            continue
        seen.add(row["question_key"])
        lines.append(dumps(example[0], ensure_ascii=False) + "\n")
    if not lines:
        raise HTTPException(404, "当前企业没有可导出的已批准训练样本。")
    return Response("".join(lines), media_type="application/x-ndjson", headers={**EXPORT_HEADERS, "X-Sample-Count": str(len(lines))})
