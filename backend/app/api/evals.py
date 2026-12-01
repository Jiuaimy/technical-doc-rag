from datetime import datetime
from json import dumps, loads
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text

from ..auth.session import PlatformAdmin
from ..evals.dataset import candidate_case, load_dataset, question_key, snapshot_digest

router = APIRouter(prefix="/api/v1/evals/runs", tags=["evaluation"])
SUMMARY = "id, baseline_id, top_k, suite, case_id, status, cases_done, case_count, gate_passed, error_code, created_at, started_at, finished_at"


RunId = Annotated[int, Path(ge=1, le=2**63 - 1)]


class EvalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    top_k: int = Field(default=5, ge=1, le=5, strict=True)
    baseline_id: int | None = Field(default=None, ge=1, le=2**63 - 1, strict=True)
    suite: Literal["fixed", "expanded"] = "fixed"
    case_id: int | None = Field(default=None, ge=1, le=2**63 - 1, strict=True)


class EvalSummary(BaseModel):
    id: int
    baseline_id: int | None
    top_k: int
    suite: Literal["fixed", "trial", "expanded"]
    case_id: int | None
    status: Literal["queued", "running", "completed", "failed"]
    cases_done: int
    case_count: int
    gate_passed: bool | None
    error_code: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class EvalPage(BaseModel):
    items: list[EvalSummary]
    next_before: int | None


class EvalRun(EvalSummary):
    report: dict | None


@router.post("", status_code=202)
async def enqueue(body: EvalRequest, request: Request, response: Response, user: PlatformAdmin) -> EvalSummary:
    cases, digest = load_dataset()
    snapshot = None
    case_revision = None
    suite = body.suite
    if body.case_id is not None and (body.baseline_id is not None or body.suite != "fixed" or body.top_k != 5):
        raise HTTPException(422, "候选用例以默认深度单独试跑。")
    async with request.app.state.engine.begin() as connection:
        if body.case_id is not None:
            case = (await connection.execute(text("""
                SELECT c.id, c.revision, c.question, c.expect, c.gold_anchor, c.source_run_id, validity.source_current
                FROM eval_cases AS c JOIN eval_case_validity AS validity ON validity.id = c.id
                WHERE c.id = :id AND c.tenant_id = :tenant
            """), {"id": body.case_id, "tenant": user.tenant_id})).mappings().first()
            if case is None:
                raise HTTPException(404, "没有找到该候选用例。")
            if not case["source_current"]:
                raise HTTPException(409, "用例来源已变化，请复核并重新保存候选用例。")
            suite, case_revision = "trial", case["revision"]
            snapshot = [candidate_case(case)]
        elif suite == "expanded":
            accepted = (await connection.execute(text("""
                SELECT c.id, c.question, c.expect, c.gold_anchor, c.source_run_id,
                       ARRAY(SELECT DISTINCT t.question_key FROM training_examples AS t WHERE t.tenant_id = :tenant) AS training_keys
                FROM eval_cases AS c
                JOIN eval_case_validity AS validity ON validity.id = c.id
                WHERE c.tenant_id = :tenant AND c.accepted_at IS NOT NULL AND validity.source_current
                  AND NOT EXISTS (SELECT 1 FROM training_examples AS t WHERE t.case_id = c.id AND t.tenant_id = :tenant)
                ORDER BY c.id
            """), {"tenant": user.tenant_id})).mappings().all()
            training_keys = set(accepted[0]["training_keys"]) if accepted else set()
            accepted = [case for case in accepted if question_key(case["question"]) not in training_keys]
            if not accepted:
                raise HTTPException(409, "当前企业还没有有效的已收录用例。")
            snapshot = [*cases, *(candidate_case(case) for case in accepted)]
        if snapshot is not None:
            cases, digest = snapshot, snapshot_digest(snapshot)
        if body.baseline_id is not None:
            baseline = await connection.scalar(text("""
                SELECT dataset_sha256 FROM eval_runs WHERE id = :id AND tenant_id = :tenant AND status = 'completed'
            """), {"id": body.baseline_id, "tenant": user.tenant_id})
            if baseline is None:
                raise HTTPException(404, "没有找到可用的基线报告。")
            if baseline != digest:
                raise HTTPException(409, "该基线与当前评测集版本不同。")
        row = (await connection.execute(text(f"""
            INSERT INTO eval_runs (tenant_id, requested_by, baseline_id, top_k, dataset_sha256, case_count, suite, case_id, case_revision, case_snapshot)
            SELECT u.tenant_id, u.id, :baseline, :top_k, :digest, :count, :suite, :case_id, :case_revision, CAST(:snapshot AS jsonb) FROM users AS u
            WHERE u.id = :user_id AND u.tenant_id = :tenant AND u.role = 'platform_admin' AND u.status = 'active'
            ON CONFLICT (tenant_id) WHERE status IN ('queued','running') DO NOTHING
            RETURNING {SUMMARY}
        """), {"tenant": user.tenant_id, "user_id": user.id, "baseline": body.baseline_id, "top_k": body.top_k,
                "digest": digest, "count": len(cases), "suite": suite, "case_id": body.case_id, "case_revision": case_revision,
                "snapshot": dumps(snapshot) if snapshot is not None else None})).mappings().first()
        if row is None:
            raise HTTPException(409, "当前无法提交，可能已有待运行或运行中的评测。")
    response.headers["Cache-Control"] = "no-store"
    return EvalSummary.model_validate(row)


@router.get("")
async def list_runs(
    request: Request, response: Response, user: PlatformAdmin,
    before: Annotated[int | None, Query(ge=1, le=2**63 - 1)] = None,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> EvalPage:
    async with request.app.state.engine.connect() as connection:
        rows = (await connection.execute(text(f"""
            SELECT {SUMMARY} FROM eval_runs WHERE tenant_id = :tenant AND (CAST(:before AS bigint) IS NULL OR id < :before)
            ORDER BY id DESC LIMIT :limit
        """), {"tenant": user.tenant_id, "before": before, "limit": page_size + 1})).mappings().all()
    response.headers["Cache-Control"] = "no-store"
    return EvalPage(items=[EvalSummary.model_validate(row) for row in rows[:page_size]],
                    next_before=rows[page_size - 1]["id"] if len(rows) > page_size else None)


@router.get("/{run_id}")
async def get_run(run_id: RunId, request: Request, response: Response, user: PlatformAdmin) -> EvalRun:
    async with request.app.state.engine.connect() as connection:
        row = (await connection.execute(text(f"""
            SELECT {SUMMARY}, CAST(report AS text) AS report FROM eval_runs WHERE tenant_id = :tenant AND id = :id
        """), {"tenant": user.tenant_id, "id": run_id})).mappings().first()
    if row is None:
        raise HTTPException(404, "没有找到该评测运行。")
    response.headers["Cache-Control"] = "no-store"
    return EvalRun.model_validate({**row, "report": loads(row["report"]) if row["report"] is not None else None})
