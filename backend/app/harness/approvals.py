from enum import StrEnum
from json import dumps
from typing import Literal
from uuid import UUID, uuid4

from anyio import fail_after
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from ..auth.session import Principal
from .state import TraceStep, append_step_on
from .tools import create_ticket_draft, draft_policy


class Decision(StrEnum):
    approve = "approve"
    reject = "reject"


class Approval(BaseModel):
    id: UUID
    run_id: int
    tool_name: str
    summary: str
    status: Literal["pending", "approved", "rejected", "saved"]
    checkpoint_seq: int
    draft_id: int | None = None


class MissingApproval(ValueError):
    pass


class InvalidTransition(ValueError):
    pass


APPROVAL_ROWS = """
    SELECT a.id, a.run_id, a.tool_name, CAST(a.requested_args AS text) AS requested_args,
        a.requested_args->>'summary' AS summary, a.requested_seq, a.decision_seq, a.decision,
        r.status AS run_status, r.step_count, d.id AS draft_id
    FROM approvals AS a JOIN agent_runs AS r ON r.id = a.run_id
        LEFT JOIN ticket_drafts AS d ON d.run_id = a.run_id
    WHERE r.tenant_id = :tenant_id AND r.owner_user_id = :owner_id
"""


def approval_view(row) -> Approval:
    status = {None: "pending", "approve": "approved", "reject": "rejected"}[row["decision"]]
    return Approval(id=row["id"], run_id=row["run_id"], tool_name=row["tool_name"], summary=row["summary"],
                    status="saved" if row["draft_id"] is not None else status,
                    checkpoint_seq=row["decision_seq"] or row["requested_seq"], draft_id=row["draft_id"])


async def request_approval(connection: AsyncConnection, run_id: int, tool_name: str, summary: str) -> tuple[Approval, TraceStep]:
    tool = draft_policy(tool_name)
    args = tool.input_schema.model_validate({"summary": summary}).model_dump()
    approval_id = uuid4()
    step = await append_step_on(connection, run_id, "approval", {
        "approval_id": str(approval_id), "tool_name": tool_name, "status": "waiting_approval",
        "risk_level": tool.risk_level, "schema_valid": True,
    }, new_status="waiting_approval")
    await connection.execute(text("""
        INSERT INTO approvals (id, run_id, tool_name, requested_args, requested_seq)
        VALUES (:id, :run_id, :tool_name, CAST(:args AS jsonb), :seq)
    """), {"id": approval_id, "run_id": run_id, "tool_name": tool_name, "args": dumps(args), "seq": step.seq})
    return Approval(id=approval_id, run_id=run_id, tool_name=tool_name, summary=args["summary"],
                    status="pending", checkpoint_seq=step.seq), step


async def list_approvals(engine: AsyncEngine, user: Principal, before: int | None, limit: int) -> list[Approval]:
    async with engine.connect() as connection:
        rows = (await connection.execute(text(f"""
            {APPROVAL_ROWS} AND (CAST(:before AS bigint) IS NULL OR a.run_id < :before)
            ORDER BY a.run_id DESC LIMIT :limit
        """), {"tenant_id": user.tenant_id, "owner_id": user.id, "before": before, "limit": limit})).mappings().all()
    return [approval_view(row) for row in rows]


async def locked_approval(connection: AsyncConnection, user: Principal, key: UUID | int) -> dict:
    column = "a.id" if isinstance(key, UUID) else "a.run_id"
    scope = {"tenant_id": user.tenant_id, "owner_id": user.id, "key": key}
    run = await connection.scalar(text(f"""
        SELECT r.id FROM agent_runs AS r JOIN approvals AS a ON a.run_id = r.id
        WHERE r.tenant_id = :tenant_id AND r.owner_user_id = :owner_id AND {column} = :key FOR UPDATE OF r
    """), scope)
    if run is None:
        raise MissingApproval
    # The second read sees changes committed by an earlier transaction while this one waited for the run lock.
    row = (await connection.execute(text(f"{APPROVAL_ROWS} AND a.run_id = :run_id"), {**scope, "run_id": run})).mappings().one()
    return dict(row)


async def decide_approval(engine: AsyncEngine, user: Principal, approval_id: UUID, decision: Decision) -> Approval:
    async with engine.begin() as connection:
        row = await locked_approval(connection, user, approval_id)
        if row["decision"] == decision:
            return approval_view(row)
        if row["decision"] is not None or row["run_status"] != "waiting_approval":
            raise InvalidTransition("此审批已处理。")
        if decision == Decision.approve:
            draft_policy(row["tool_name"])
        step = await append_step_on(connection, row["run_id"], "approval_decision", {
            "approval_id": str(approval_id), "tool_name": row["tool_name"], "decision": decision,
        }, expected_status="waiting_approval", new_status="refused" if decision == Decision.reject else None)
        await connection.execute(text("""
            UPDATE approvals SET decision = :decision, decision_seq = :seq, decided_by = :user_id, decided_at = now()
            WHERE id = :id
        """), {"decision": decision, "seq": step.seq, "user_id": user.id, "id": approval_id})
        return approval_view({**row, "decision": decision, "decision_seq": step.seq})


async def resume_draft(engine: AsyncEngine, user: Principal, run_id: int, checkpoint_seq: int) -> Approval:
    async with engine.begin() as connection:
        row = await locked_approval(connection, user, run_id)
        if row["decision"] != Decision.approve or row["decision_seq"] != checkpoint_seq:
            raise InvalidTransition("请先确认草稿，并使用当前审批检查点续跑。")
        if row["run_status"] == "succeeded" and row["draft_id"] is not None:
            return approval_view(row)
        if row["run_status"] != "waiting_approval" or row["step_count"] != checkpoint_seq:
            raise InvalidTransition("当前运行无法使用此检查点。")
        tool = draft_policy(row["tool_name"])
        args = tool.input_schema.model_validate_json(row["requested_args"]).model_dump()
        with fail_after(tool.timeout_seconds):
            draft_id = await create_ticket_draft(connection, run_id, args["summary"])
            await append_step_on(connection, run_id, "tool_call", {
                "tool_name": tool.name, "risk_level": tool.risk_level, "schema_valid": True,
                "approval_id": str(row["id"]), "draft_id": draft_id,
            }, expected_status="waiting_approval", new_status="succeeded")
        return approval_view({**row, "draft_id": draft_id})
