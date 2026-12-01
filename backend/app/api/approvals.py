from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from ..auth.session import KnowledgeUser
from ..harness.approvals import Approval, Decision, InvalidTransition, MissingApproval, decide_approval, list_approvals, resume_draft
from ..harness.checkpoints import checkpoint_target
from ..harness.tools import ToolUnavailable
from .chat import chat_response

router = APIRouter(prefix="/api/v1", tags=["draft approvals"])
RunId = Annotated[int, Path(ge=1, le=2**63 - 1)]


class ApprovalDecision(BaseModel):
    decision: Decision


class ResumeRequest(BaseModel):
    seq: int = Field(ge=1, le=2**31 - 1)


@router.get("/approvals")
async def approvals(
    request: Request, response: Response, user: KnowledgeUser,
    before: Annotated[int | None, Query(ge=1, le=2**63 - 1)] = None,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[Approval]:
    response.headers["Cache-Control"] = "no-store"
    return await list_approvals(request.app.state.engine, user, before, page_size)


@router.post("/approvals/{approval_id}:decide")
async def decide(approval_id: UUID, body: ApprovalDecision, request: Request, response: Response, user: KnowledgeUser) -> Approval:
    response.headers["Cache-Control"] = "no-store"
    try:
        return await decide_approval(request.app.state.engine, user, approval_id, body.decision)
    except MissingApproval as error:
        raise HTTPException(404, "没有找到该审批。") from error
    except InvalidTransition as error:
        raise HTTPException(409, str(error)) from error
    except ToolUnavailable as error:
        raise HTTPException(409, "该工具当前无法审批。") from error


@router.post("/agent-runs/{run_id}:resume", response_model=None)
async def resume(run_id: RunId, body: ResumeRequest, request: Request, response: Response, user: KnowledgeUser) -> Approval | StreamingResponse:
    response.headers["Cache-Control"] = "no-store"
    engine = request.app.state.engine
    if await checkpoint_target(engine, user, run_id, body.seq):
        return chat_response(engine, user, run_id, lock_engine=getattr(request.app.state, "lock_engine", engine), resume_seq=body.seq)
    try:
        return await resume_draft(engine, user, run_id, body.seq)
    except MissingApproval as error:
        raise HTTPException(404, "没有找到该执行检查点。") from error
    except InvalidTransition as error:
        raise HTTPException(409, str(error)) from error
    except (ToolUnavailable, ValidationError) as error:
        raise HTTPException(409, "该工具或草稿参数无法通过校验。") from error
    except TimeoutError as error:
        raise HTTPException(503, "保存草稿超时，可从任务草稿重新续跑。") from error
