from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, aclosing
from json import dumps
from logging import getLogger
from time import perf_counter
from typing import Annotated, Literal
from uuid import UUID, uuid4

from anyio import move_on_after
from fastapi import APIRouter, Header, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import SQLAlchemyError

from ..auth.session import AuthenticatedUser, KnowledgeUser, Principal
from ..authz.chunks import VersionMetadataMissing, verified_evidence
from ..harness.approvals import request_approval
from ..harness.checkpoints import Checkpoint, PendingRun, checkpoint_target, claim_checkpoint, execution_lock, latest_checkpoint
from ..harness.conflicts import SourceResolution, choose_priority_source
from ..harness.context import TopicContext, load_context, store_context
from ..harness.messages import save_message
from ..harness.multihop import Outcome
from ..harness.query_plan import RoutingDecision, plan_question
from ..harness.state import RunTrace, TraceStep, append_step, append_step_on, get_trace, start_run
from ..harness.tools import TICKET_DRAFT, ToolUnavailable
from ..harness.workflow import EvidenceContext, stream_evidence, stream_single
from ..llm.gateway import ModelUnavailable
from ..retrieval.query_rewrite import resolve_question
from ..retrieval.service import EmbeddingUnavailable
from ..retrieval.version_scope import resolve_version_scope, version_scope

router = APIRouter(prefix="/api/v1", tags=["knowledge chat"])
extensions_router = APIRouter(prefix="/api/v1", tags=["agent extensions"])
logger = getLogger(__name__)
HOP_REFUSALS = {
    "owner_evidence_missing": "当前资料未找到可以确认负责团队的依据。",
    "ambiguous_owner": "查到的负责团队记录存在冲突，无法确定适用的流程。",
    "process_evidence_missing": "已找到负责团队的记录。当前资料缺少该团队适用的流程依据。",
    "ambiguous_process": "已找到负责团队的记录。当前资料中的流程存在冲突。",
    "branch_evidence_missing": "至少一个子问题缺少可靠依据。",
    "hop_unavailable": "多跳检索暂不可用，请稍后重试。",
    "hop_budget_exceeded": "一次可查两个不同的子问题，请拆开后重试。",
    "hop_repeated_lookup": "两个子问题指向同一次查询，请修改其中一个问题后重试。",
    "hop_needs_subjects": "请在每个子问题中写明要查的对象，或询问设备的负责团队及其流程。",
    "hop_repeated_entity": "责任记录指向同一个对象，当前资料无法确认负责团队。",
}
REFUSALS = {
    "source_conflict": ("source_conflict", "当前可见的资料对同一规则给出了不一致的规定。请核对下方原文并确认应采用的资料。"),
    "relevance_unavailable": ("relevance_unavailable", "引用暂时无法核验，请稍后重试。"),
    "version_information_missing": ("version_information_missing", "未找到版本信息明确且可访问的文档，请核对文档系列、版本和生效日期。"),
    **{key: ("multi_hop_incomplete", message) for key, message in HOP_REFUSALS.items()},
}
MISSING_EVIDENCE = ("no_enough_evidence", "当前知识库未找到足够相关的证据。")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    session_id: UUID = Field(default_factory=uuid4)
    top_k: int = Field(default=5, ge=1, le=5)
    action: Literal["create_ticket_draft"] | None = None
    document_series: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9-]{0,49}$")
    document_version: str | None = Field(default=None, min_length=1, max_length=50)

    @field_validator("question", mode="before")
    @classmethod
    def trim_question(cls, value):
        return value.strip() if isinstance(value, str) else value


def event(name: str, body: dict, seq: int | None = None) -> str:
    event_id = "" if seq is None else f"id: {seq}\n"
    return f"event: {name}\ndata: {dumps(body, ensure_ascii=False)}\n{event_id}\n"


@router.post("/chat/completions")
async def chat(body: Question, request: Request, user: KnowledgeUser) -> StreamingResponse:
    engine = request.app.state.engine
    extensions = request.app.state.agent_extensions
    if body.action and not extensions:
        raise HTTPException(422, "当前版本只支持知识库问答。")
    try:
        resolve_version_scope(body.question, body.document_series, body.document_version)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    try:
        run_id = await start_run(engine, user.tenant_id, body.session_id, user.id)
    except (SQLAlchemyError, OSError) as error:
        raise HTTPException(503, "知识库暂不可用，请稍后重试。") from error
    return chat_response(engine, user, run_id, body, lock_engine=getattr(request.app.state, "lock_engine", engine), extensions=extensions)


def chat_response(engine, user: Principal, run_id: int, initial: Question | None = None, *, lock_engine, resume_seq: int | None = None,
                  extensions: bool = True) -> StreamingResponse:
    async def stream() -> AsyncIterator[str]:
        finalized = False
        recoverable = resume_seq is not None
        lease = AsyncExitStack()
        try:
            yield event("run_started", {"run_id": run_id})
            if not await lease.enter_async_context(execution_lock(lock_engine, run_id)):
                recoverable = True
                yield event("run_error", {"message": "该问答正在执行，请稍后查看轨迹。"})
                return
            if resume_seq is not None:
                checkpoint = await claim_checkpoint(engine, user, run_id, resume_seq)
                if checkpoint is None:
                    status = await checkpoint_target(engine, user, run_id, resume_seq)
                    if status and status != "running":
                        yield event("run_state", {"run_id": run_id, "status": status})
                    else:
                        yield event("run_error", {"message": "检查点已变化或续跑次数已用完，请刷新轨迹。"})
                    return
                body = Question(question=checkpoint.question, session_id=checkpoint.session_id, top_k=checkpoint.top_k, action=checkpoint.action,
                                document_series=checkpoint.document_series, document_version=checkpoint.document_version)
            else:
                assert initial is not None
                body = initial
                context = await load_context(engine, user.tenant_id, user.id, body.session_id) if extensions else TopicContext(question=body.question)
                checkpoint = Checkpoint(question=body.question, session_id=body.session_id, top_k=body.top_k, action=body.action,
                                        prior_context=context, document_series=body.document_series, document_version=body.document_version)
                if not extensions:
                    checkpoint = checkpoint.model_copy(update={"search_query": body.question, "context": context, "prior_context": None})
                step = await append_step(engine, run_id, "run_intake", {}, snapshot=checkpoint.model_dump(mode="json"))
                recoverable = True
                yield event("harness_step", step.model_dump(), step.seq)

            if checkpoint.context is None:
                started = perf_counter()
                context = checkpoint.prior_context
                assert context is not None
                resolved = await resolve_question(body.question, context)
                rewrite_ms = round((perf_counter() - started) * 1000)
                started = perf_counter()
                routing = await plan_question(resolved.query) if resolved.query is not None else RoutingDecision()
                plan_ms = round((perf_counter() - started) * 1000)
                checkpoint = checkpoint.model_copy(update={
                    "search_query": resolved.query, "plan": routing.plan,
                    "context": resolved.context, "prior_context": None,
                })
                if resolved.decision in {"correction_reset", "correction_needs_subject", "topic_changed"}:
                    await store_context(engine, user.tenant_id, user.id, body.session_id, run_id, resolved.context)
                if resolved.decision != "standalone":
                    step = await append_step(
                        engine, run_id, "query_rewrite",
                        {"decision": resolved.decision, "previous_turns": context.turn_count, **(resolved.usage or {})},
                        rewrite_ms, snapshot=checkpoint.model_dump(mode="json"),
                    )
                    yield event("harness_step", step.model_dump(), step.seq)
                if routing.details is not None:
                    step = await append_step(
                        engine, run_id, "query_plan", routing.details, plan_ms, snapshot=checkpoint.model_dump(mode="json"),
                    )
                    yield event("harness_step", step.model_dump(), step.seq)
            question = checkpoint.search_query
            lease.enter_context(version_scope(resolve_version_scope(
                checkpoint.question, checkpoint.document_series, checkpoint.document_version,
            )))
            plan = checkpoint.plan
            if question is None:
                payload = {
                    "run_id": run_id, "answer": None, "citations": [], "usage": None,
                    "refusal": {"code": "needs_clarification", "user_message": "请补充这次追问指的是哪个设备、故障码或文档。"},
                }
                async with engine.begin() as connection:
                    step = await append_step_on(connection, run_id, "guardrail", {"decision": "needs_clarification", "citation_count": 0}, new_status="refused")
                    payload["message_id"] = await save_message(connection, run_id, body.question, payload)
                finalized = True
                yield event("harness_step", step.model_dump(), step.seq)
                yield event("answer_done", payload)
                return

            usage = None
            can_compare_priorities = False
            comparison_input = None
            outcome = None
            evidence_flow = stream_evidence if extensions else stream_single
            async with aclosing(evidence_flow(checkpoint, EvidenceContext(engine, user, run_id))) as evidence:
                async for item in evidence:
                    if isinstance(item, TraceStep):
                        yield event("harness_step", item.model_dump(), item.seq)
                    else:
                        outcome = item
            assert outcome is not None
            citations = outcome.citations
            partial_citations = outcome.partial
            if isinstance(outcome, Outcome):
                selection_reason = outcome.refusal or "multi_hop_complete"
            else:
                can_compare_priorities = outcome.conflict_group_complete
                selection_reason = outcome.decision
                usage = outcome.usage
                comparison_input = outcome.comparison_input

            version_notes = []
            source_resolution = None
            cited_ids = {citation.chunk_id for citation in (*citations, *partial_citations)}
            if cited_ids:
                try:
                    verified_ids, notes, priorities = await verified_evidence(
                        engine, user.tenant_id, user.id, list(cited_ids),
                        same_classification=bool((plan and plan.route == "owner_process") or (not plan and citations)),
                        required_quotes=[(citation.chunk_id, citation.snippet) for citation in (*citations, *partial_citations)],
                    )
                except VersionMetadataMissing:
                    verified_ids, notes, priorities = set(), [], {}
                    selection_reason = "version_information_missing"
                if cited_ids == verified_ids:
                    version_notes = notes
                    if can_compare_priorities and (chosen := choose_priority_source(question, partial_citations, priorities)):
                        winner, partial_citations = chosen
                        citations = [winner]
                        source_resolution = SourceResolution(
                            document_id=winner.document_id, source_priority=priorities[winner.document_id],
                        ).model_dump()
                        selection_reason = "source_priority_applied"
                else:
                    citations = []
                    partial_citations = []
                    if selection_reason != "version_information_missing":
                        selection_reason = "authorization_changed"
                    comparison_input = None
            if plan:
                citations = [item.model_copy(update={"cmark": f"c{index}"}) for index, item in enumerate(citations, 1)]
                partial_citations = [item.model_copy(update={"cmark": f"c{index}"}) for index, item in enumerate(partial_citations, 1)]
            assert checkpoint.context is not None
            if extensions:
                await store_context(engine, user.tenant_id, user.id, body.session_id, run_id, checkpoint.context)
            refusal_code, refusal_message = REFUSALS.get(selection_reason, MISSING_EVIDENCE)
            payload = {
                "run_id": run_id,
                "search_query": question,
                "answer": "\n".join(f"{citation.snippet} [{citation.cmark}]" for citation in citations) or None,
                "citations": [citation.model_dump() for citation in citations],
                "partial_citations": [citation.model_dump() for citation in partial_citations],
                "version_notes": version_notes,
                "source_resolution": source_resolution,
                "approval": None,
                "refusal": None if citations else {
                    "code": refusal_code, "user_message": refusal_message,
                },
                "usage": usage,
            }
            approval_step = None
            async with engine.begin() as connection:
                terminal = "succeeded" if citations else "refused"
                step = await append_step_on(
                    connection, run_id, "guardrail", {"citation_count": len(citations), "partial_count": len(partial_citations),
                                                      "version_count": len(version_notes), "decision": selection_reason,
                                                      **({"source_resolution": source_resolution} if source_resolution else {})},
                    new_status=None if body.action else terminal,
                )
                payload["message_id"] = await save_message(connection, run_id, body.question, payload, comparison_input=comparison_input)
                if body.action == TICKET_DRAFT:
                    try:
                        approval, approval_step = await request_approval(connection, run_id, body.action, body.question)
                        payload["approval"] = approval.model_dump(mode="json")
                    except ToolUnavailable:
                        approval_step = await append_step_on(connection, run_id, "tool_unavailable", {"tool_name": body.action}, new_status=terminal)
                        payload["tool_notice"] = "工单草稿暂不可用。"
            finalized = True
            yield event("harness_step", step.model_dump(), step.seq)
            if approval_step:
                yield event("harness_step", approval_step.model_dump(), approval_step.seq)
            yield event("answer_done", payload)
        except (ModelUnavailable, EmbeddingUnavailable) as error:
            code = "model_unavailable" if isinstance(error, ModelUnavailable) else "embedding_unavailable"
            details = {"code": code}
            if isinstance(error, ModelUnavailable):
                details["model_attempts"] = error.attempts
            kind = "llm_call" if isinstance(error, ModelUnavailable) else "error"
            step = await append_step(engine, run_id, kind, details, final_status="failed")
            finalized = True
            yield event("harness_step", step.model_dump(), step.seq)
            yield event("run_error", {"message": "本地模型暂不可用，请稍后重试。"})
        except (SQLAlchemyError, OSError) as error:
            logger.warning("Knowledge chat database error: %s", type(error).__name__)
            yield event("run_error", {"message": "知识库暂不可用，请稍后重试。"})
        finally:
            if not finalized and not recoverable:
                with move_on_after(2, shield=True):
                    try:
                        await append_step(engine, run_id, "error", {"code": "interrupted"}, final_status="failed")
                    except (SQLAlchemyError, OSError):
                        logger.warning("Could not close run %s", run_id)
            with move_on_after(2, shield=True):
                await lease.aclose()

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@extensions_router.get("/conversations/{session_id}/checkpoint")
async def conversation_checkpoint(session_id: UUID, request: Request, response: Response, user: KnowledgeUser) -> PendingRun | None:
    response.headers["Cache-Control"] = "no-store"
    return await latest_checkpoint(request.app.state.engine, user, session_id)


@router.get("/agent-runs/{run_id}/trace")
async def trace(run_id: int, request: Request, response: Response, user: AuthenticatedUser) -> RunTrace:
    if not 1 <= run_id <= 2**63 - 1:
        raise HTTPException(404, "没有找到该执行记录。")
    result = await get_trace(request.app.state.engine, run_id, user.tenant_id, user.id, auditor=user.role == "auditor")
    if result is None:
        raise HTTPException(404, "没有找到该执行记录。")
    response.headers["Cache-Control"] = "no-store"
    return result


@extensions_router.get("/agent-runs/{run_id}/stream")
async def replay_stream(
    run_id: int, request: Request, user: KnowledgeUser,
    after_seq: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0,
    last_event_id: Annotated[int | None, Header(ge=0, le=2**31 - 1)] = None,
) -> StreamingResponse:
    if not 1 <= run_id <= 2**63 - 1:
        raise HTTPException(404, "没有找到该执行记录。")
    result = await get_trace(request.app.state.engine, run_id, user.tenant_id, user.id, auditor=False)
    if result is None:
        raise HTTPException(404, "没有找到该执行记录。")
    cursor = max(after_seq, last_event_id or 0)

    async def stream() -> AsyncIterator[str]:
        for step in result.steps:
            if step.seq > cursor:
                yield event("harness_step", step.model_dump(), step.seq)
        yield event("run_state", {"run_id": run_id, "status": result.status, "seq": result.steps[-1].seq if result.steps else 0})

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
