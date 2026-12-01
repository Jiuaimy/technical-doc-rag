from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context
from sqlalchemy.ext.asyncio import AsyncEngine

from ..auth.session import Principal
from .checkpoints import Checkpoint
from .multihop import HopStep, Outcome, execute_plan
from .singlehop import SingleProgress, SingleStep, execute_single
from .state import TraceStep, append_step
from .tools import TICKET_DRAFT


class EvidenceState(TypedDict):
    checkpoint: Checkpoint
    result: NotRequired[Outcome | SingleProgress]


@dataclass(frozen=True)
class EvidenceContext:
    engine: AsyncEngine
    user: Principal
    run_id: int


def evidence_route(state: EvidenceState) -> Literal["single_hop", "multi_hop"]:
    return "multi_hop" if state["checkpoint"].plan is not None else "single_hop"


async def single_hop(state: EvidenceState, runtime: Runtime[EvidenceContext]) -> dict:
    writer = get_stream_writer()
    async with aclosing(stream_single(state["checkpoint"], runtime.context)) as events:
        async for event in events:
            if isinstance(event, TraceStep):
                writer(event)
            else:
                return {"result": event}
    raise RuntimeError("Single-hop evidence ended without a result")


async def stream_single(checkpoint: Checkpoint, context: EvidenceContext) -> AsyncIterator[TraceStep | SingleProgress]:
    assert checkpoint.search_query is not None
    engine, user, run_id = context.engine, context.user, context.run_id
    async with aclosing(execute_single(
        engine, user, checkpoint.search_query, checkpoint.top_k,
        draft=checkpoint.action == TICKET_DRAFT, progress=checkpoint.single,
    )) as pipeline:
        async for item in pipeline:
            if isinstance(item, SingleStep):
                snapshot = checkpoint.model_copy(update={"single": item.progress}).model_dump(mode="json")
                yield await append_step(engine, run_id, item.kind, item.details, item.latency_ms, snapshot=snapshot)
            else:
                yield item


async def multi_hop(state: EvidenceState, runtime: Runtime[EvidenceContext]) -> dict:
    checkpoint = state["checkpoint"]
    assert checkpoint.plan is not None
    engine, user, run_id = runtime.context.engine, runtime.context.user, runtime.context.run_id
    writer = get_stream_writer()
    async with aclosing(execute_plan(engine, user, checkpoint.plan, checkpoint.top_k, progress=checkpoint.progress)) as pipeline:
        async for item in pipeline:
            if isinstance(item, HopStep):
                snapshot = checkpoint.model_copy(update={"progress": item.progress}).model_dump(mode="json")
                writer(await append_step(engine, run_id, item.kind, item.details, snapshot=snapshot))
            else:
                return {"result": item}
    raise RuntimeError("Multi-hop evidence ended without a result")


evidence_graph = (
    StateGraph(EvidenceState, context_schema=EvidenceContext)
    .add_node("single_hop", single_hop)
    .add_node("multi_hop", multi_hop)
    .add_conditional_edges(START, evidence_route)
    .add_edge("single_hop", END)
    .add_edge("multi_hop", END)
    .compile()
)


async def stream_evidence(checkpoint: Checkpoint, context: EvidenceContext) -> AsyncIterator[TraceStep | Outcome | SingleProgress]:
    # Authorized evidence and checkpoint state stay within this application.
    with tracing_context(enabled=False):
        async with aclosing(evidence_graph.astream(
            {"checkpoint": checkpoint}, context=context, stream_mode=["custom", "updates"], version="v2",
        )) as events:
            async for part in events:
                if part["type"] == "custom":
                    yield part["data"]
                elif part["type"] == "updates":
                    for update in part["data"].values():
                        yield update["result"]
