import asyncio

import pytest

from app.auth.session import Principal
from app.harness.loop import ExecutionLoop, LoopStopped
from app.harness.multihop import Outcome, Plan, execute_plan, lookup_action, route_question
from app.llm.gateway import EvidenceSelection
from app.retrieval.service import RERANK_DEPTH, EmbeddingUnavailable, Retrieved


def test_multihop_router_bounds_branches_and_preserves_plain_questions():
    assert route_question("E17 联网故障怎么处理？") is None
    assert route_question("F42 由谁负责？该团队的返修流程有哪些步骤？").asset == "F42"
    assert route_question("E17 是什么？；E17 是什么？").route == "budget_exceeded"
    assert route_question("E17 是什么？；F42 是什么？；KFD-742 是什么？").route == "budget_exceeded"
    assert route_question("E17 是什么？；该设备能自动恢复吗？").route == "unresolved_dependency"


def test_loop_counts_completed_work_and_reserves_batches_atomically():
    first = lookup_action("E17 是什么？")
    second = lookup_action("F42 是什么？")
    third = lookup_action("KFD-742 是什么？")
    loop = ExecutionLoop(2, (first,))
    with pytest.raises(LoopStopped, match="repeated_action"):
        loop.reserve(lookup_action("Ｅ１７ 是什么?"))
    with pytest.raises(LoopStopped, match="step_limit"):
        loop.reserve(second, third)
    loop.reserve(second)
    assert loop.history == (first, second)


@pytest.mark.asyncio
@pytest.mark.parametrize(("plan", "reason"), [
    (route_question("E17 是什么？；Ｅ１７  是什么?"), "hop_repeated_lookup"),
    (Plan("independent", ("E17 是什么？", "F42 是什么？", "KFD-742 是什么？")), "hop_budget_exceeded"),
])
async def test_execution_refuses_invalid_action_batch_before_retrieval(plan, reason, monkeypatch):
    user = Principal(id=1, tenant_id=1, tenant_code="demo", username="support", role="staff", dept_code="support")

    async def retrieve(*args, **kwargs):
        pytest.fail("An invalid action batch reached retrieval")

    monkeypatch.setattr("app.harness.multihop.retrieve_hits", retrieve)
    steps = [item async for item in execute_plan(None, user, plan, 5)]
    assert steps[-1] == Outcome(refusal=reason)
    assert len(steps) == 2


@pytest.mark.asyncio
async def test_independent_branches_overlap_retrieval_and_retry_transient_failure(monkeypatch):
    monkeypatch.setenv("KNOWFORGE_MULTIHOP_RERANK", "on")
    user = Principal(id=1, tenant_id=1, tenant_code="demo", username="support", role="staff", dept_code="support")
    first = "E17 是什么？"
    second = "KFD-742 是什么？"
    reached_second = asyncio.Event()
    attempts = {first: 0, second: 0}

    async def retrieve(engine, question, tenant, mode, limit, **kwargs):
        assert kwargs["rerank"] is False
        assert limit == RERANK_DEPTH
        attempts[question] += 1
        if question == first:
            await asyncio.wait_for(reached_second.wait(), 0.5)
            if attempts[question] == 1:
                raise EmbeddingUnavailable
        else:
            reached_second.set()
        chunk_id = 1 if question == first else 2
        return Retrieved([{"chunk_id": chunk_id, "document_id": chunk_id, "ordinal": 0, "heading_path": [], "content": question}], 1)

    ranked_queries = []

    async def rerank(engine, question, tenant, user_id, result, limit, *, wait):
        assert attempts[first] == 2 and attempts[second] >= 1
        assert wait and limit == 5
        assert result.hits[0]["content"] == question
        ranked_queries.append(question)
        return Retrieved(result.hits, result.candidates, rerank="applied")

    async def relevant(question, citations, *, scope=None):
        return citations

    async def checkpoint_citations(engine, user, citations):
        return {item.chunk_id: "public" for item in citations}

    async def select(question, sentences, *, tier, timeout):
        assert tier == "performance" and timeout == 8
        assert ranked_queries[-1] == question
        return EvidenceSelection(ids=[sentences[0]["id"]]), {}

    for name, stub in [
        ("retrieve_hits", retrieve), ("rerank_retrieved", rerank), ("relevant_citations", relevant), ("checkpoint_citations", checkpoint_citations),
        ("authorized_citations", checkpoint_citations), ("select_evidence", select),
    ]:
        monkeypatch.setattr(f"app.harness.multihop.{name}", stub)
    steps = [item async for item in execute_plan(None, user, route_question(f"{first}；{second}"), 5)]
    assert [item.details["hop"] for item in steps[1:-1]] == ["branch_1", "branch_2"]
    for step, question, chunk_id in zip(steps[1:-1], (first, second), (1, 2), strict=True):
        span = [{"chunk_id": chunk_id, "start": 0, "length": len(question)}]
        assert step.details["retrieved_chunk_ids"] == [chunk_id]
        assert step.details["rerank"] == "applied"
        assert step.details["candidate_spans"] == step.details["supported_spans"] == step.details["model_input_spans"] == span
    assert isinstance(steps[-1], Outcome)
    assert [citation.chunk_id for citation in steps[-1].citations] == [1, 2]
    assert attempts == {first: 2, second: 1}

    monkeypatch.delenv("KNOWFORGE_MULTIHOP_RERANK")
    resumed = [item async for item in execute_plan(
        None, user, route_question(f"{first}；{second}"), 5, progress=steps[1].progress,
    )]
    assert [item.details["hop"] for item in resumed[:-1]] == ["branch_2"]
    assert [citation.chunk_id for citation in resumed[-1].citations] == [1, 2]
    assert attempts == {first: 2, second: 2}
    assert ranked_queries == [first, second, second]
