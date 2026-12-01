from uuid import uuid4

import pytest

from app.auth.session import Principal
from app.harness.checkpoints import Checkpoint
from app.harness.multihop import Outcome, Plan
from app.harness.singlehop import SingleProgress
from app.harness.workflow import EvidenceContext, stream_evidence


@pytest.mark.parametrize("multi", [False, True])
async def test_langgraph_routes_and_closes_the_selected_pipeline(monkeypatch, multi):
    closed = []

    async def single(checkpoint, context):
        try:
            assert not multi
            yield SingleProgress(next_step="finalize", decision="no_candidates")
        finally:
            closed.append("single")

    async def multiple(*args, **kwargs):
        try:
            assert multi
            yield Outcome(refusal="branch_evidence_missing")
        finally:
            closed.append("multi")

    monkeypatch.setattr("app.harness.workflow.stream_single", single)
    monkeypatch.setattr("app.harness.workflow.execute_plan", multiple)
    checkpoint = Checkpoint(question="测试问句", search_query="测试问句", session_id=uuid4(), top_k=5,
                            action=None, plan=Plan("independent", ("第一问？", "第二问？")) if multi else None)
    user = Principal(id=1, tenant_id=1, tenant_code="fixture", username="fixture", role="staff", dept_code="support")
    result = [item async for item in stream_evidence(checkpoint, EvidenceContext(None, user, 1))]
    assert len(result) == 1
    assert isinstance(result[0], Outcome if multi else SingleProgress)
    assert closed == ["multi" if multi else "single"]
