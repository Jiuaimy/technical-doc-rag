import pytest

from app.harness.query_plan import QuerySplit, plan_question
from app.llm.gateway import ModelUnavailable


FIRST = "Service 默认使用哪个端口"
SECOND = "Pod 默认使用哪种 DNS 策略"


@pytest.mark.parametrize(("proposal", "expected"), [
    ([FIRST, SECOND], "independent"),
    ([FIRST, "Node 默认使用哪种 DNS 策略"], "invalid_split"),
    ([SECOND, FIRST], "invalid_split"),
    ([FIRST], "invalid_split"),
    ([], "single_or_dependent"),
])
async def test_model_split_must_keep_both_original_clauses(monkeypatch, proposal, expected):
    async def model(schema, prompt, payload, version, **kwargs):
        assert payload == {"question": f"{FIRST}？另外{SECOND}？"}
        return schema(questions=proposal), {"model": "fixture"}

    monkeypatch.setattr("app.harness.query_plan.structured_completion", model)
    result = await plan_question(f"{FIRST}？另外{SECOND}？")
    assert result.details == {"decision": expected, "model": "fixture"}
    if expected == "independent":
        assert result.plan.questions == (f"{FIRST}？", f"{SECOND}？")
    else:
        assert result.plan is None


async def test_planning_fast_path_budget_and_model_unavailability(monkeypatch):
    calls = []

    async def model(*args, **kwargs):
        calls.append(args[0])
        raise ModelUnavailable()

    monkeypatch.setattr("app.harness.query_plan.structured_completion", model)
    assert (await plan_question(f"{FIRST}？")).plan is None
    assert (await plan_question(f"{FIRST}？；{SECOND}？")).plan.route == "independent"
    assert (await plan_question(f"{FIRST}？ {SECOND}？ Node 能否移除？")).plan.route == "budget_exceeded"
    assert not calls
    result = await plan_question(f"{FIRST}？另外{SECOND}？")
    assert result.plan is None and result.details["decision"] == "planner_unavailable"
    assert calls == [QuerySplit]
