from asyncio import sleep

import httpx
import pytest

from app.llm import gateway
from app.harness.scaffold import prompt_definition, prompt_digest


def completion(content='{"ids":["c1"]}'):
    return httpx.Response(200, json={
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 8},
    })


@pytest.fixture
def providers(monkeypatch):
    monkeypatch.setattr(gateway, "circuits", {})
    for tier in gateway.TIERS:
        for suffix in ("BASE_URL", "MODEL", "API_KEY"):
            monkeypatch.delenv(f"KNOWFORGE_LLM_{tier.upper()}_{suffix}", raising=False)
    monkeypatch.setenv("KNOWFORGE_LLM_BASE_URL", "http://primary/v1")
    monkeypatch.setenv("KNOWFORGE_LLM_API_KEY", "primary-only")
    monkeypatch.setenv("KNOWFORGE_LLM_BALANCED_BASE_URL", "http://backup/v1")
    monkeypatch.setenv("KNOWFORGE_LLM_BALANCED_MODEL", "backup-model")
    client = httpx.AsyncClient

    def install(handler):
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **kwargs: client(transport=transport, **kwargs))

    return install


@pytest.mark.asyncio
async def test_open_circuit_uses_backup_then_probes_primary(providers, monkeypatch):
    now = 100
    primary_available = False
    primary_calls = 0
    monkeypatch.setattr(gateway, "monotonic", lambda: now)

    def request(req):
        nonlocal primary_calls
        if req.url.host == "primary":
            primary_calls += 1
            assert req.headers["authorization"] == "Bearer primary-only"
            return completion() if primary_available else httpx.Response(503)
        assert "authorization" not in req.headers
        return completion()

    providers(request)
    for _ in range(gateway.FAILURE_LIMIT):
        selection, usage = await gateway.select_evidence("问题", [], tier="economy")
        assert selection.ids == ["c1"]
        assert usage["model_tier"] == "balanced"
        assert usage["model_fallback"] is True
        assert [item["status"] for item in usage["model_attempts"]] == ["unavailable", "succeeded"]
        assert usage["model_attempts"][1]["prompt_tokens"] == 20

    _, usage = await gateway.select_evidence("问题", [])
    assert usage["model_attempts"][0]["status"] == "circuit_open"
    assert primary_calls == gateway.FAILURE_LIMIT
    now += gateway.RECOVERY_SECONDS
    primary_available = True
    _, usage = await gateway.select_evidence("问题", [])
    assert usage["model_tier"] == "economy"
    assert usage["model_fallback"] is False
    assert primary_calls == gateway.FAILURE_LIMIT + 1


@pytest.mark.asyncio
async def test_invalid_model_output_gets_one_repair_attempt(providers):
    requests = []

    def request(req):
        requests.append(req)
        return completion('{"ids":"invalid"}')

    providers(request)
    with pytest.raises(gateway.InvalidSelection) as error:
        await gateway.select_evidence("问题", [])
    assert [req.url.host for req in requests] == ["primary", "primary"]
    assert [item["status"] for item in error.value.attempts] == ["invalid_output", "invalid_output"]
    digest = prompt_digest(prompt_definition(gateway.SYSTEM_PROMPT, gateway.EvidenceSelection))
    assert all(item["prompt_sha256"] == digest for item in error.value.attempts)
    assert [item.get("format_repair", False) for item in error.value.attempts] == [False, True]


@pytest.mark.asyncio
async def test_total_outage_tries_distinct_targets_once(providers):
    requests = []

    def request(req):
        requests.append(req.url.host)
        raise httpx.ConnectError("offline")

    providers(request)
    with pytest.raises(gateway.ModelUnavailable) as error:
        await gateway.select_evidence("问题", [], tier="performance")
    assert requests == ["primary", "backup"]
    assert [item["tier"] for item in error.value.attempts] == ["performance", "balanced"]


@pytest.mark.asyncio
async def test_slow_primary_leaves_time_for_backup(providers):
    async def request(req):
        if req.url.host == "primary":
            await sleep(2)
        return completion()

    providers(request)
    _, usage = await gateway.select_evidence("问题", [], timeout=0.4)
    assert usage["model_tier"] == "balanced"
    assert [item["status"] for item in usage["model_attempts"]] == ["unavailable", "succeeded"]
