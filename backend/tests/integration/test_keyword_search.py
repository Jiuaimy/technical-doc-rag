import os
from contextlib import asynccontextmanager
from decimal import Decimal
from json import loads
from pathlib import Path
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from app.ingestion.markdown import split_markdown
from app.harness.context import TopicContext, load_context, store_context
from app.harness.state import append_step, get_trace, start_run
from app.harness.answer import Citation
from app.harness.checkpoints import Checkpoint
from app.harness.multihop import HopProgress, route_question
from app.harness.singlehop import SingleProgress
from app.auth.session import ACCESS_COOKIE, PASSWORD_HASH, REFRESH_COOKIE
from app.evals.runs import claim_eval, finish_eval
from app.llm.gateway import EvidenceSelection, InvalidSelection
from app.main import app
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.hybrid import search_channels
from app.retrieval.keyword import search_chunks
from app.retrieval.recall_cache import recall_stamp
from app.retrieval.reranker import RerankerUnavailable
from app.retrieval.service import Retrieved, retrieve_hits
from app.retrieval.vector import search_vectors

pytestmark = pytest.mark.integration


@pytest.fixture
async def web_db(search_db: AsyncConnection, monkeypatch: pytest.MonkeyPatch) -> AsyncConnection:
    class TransactionalDatabase:
        @asynccontextmanager
        async def connect(self):
            yield search_db

        begin = connect

    monkeypatch.setattr(app.state, "engine", TransactionalDatabase(), raising=False)
    await search_db.execute(text("""
        INSERT INTO users (id, tenant_id, username, password_hash, role, dept_code)
        VALUES (11, 1, 'auth-test', :password_hash, 'staff', 'support')
    """), {"password_hash": PASSWORD_HASH.hash("fixture-only-password")})
    return search_db


@pytest.fixture
async def search_db(migrated_db: AsyncConnection) -> AsyncConnection:
    db_connection = migrated_db
    await db_connection.execute(text("INSERT INTO tenants (id, name, code) VALUES (2, 'Tenant 2', 'test2'), (3, 'Tenant 3', 'test3')"))
    await db_connection.execute(text("""
        INSERT INTO documents (id, tenant_id, title, content_hash)
        VALUES (1, 1, '手册', 'a'), (2, 2, '其他租户手册', 'b')
    """))
    await db_connection.execute(text("""
        INSERT INTO chunks (document_id, ordinal, heading_path, content, classification)
        VALUES (1, 0, ARRAY['E17 联网故障'], 'E17 表示设备未获取 IP 地址。', 'public'),
               (1, 1, ARRAY['E17 联网故障', '链路正常时'], '检查 DHCP 地址池。', 'public'),
               (1, 2, ARRAY['驱动更新'], '重启设备。', 'public'),
               (2, 0, ARRAY['E17 联网故障怎么处理'], '其他租户的正文。', 'public')
    """))
    return db_connection


async def test_ranked_keyword_search_is_scoped_to_tenant(search_db: AsyncConnection) -> None:
    hits = await search_chunks(search_db, "E17 联网故障怎么处理？", tenant_id=1)
    assert [(row["document_id"], row["ordinal"]) for row in hits] == [(1, 0), (1, 1)]
    assert not await search_chunks(search_db, "xyzzzz", tenant_id=1)


async def test_bm25_api_uses_only_visible_rows_and_live_index_updates(web_db: AsyncConnection) -> None:
    await web_db.execute(text("""
        UPDATE chunks SET classification = 'confidential'
        WHERE document_id = 1 AND ordinal = 2
    """))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})).status_code == 200

        async def search(query):
            response = await client.get("/api/v1/search/retrieve", params={"q": query, "mode": "bm25"})
            assert response.status_code == 200
            return response.json()

        visible = await search("Ｅ１７")
        assert {(row["document_id"], row["ordinal"]) for row in visible} == {(1, 0), (1, 1)}
        await web_db.execute(text("""
            UPDATE chunks SET content = repeat('E17 联网故障 ', 10)
            WHERE document_id = 2 OR (document_id = 1 AND ordinal = 2)
        """))
        assert await search("E17") == visible
        await web_db.execute(text("""
            INSERT INTO chunk_acl (chunk_id, subject_type, subject_id, effect)
            SELECT id, 'user', '11', 'deny' FROM chunks WHERE document_id = 1 AND ordinal = 1
        """))
        denied = await search("E17")
        assert [row["ordinal"] for row in denied] == [0]
        assert denied[0]["score"] != next(row["score"] for row in visible if row["ordinal"] == 0)
        await web_db.execute(text("""
            UPDATE chunks SET content = 'AX-100 温度过高。' WHERE document_id = 1 AND ordinal = 0
        """))
        updated = await search("ＡＸ-１００")
        assert [row["ordinal"] for row in updated] == [0]
        assert await search("没有匹配的词") == []


async def test_bm25_hybrid_cache_is_distinct_from_trigram(web_db, monkeypatch):
    query_vector = str([1.0] + [0.0] * 511)
    monkeypatch.setattr("app.ingestion.embedder.embed_query", lambda query: query_vector)
    monkeypatch.setenv("KNOWFORGE_RECALL_CACHE", "on")

    async def recall():
        return await retrieve_hits(app.state.engine, "E17 联网故障", 1, "hybrid", 5, user_id=11, rerank=False)

    monkeypatch.setenv("KNOWFORGE_HYBRID_LEXICAL", "trigram")
    assert (await recall()).recall_cache == "miss"
    assert (await recall()).recall_cache == "hit"
    monkeypatch.setenv("KNOWFORGE_HYBRID_LEXICAL", "bm25")
    result = await recall()
    assert result.recall_cache == "miss"
    assert result.lexical == "bm25"
    assert {(row["document_id"], row["ordinal"]) for row in result.hits} == {(1, 0), (1, 1)}
    assert (await recall()).recall_cache == "hit"


async def test_vector_search_filters_weak_chunks_and_other_tenants(search_db: AsyncConnection) -> None:
    query = str([1.0, 0.0] + [0.0] * 510)
    await search_db.execute(
        text("""
            UPDATE chunks SET embedding = CAST(:embedding AS vector)
            WHERE (document_id, ordinal) IN ((1, 1), (2, 0))
        """),
        {"embedding": query},
    )
    await search_db.execute(
        text("UPDATE chunks SET embedding = CAST(:embedding AS vector) WHERE document_id = 1 AND ordinal = 0"),
        {"embedding": str([0.0, 1.0] + [0.0] * 510)},
    )

    hits = await search_vectors(search_db, query, tenant_id=1)
    assert [(row["document_id"], row["ordinal"], row["score"]) for row in hits] == [(1, 1, 1.0)]


async def test_permissions_are_per_chunk_and_current_on_both_retrievers(search_db: AsyncConnection) -> None:
    await search_db.execute(text("UPDATE documents SET owner_dept = 'support' WHERE id = 1"))
    await search_db.execute(text("""
        INSERT INTO users (id, tenant_id, username, password_hash, role, dept_code)
        VALUES (11, 1, 'support', 'unused', 'staff', 'support'),
               (12, 1, 'hr', 'unused', 'hr', 'hr'),
               (13, 1, 'platform', 'unused', 'platform_admin', NULL),
               (14, 2, 'external', 'unused', 'staff', 'support'),
               (15, 1, 'audit', 'unused', 'auditor', NULL)
    """))
    await search_db.execute(text("""
        UPDATE chunks
        SET classification = CASE ordinal WHEN 1 THEN 'internal' WHEN 2 THEN 'confidential' ELSE 'public' END,
            heading_path = ARRAY['权限演示'], content = '权限演示'
        WHERE document_id = 1
    """))
    query_vector = str([1.0] + [0.0] * 511)
    await search_db.execute(text("UPDATE chunks SET embedding = CAST(:embedding AS vector)"), {"embedding": query_vector})
    await search_db.execute(text("""
        INSERT INTO chunk_acl (chunk_id, subject_type, subject_id, effect, expires_at)
        SELECT id, 'user', '13', 'allow', NULL FROM chunks WHERE document_id = 1 AND ordinal = 2
        UNION ALL
        SELECT id, 'user', '12', 'allow', now() - interval '1 second' FROM chunks WHERE document_id = 1 AND ordinal = 1
    """))

    async def assert_visible(user: int, ordinals: list[int]) -> None:
        kw = await search_chunks(search_db, "权限演示", 1, user_id=user)
        vec = await search_vectors(search_db, query_vector, 1, user_id=user)
        shared_kw, shared_vec = await search_channels(search_db, "权限演示", query_vector, 1, 3, user_id=user)
        assert [row["ordinal"] for row in kw] == ordinals
        assert [row["ordinal"] for row in vec] == ordinals
        assert [(row["chunk_id"], row["score"]) for row in shared_kw] == [(row["chunk_id"], row["score"]) for row in kw]
        assert [(row["chunk_id"], row["score"]) for row in shared_vec] == [(row["chunk_id"], row["score"]) for row in vec]

    await assert_visible(11, [0, 1])
    await assert_visible(12, [0])
    await assert_visible(13, [0])
    await assert_visible(14, [])
    await assert_visible(15, [])
    private_kw, private_vec = await search_channels(search_db, "权限演示", query_vector, 1, 3, user_id=11, classification="internal")
    assert [row["ordinal"] for row in private_kw] == [1]
    assert [row["ordinal"] for row in private_vec] == [1]

    await search_db.execute(text("INSERT INTO group_memberships VALUES (12, 'support-project')"))
    await search_db.execute(text("""
        INSERT INTO chunk_acl (chunk_id, subject_type, subject_id, effect)
        SELECT id, 'group', 'support-project', 'allow' FROM chunks WHERE document_id = 1 AND ordinal = 1
    """))
    await assert_visible(12, [0, 1])
    await search_db.execute(text("""
        UPDATE chunk_acl SET effect = 'deny', expires_at = NULL
        WHERE subject_type = 'user' AND subject_id = '12'
    """))
    await assert_visible(12, [0])
    await search_db.execute(text("UPDATE users SET dept_code = 'hr' WHERE id = 11"))
    await assert_visible(11, [0])
    await search_db.execute(text("UPDATE users SET status = 'disabled' WHERE id = 11"))
    await assert_visible(11, [])


async def test_refresh_rotates_and_logout_revokes_session(web_db: AsyncConnection) -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/api/v1/search/retrieve", params={"q": "E17"})).status_code == 401
        assert (await client.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})).status_code == 200
        old_refresh = client.cookies.get(REFRESH_COOKIE)
        client.cookies.delete(ACCESS_COOKIE)
        assert (await client.post("/api/v1/auth/refresh")).status_code == 204
        assert client.cookies.get(REFRESH_COOKIE) != old_refresh

        async with AsyncClient(transport=transport, base_url="http://test", cookies={REFRESH_COOKIE: old_refresh}) as stale:
            assert (await stale.post("/api/v1/auth/refresh")).status_code == 401

        access = client.cookies.get(ACCESS_COOKIE)
        assert (await client.post("/api/v1/auth/logout")).status_code == 204
        client.cookies.set(ACCESS_COOKIE, access)
        assert (await client.get("/api/v1/auth/me")).status_code == 401


@pytest.mark.parametrize("edit_content", [False, True])
async def test_chat_hides_citations_revoked_or_edited_during_generation(
    web_db: AsyncConnection, monkeypatch: pytest.MonkeyPatch, edit_content: bool,
) -> None:
    async def model_selects_then_source_changes(question, sentences, *, tier):
        if edit_content:
            await web_db.execute(text("UPDATE chunks SET content = '此处信息待核对。' WHERE document_id = 1"))
        else:
            await web_db.execute(text("UPDATE chunks SET classification = 'confidential' WHERE document_id = 1"))
        return EvidenceSelection(ids=[sentences[0]["id"]]), {}

    async def supported(question, passages, *, timeout, wait=False, scope=None):
        return [3.0 for _ in passages]

    monkeypatch.setattr("app.ingestion.embedder.embed_query", lambda query: str([1.0] + [0.0] * 511))
    monkeypatch.setattr("app.harness.singlehop.select_evidence", model_selects_then_source_changes)
    monkeypatch.setattr("app.harness.answer.score_passages", supported)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})
        response = await client.post("/api/v1/chat/completions", json={"question": "E17 联网故障怎么处理？"})

    assert response.status_code == 200
    assert '"decision": "authorization_changed"' in response.text
    assert '"citations": []' in response.text
    assert "未获取 IP 地址" not in response.text


async def test_chat_filters_candidates_below_evidence_threshold_before_model(
    web_db: AsyncConnection, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def select(question, sentences, *, tier):
        pytest.fail("The model must not receive candidates below the evidence threshold.")

    async def unsupported(question, passages, *, timeout, wait=False, scope=None):
        return [-3.0 for _ in passages]

    monkeypatch.setattr("app.ingestion.embedder.embed_query", lambda query: str([1.0] + [0.0] * 511))
    monkeypatch.setattr("app.harness.singlehop.select_evidence", select)
    monkeypatch.setattr("app.harness.answer.score_passages", unsupported)
    monkeypatch.setattr("app.retrieval.service.score_passages", unsupported)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})
        response = await client.post("/api/v1/chat/completions", json={"question": "E17 联网故障怎么处理？"})

    assert response.status_code == 200
    assert '"step_type": "evidence_relevance"' in response.text
    assert '"decision": "evidence_not_relevant"' in response.text
    assert '"citations": []' in response.text


async def test_task_checkpoint_requires_owner_approval_and_resumes_once(web_db: AsyncConnection, monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_document_results(*args, **kwargs):
        return Retrieved([], 0)

    monkeypatch.setattr("app.harness.singlehop.retrieve_hits", no_document_results)
    await web_db.execute(text("""
        INSERT INTO users (tenant_id, username, password_hash, role, dept_code)
        SELECT 2, 'foreign', password_hash, 'staff', 'support' FROM users WHERE id = 11
    """))
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as owner, AsyncClient(transport=transport, base_url="http://test") as foreign:
        credentials = {"username": "auth-test", "password": "fixture-only-password"}
        assert (await owner.post("/api/v1/auth/login", json=credentials)).status_code == 200
        assert (await foreign.post("/api/v1/auth/login", json={**credentials, "tenant": "test2", "username": "foreign"})).status_code == 200
        chat_path = "/api/v1/chat/completions"
        command = {"question": "现场 E17 断网，交换机端口 7 指示灯常亮。", "action": "create_ticket_draft"}
        assert (await owner.post(chat_path, json={**command, "action": "dispatch_ticket"})).status_code == 422

        async def request_draft():
            response = await owner.post(chat_path, json=command)
            assert response.status_code == 200
            answer = next(frame for frame in response.text.split("\n\n") if frame.startswith("event: answer_done\n"))
            return loads(answer.splitlines()[1].removeprefix("data: "))["approval"]

        pending = await request_draft()
        assert pending["status"] == "pending" and pending["summary"] == command["question"]
        base = f"/api/v1/agent-runs/{pending['run_id']}"
        decision_path = f"/api/v1/approvals/{pending['id']}:decide"
        approve = {"decision": "approve"}
        assert (await foreign.post(decision_path, json=approve)).status_code == 404
        assert (await foreign.get("/api/v1/approvals")).json() == []
        assert (await foreign.get(f"{base}/stream")).status_code == 404
        assert (await owner.post(f"{base}:resume", json={"seq": pending["checkpoint_seq"]})).status_code == 409
        assert await web_db.scalar(text("SELECT count(*) FROM ticket_drafts")) == 0
        approved = (await owner.post(decision_path, json=approve)).json()
        assert approved["status"] == "approved"
        assert (await owner.post(decision_path, json=approve)).json() == approved
        assert (await owner.post(decision_path, json={"decision": "reject"})).status_code == 409
        assert (await owner.post(f"{base}:resume", json={"seq": pending["checkpoint_seq"]})).status_code == 409
        assert (await foreign.post(f"{base}:resume", json={"seq": approved["checkpoint_seq"]})).status_code == 404
        assert await web_db.scalar(text("SELECT count(*) FROM ticket_drafts")) == 0

        saved = (await owner.post(f"{base}:resume", json={"seq": approved["checkpoint_seq"]})).json()
        assert saved["status"] == "saved" and saved["draft_id"]
        assert (await owner.post(f"{base}:resume", json={"seq": approved["checkpoint_seq"]})).json() == saved
        assert await web_db.scalar(text("SELECT count(*) FROM ticket_drafts")) == 1
        trace = (await owner.get(f"{base}/trace")).json()
        assert trace["status"] == "succeeded"
        assert [step["seq"] for step in trace["steps"]] == list(range(1, len(trace["steps"]) + 1))
        assert [step["step_type"] for step in trace["steps"]][-3:] == ["approval", "approval_decision", "tool_call"]
        assert command["question"] not in str(trace)
        replay = await owner.get(f"{base}/stream", headers={"Last-Event-ID": str(approved["checkpoint_seq"])})
        assert replay.text.count("event: harness_step") == 1 and '"step_type": "tool_call"' in replay.text

        cancelled = await request_draft()
        rejected = (await owner.post(f"/api/v1/approvals/{cancelled['id']}:decide", json={"decision": "reject"})).json()
        assert rejected["status"] == "rejected"
        assert (await owner.post(f"/api/v1/agent-runs/{rejected['run_id']}:resume", json={"seq": rejected["checkpoint_seq"]})).status_code == 409
        assert await web_db.scalar(text("SELECT count(*) FROM ticket_drafts")) == 1



async def test_two_hop_query_requires_verified_owner_and_same_classification_process(web_db: AsyncConnection, monkeypatch: pytest.MonkeyPatch) -> None:
    await web_db.execute(text("""
        INSERT INTO documents (id, tenant_id, title, content_hash, owner_dept)
        VALUES (3, 1, '设备责任表', 'fixture-owners', 'support'), (4, 1, '团队流程', 'fixture-processes', 'support')
    """))
    await web_db.execute(text("""
        INSERT INTO chunks (document_id, ordinal, heading_path, content, classification)
        VALUES (3, 0, ARRAY['F42 负责团队'], 'F42 由硬件返修组负责。', 'public'),
               (3, 1, ARRAY['F43 负责团队'], 'F43 由接口运维组负责。', 'public'),
               (4, 0, ARRAY['硬件返修组返修流程'], '硬件返修组返修流程：先登记设备序列号。', 'public'),
               (4, 1, ARRAY['接口运维组返修流程'], '接口运维组返修流程：先备份设备配置。', 'internal')
    """))
    calls = []

    async def actual_lookup(engine, question, tenant_id, mode, top_k, **kwargs):
        calls.append((question, kwargs["classification"]))
        return await retrieve_hits(engine, question, tenant_id, "keyword", top_k, user_id=kwargs["user_id"],
                                   classification=kwargs["classification"])

    monkeypatch.setattr("app.harness.multihop.retrieve_hits", actual_lookup)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})).status_code == 200

        async def answer(asset):
            response = await client.post("/api/v1/chat/completions", json={"question": f"{asset} 由哪个团队负责，该团队的返修流程是什么？"})
            frame = next(frame for frame in response.text.split("\n\n") if frame.startswith("event: answer_done\n"))
            return loads(frame.splitlines()[1].removeprefix("data: "))

        result = await answer("F42")
        assert [item["document_id"] for item in result["citations"]] == [3, 4]
        assert [item["cmark"] for item in result["citations"]] == ["c1", "c2"]
        assert result["refusal"] is None
        assert calls == [("F42 由哪个团队负责？", None), ("硬件返修组 返修流程有哪些步骤？", "public")]
        trace = (await client.get(f"/api/v1/agent-runs/{result['run_id']}/trace")).json()
        assert trace["steps"][-2]["details"]["input_chunk_id"] == result["citations"][0]["chunk_id"]

        result = await answer("F43")
        assert result["answer"] is None and result["citations"] == []
        assert [item["document_id"] for item in result["partial_citations"]] == [3]
        assert (await client.get("/api/v1/search/retrieve", params={"q": "接口运维组返修流程", "mode": "keyword"})).json()[0]["document_id"] == 4
        assert "先备份" not in str(result)

        calls.clear()
        result = await answer("F45")
        assert not result["partial_citations"] and not result["citations"]
        assert calls == [("F45 由哪个团队负责？", None)]


async def test_followup_model_receives_only_one_current_classification(web_db, monkeypatch):
    await web_db.execute(text("UPDATE documents SET owner_dept = 'support' WHERE id = 1"))
    await web_db.execute(text("UPDATE chunks SET classification = 'internal' WHERE document_id = 1 AND ordinal = 1"))
    rows = (await web_db.execute(text("""
        SELECT id AS chunk_id, document_id, ordinal, heading_path, content FROM chunks
        WHERE document_id = 1 AND ordinal IN (0, 1) ORDER BY ordinal
    """))).mappings().all()
    public, internal = (dict(row) for row in rows)
    sent = []

    async def retrieve(engine, question, *args, **kwargs):
        assert "E17" in question
        ranked = [internal, public] if "链路正常" in question else [public, internal]
        return Retrieved(ranked, 2)

    async def relevant(question, citations, *, scope):
        return citations

    async def select(question, inputs, *, tier):
        sent.append([item["text"] for item in inputs])
        return EvidenceSelection(ids=[item["id"] for item in inputs]), {}

    monkeypatch.setattr("app.harness.singlehop.retrieve_hits", retrieve)
    monkeypatch.setattr("app.harness.singlehop.relevant_citations", relevant)
    monkeypatch.setattr("app.harness.singlehop.select_evidence", select)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})).status_code == 200
        session = str(uuid4())
        for question, expected in [("E17 是什么？", public), ("那链路正常时呢？", internal)]:
            response = await client.post("/api/v1/chat/completions", json={"session_id": session, "question": question})
            frame = next(frame for frame in response.text.split("\n\n") if frame.startswith("event: answer_done\n"))
            result = loads(frame.splitlines()[1].removeprefix("data: "))
            assert result["refusal"] is None
            assert [item["chunk_id"] for item in result["citations"]] == [expected["chunk_id"]]
            trace = (await client.get(f"/api/v1/agent-runs/{result['run_id']}/trace")).json()
            model_step = next(step for step in trace["steps"] if step["step_type"] == "llm_call")
            assert model_step["details"]["classification_filtered"] == 1
            assert model_step["details"]["model_input_spans"] == [
                {"chunk_id": expected["chunk_id"], "start": 0, "length": len(expected["content"])},
            ]
    assert sent == [[public["content"]], [internal["content"]]]


async def test_unavailable_reranker_keeps_fallback_search_results(
    web_db: AsyncConnection, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unavailable(question, passages, *, timeout, wait=False, scope=None):
        raise RerankerUnavailable

    monkeypatch.setattr("app.ingestion.embedder.embed_query", lambda query: str([1.0] + [0.0] * 511))
    monkeypatch.setattr("app.retrieval.service.score_passages", unavailable)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})
        response = await client.get("/api/v1/search/retrieve", params={"q": "E17 联网故障怎么处理？", "mode": "hybrid"})
    assert response.status_code == 200
    assert [row["ordinal"] for row in response.json()] == [0, 1]
    assert all(row["rerank_score"] is None for row in response.json())


async def test_hybrid_cache_reuses_order_and_invalidates_on_scope_and_document_changes(web_db, monkeypatch):
    monkeypatch.setenv("KNOWFORGE_RECALL_CACHE", "on")
    calculations = []

    def embed(query):
        calculations.append(query)
        return str([1.0] + [0.0] * 511)

    monkeypatch.setattr("app.ingestion.embedder.embed_query", embed)
    await web_db.execute(text("""
        UPDATE chunks SET classification = CASE ordinal WHEN 0 THEN 'public' ELSE 'confidential' END
        WHERE document_id = 1
    """))
    await web_db.execute(text("""
        INSERT INTO users (id, tenant_id, username, password_hash, role, dept_code)
        VALUES (12, 1, 'other-cache-user', 'unused', 'staff', 'support')
    """))
    key = await web_db.scalar(text("SELECT id FROM chunks WHERE document_id = 1 AND ordinal = 1"))

    async def recall(user_id=11, classification=None):
        return await retrieve_hits(app.state.engine, "E17", 1, "hybrid", 5, user_id=user_id, classification=classification, rerank=False)

    seed = await recall()
    same = await recall()
    assert seed.hits and seed.hits == same.hits
    assert (seed.recall_cache, same.recall_cache) == ("miss", "hit")
    assert len(calculations) == 1 and "embedding" not in same.timings_ms
    assert (await recall(12)).recall_cache == "miss"
    assert (await recall(classification="confidential")).hits == []
    await web_db.execute(text("UPDATE documents SET source_uri = 'https://example.net/new' WHERE id = 2"))
    assert (await recall()).recall_cache == "hit"

    await web_db.execute(text("""
        INSERT INTO chunk_acl (chunk_id, subject_type, subject_id, effect) VALUES (:id, 'group', 'field-service', 'allow')
    """), {"id": key})
    await web_db.execute(text("INSERT INTO group_memberships (user_id, group_code) VALUES (11, 'field-service')"))
    await web_db.execute(text("UPDATE chunks SET content = 'E17 检查 DHCP 地址池。' WHERE id = :id"), {"id": key})
    granted = await recall()
    assert granted.recall_cache == "miss" and any(hit["chunk_id"] == key for hit in granted.hits)
    assert all(hit["chunk_id"] != key for hit in (await recall(12)).hits)
    assert (await recall(classification="confidential")).hits[0]["chunk_id"] == key

    await web_db.execute(text("DELETE FROM group_memberships WHERE user_id = 11"))
    revoked = await recall()
    assert revoked.recall_cache == "miss" and revoked.hits == seed.hits
    await web_db.execute(text("UPDATE documents SET status = 'archived' WHERE id = 1"))
    archived = await recall()
    assert archived.recall_cache == "miss" and archived.hits == []
    assert (await recall()).recall_cache == "hit"


async def test_hybrid_cache_expires_with_timed_deny_without_a_database_write(web_db, monkeypatch):
    monkeypatch.setenv("KNOWFORGE_RECALL_CACHE", "on")
    monkeypatch.setattr("app.ingestion.embedder.embed_query", lambda query: str([1.0] + [0.0] * 511))
    await web_db.execute(text("UPDATE chunks SET classification = 'public' WHERE document_id = 1"))
    chunk_id = await web_db.scalar(text("SELECT id FROM chunks WHERE document_id = 1 AND ordinal = 0"))
    await web_db.execute(text("""
        INSERT INTO chunk_acl (chunk_id, subject_type, subject_id, effect, expires_at)
        VALUES (:id, 'user', '11', 'deny', clock_timestamp() + interval '1 second')
    """), {"id": chunk_id})

    async def recall():
        return await retrieve_hits(app.state.engine, "E17", 1, "hybrid", 5, user_id=11, rerank=False)

    prior = await recall_stamp(web_db, 1)
    assert all(hit["chunk_id"] != chunk_id for hit in (await recall()).hits)
    assert (await recall()).recall_cache == "hit"
    await web_db.execute(text("""
        SELECT pg_sleep(greatest(0, extract(epoch FROM (expires_at - clock_timestamp()))) + 0.02)
        FROM chunk_acl WHERE chunk_id = :id AND subject_id = '11'
    """), {"id": chunk_id})
    current = await recall_stamp(web_db, 1)
    assert prior[0] == current[0] and current[2] == prior[2] + 1
    visible = await recall()
    assert visible.recall_cache == "miss" and any(hit["chunk_id"] == chunk_id for hit in visible.hits)


async def test_conversation_context_is_scoped_and_cannot_rewind_to_an_older_run(web_db: AsyncConnection) -> None:
    session = uuid4()
    newest = TopicContext("新设备 A28", ["A28"], ["新设备 A28"], 1)
    await store_context(app.state.engine, 1, 11, session, 40, newest)
    await store_context(app.state.engine, 1, 11, session, 39, TopicContext("旧设备 E17", ["E17"], [], 1))

    assert await load_context(app.state.engine, 1, 11, session) == newest
    assert await load_context(app.state.engine, 2, 11, session) == TopicContext()
    assert await load_context(app.state.engine, 1, 12, session) == TopicContext()
    await web_db.execute(text("UPDATE conversation_context SET updated_at = now() - interval '31 minutes'"))
    assert await load_context(app.state.engine, 1, 11, session) == TopicContext()


async def test_model_usage_is_tenant_scoped_and_keeps_call_time_prices(web_db: AsyncConnection, monkeypatch) -> None:
    monkeypatch.setenv("KNOWFORGE_LLM_INPUT_USD_PER_MILLION", "2")
    monkeypatch.setenv("KNOWFORGE_LLM_OUTPUT_USD_PER_MILLION", "5")
    monkeypatch.delenv("KNOWFORGE_LLM_ECONOMY_BASE_URL", raising=False)
    engine = app.state.engine
    model = {"tier": "economy", "model": "test"}
    run = await start_run(engine, 1, uuid4(), 11)
    attempts = [
        {**model, "status": "circuit_open"},
        {**model, "status": "invalid_output", "prompt_tokens": 100, "completion_tokens": 20},
        {**model, "status": "succeeded", "prompt_tokens": 120, "completion_tokens": 30},
    ]
    await append_step(engine, run, "llm_call", {"model_attempts": attempts}, final_status="succeeded")
    await start_run(engine, 1, uuid4(), 11)

    unpriced = await start_run(engine, 1, uuid4(), 11)
    await web_db.execute(text("UPDATE agent_runs SET created_at = now() - interval '1 day' WHERE id = :id"), {"id": unpriced})
    await append_step(engine, unpriced, "query_rewrite", {"model_attempts": [{**model, "status": "unavailable"}]})
    foreign = await start_run(engine, 2, uuid4(), 11)
    await append_step(engine, foreign, "llm_call", {"model_attempts": attempts})
    trace = await get_trace(engine, run, 1, 11, auditor=False)
    assert trace.steps[0].details == {"model_attempts": attempts}

    monkeypatch.setenv("KNOWFORGE_LLM_INPUT_USD_PER_MILLION", "100")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/v1/model-usage")).status_code == 401
        assert (await client.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})).status_code == 200
        assert (await client.get("/api/v1/model-usage")).status_code == 403
        await web_db.execute(text("UPDATE users SET role = 'platform_admin' WHERE id = 11"))
        response = await client.get("/api/v1/model-usage?days=3")
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"

    empty, previous, today = response.json()["daily"]
    assert empty["questions"] == 0 and empty["cost_per_question_usd"] is None
    assert previous["unpriced_calls"] == previous["missing_usage"] == 1
    assert previous["cost_per_question_usd"] is None
    assert today["questions"] == today["calls"] == 2
    assert today["prompt_tokens"] == 220 and today["completion_tokens"] == 50
    assert Decimal(today["known_cost_usd"]) == Decimal("0.00069")
    assert Decimal(today["cost_per_question_usd"]) == Decimal("0.000345")
    assert [step["step_type"] for step in response.json()["steps"]] == ["llm_call", "query_rewrite"]


async def test_execution_review_detects_signals_and_exposes_only_scoped_metadata(web_db, monkeypatch):
    await web_db.execute(text("""
        INSERT INTO users (id, tenant_id, username, password_hash, role)
        SELECT 12, 1, 'execution-admin', password_hash, 'platform_admin' FROM users WHERE id = 11
    """))
    engine = app.state.engine
    foreign = await start_run(engine, 2, uuid4(), 11)
    await append_step(engine, foreign, "error", {"code": "interrupted"}, final_status="failed")
    hits = (await web_db.execute(text("""
        SELECT id AS chunk_id, document_id, ordinal, content, heading_path
        FROM chunks WHERE document_id = 1 AND ordinal < 2 ORDER BY ordinal
    """))).mappings().all()

    async def retrieve(*args, **kwargs):
        return Retrieved(hits, 2)

    async def relevant(query, citations, *, scope):
        return citations

    selections = iter(("c1", "c2", "malformed", "c99"))

    async def select(*args, **kwargs):
        mark = next(selections)
        if mark == "malformed":
            raise InvalidSelection(attempts=[{"tier": "economy", "model": "fixture", "status": "invalid_output"}])
        return EvidenceSelection(ids=[mark]), {"model": "fixture", "prompt_version": "fixture", "model_tier": "economy"}

    monkeypatch.setattr("app.harness.singlehop.retrieve_hits", retrieve)
    monkeypatch.setattr("app.harness.singlehop.relevant_citations", relevant)
    monkeypatch.setattr("app.harness.singlehop.select_evidence", select)
    path = "/api/v1/execution-review"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as staff:
        await staff.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})
        assert (await staff.get(path)).status_code == 403
        run_ids = []
        for _ in range(4):
            response = await staff.post("/api/v1/chat/completions", json={"question": "E17 联网故障怎么处理？"})
            frame = next(frame for frame in response.text.split("\n\n") if frame.startswith("event: answer_done"))
            run_ids.append(loads(frame.splitlines()[1].removeprefix("data: "))["run_id"])

    first, changed, malformed, invalid = run_ids
    await web_db.execute(text("UPDATE agent_runs SET created_at = now() - interval '9 seconds' WHERE id = :id"), {"id": changed})
    await web_db.execute(text("""
        UPDATE agent_steps SET latency_ms = 801 WHERE run_id = :id AND step_type = 'retrieval'
    """), {"id": changed})
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as admin:
        login = await admin.post("/api/v1/auth/login", json={"username": "execution-admin", "password": "fixture-only-password"})
        assert login.status_code == 200
        listing = await admin.get(path)
        assert listing.status_code == 200 and listing.headers["cache-control"] == "no-store"
        rows = {item["run_id"]: item for item in listing.json()["items"]}
        assert set(rows) == {invalid, malformed, changed}
        assert rows[changed]["related_run_id"] == first
        assert set(rows[changed]["signals"]) == {"output_changed", "retrieval_slow", "answer_slow"}
        assert rows[invalid]["signals"] == ["invalid_citations"]
        assert rows[malformed]["signals"] == ["invalid_model_output"]
        assert "未获取 IP 地址" not in listing.text and "E17" not in listing.text
        assert (await admin.put(f"{path}/{foreign}")).status_code == 404
        candidate_path = f"{path}/{changed}/eval-case"
        reproduction = {"question": "E17 链路正常时要检查什么？", "expect": "answer", "gold_anchor": "检查 DHCP 地址池"}
        assert (await admin.get(candidate_path)).json() is None
        assert (await admin.put(candidate_path, json=reproduction)).status_code == 404
        marked = (await admin.put(f"{path}/{changed}")).json()
        assert marked["reviewed_at"]
        assert (await admin.put(f"{path}/{changed}")).json() == marked
        assert changed not in {item["run_id"] for item in (await admin.get(path)).json()["items"]}
        assert changed in {item["run_id"] for item in (await admin.get(path, params={"include_reviewed": True})).json()["items"]}
        assert (await admin.put(candidate_path, json={**reproduction, "gold_anchor": "未收录测试短语"})).status_code == 422
        candidate = (await admin.put(candidate_path, json=reproduction)).json()
        assert candidate["source_run_id"] == changed and candidate["source_message_id"] is None
        assert (await admin.put(candidate_path, json=reproduction)).json() == candidate
        accept_path = f"/api/v1/evals/cases/{candidate['id']}:accept"
        assert (await admin.post(accept_path)).status_code == 409
        queued = await admin.post("/api/v1/evals/runs", json={"case_id": candidate["id"]})
        assert queued.status_code == 202
        trial = await claim_eval(engine)
        snapshot = loads(trial["case_snapshot"])
        assert len(snapshot) == 1 and snapshot[0]["id"] == f"execution-{candidate['id']}"
        assert snapshot[0]["question"] == reproduction["question"]
        assert await finish_eval(engine, trial, {"dataset_sha256": trial["dataset_sha256"], "summary": {"passed": 1}, "cases": snapshot})
        accepted = (await admin.post(accept_path)).json()
        assert accepted["accepted_at"] and accepted["trial_passed"]
        assert (await admin.post("/api/v1/evals/runs", json={"suite": "expanded"})).status_code == 202
        expanded = await claim_eval(engine)
        assert loads(expanded["case_snapshot"])[-1] == snapshot[0]


async def test_training_export_requires_approval_and_excludes_its_partition_from_expanded_eval(web_db):
    engine = app.state.engine
    await web_db.execute(text("""
        INSERT INTO users (id, tenant_id, username, password_hash, role)
        SELECT v.id, v.tenant, v.name, u.password_hash, 'platform_admin'
        FROM users AS u CROSS JOIN (VALUES (12, 1, 'training-admin'), (13, 2, 'outside-admin')) AS v(id, tenant, name)
        WHERE u.id = 11
    """))
    gold = "MAC 地址和链路检查结果"
    distractor = "确认网线两端已插紧"
    reproduction = "E17 升级成工单时，应附上哪些现场结果？"

    async def accepted_case(question, anchor=gold):
        run = await start_run(engine, 1, uuid4(), 11)
        await web_db.execute(text("INSERT INTO execution_reviews (run_id, reviewed_by) VALUES (:run, 12)"), {"run": run})
        return await web_db.scalar(text("""
            INSERT INTO eval_cases (tenant_id, source_run_id, source_revision, question, expect, gold_anchor, updated_by, accepted_at)
            VALUES (1, :run, 1, :question, 'answer', :gold, 12, now()) RETURNING id
        """), {"run": run, "question": question, "gold": anchor})

    candidate = await accepted_case(reproduction)
    duplicate = await accepted_case("Ｅ１７ 升级成工单时应附上哪些现场结果!")
    held_out = await accepted_case("E17 链路正常时应该检查什么？", "检查 DHCP 地址池")
    approve = {"case_revision": 1, "distractor_anchor": distractor, "confirm_reviewed": True}
    path = f"/api/v1/evals/cases/{candidate}/training-example"
    export = "/api/v1/evals/training-examples.jsonl"
    async with (
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as admin,
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as outsider,
    ):
        assert (await admin.post("/api/v1/auth/login", json={"username": "training-admin", "password": "fixture-only-password"})).status_code == 200
        assert (await outsider.post("/api/v1/auth/login", json={"tenant": "test2", "username": "outside-admin", "password": "fixture-only-password"})).status_code == 200
        assert (await admin.get(export)).status_code == 404
        assert (await outsider.put(path, json=approve)).status_code == 404
        assert (await admin.put(path, json={**approve, "confirm_reviewed": False})).status_code == 422
        assert (await admin.put(f"/api/v1/evals/cases/{held_out}/training-example", json=approve)).status_code == 409
        assert (await admin.put(path, json={**approve, "distractor_anchor": "KF-RCA-91"})).status_code == 422
        assert (await admin.put(path, json={**approve, "distractor_anchor": gold})).status_code == 422
        assert (await admin.put(path, json=approve)).status_code == 200
        assert (await outsider.get(export)).status_code == 404
        downloaded = await admin.get(export)
        assert downloaded.status_code == 200 and downloaded.headers["x-sample-count"] == "1"
        row = loads(downloaded.text)
        assert row["provenance"]["case_id"] == candidate and row["provenance"]["origin"] == "execution"
        given = loads(row["messages"][1]["content"])
        target = loads(row["messages"][2]["content"])["ids"]
        assert given["question"] == reproduction and len(given["sentences"]) == 2
        assert [gold in item["text"] for item in given["sentences"] if item["id"] in target] == [True]

        async def assert_partition():
            assert (await admin.post("/api/v1/evals/runs", json={"suite": "expanded"})).status_code == 202
            job = await claim_eval(engine)
            ids = {case["id"] for case in loads(job["case_snapshot"])}
            assert f"execution-{candidate}" not in ids and f"execution-{duplicate}" not in ids
            assert f"execution-{held_out}" in ids
            assert await finish_eval(engine, job, None, error_code="evaluation_failed")

        await assert_partition()
        assert (await admin.delete(path)).json()["revoked_at"] is not None
        assert (await admin.get(export)).status_code == 404
        await assert_partition()


async def test_priority_resolves_visible_conflicts_and_respects_editor_scope(web_db, monkeypatch):
    await web_db.execute(text("UPDATE documents SET tenant_id = 1, owner_dept = 'support' WHERE id IN (1, 2)"))
    await web_db.execute(text("""
        INSERT INTO documents (id, tenant_id, title, content_hash, owner_dept)
        VALUES (3, 2, '其他企业规范', 'outside', 'support')
    """))
    await web_db.execute(text("""
        INSERT INTO users (id, tenant_id, username, password_hash, role, dept_code)
        SELECT 12, tenant_id, 'source-manager', password_hash, 'dept_admin', 'support' FROM users WHERE id = 11
    """))
    rows = (await web_db.execute(text("""
        UPDATE chunks AS c SET content = CASE document_id WHEN 1 THEN 'WX-410 的盘点周期为 30 天。'
                                                          ELSE 'WX-410 的盘点周期为 60 天。' END
        WHERE document_id IN (1, 2) AND ordinal = 0
        RETURNING c.id AS chunk_id, document_id, ordinal, content
    """))).mappings().all()
    hits = [{**row, "heading_path": [f"规范 {row['document_id']}", "盘点"]} for row in sorted(rows, key=lambda row: row["document_id"])]
    called = []

    async def retrieve(*args, **kwargs):
        return Retrieved(hits, 2)

    async def relevant(query, citations, *, scope):
        return citations

    async def select(query, candidates, *, tier):
        called.append(candidates)
        assert len(candidates) == 1 and "30 天" in candidates[0]["text"]
        return EvidenceSelection(ids=[candidates[0]["id"]]), {}

    monkeypatch.setattr("app.harness.singlehop.retrieve_hits", retrieve)
    monkeypatch.setattr("app.harness.singlehop.relevant_citations", relevant)
    monkeypatch.setattr("app.harness.singlehop.select_evidence", select)
    path = "/api/v1/documents/2/source-priority"
    update = {"source_priority": 2, "lifecycle_version": 1}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})
        assert (await client.patch(path, json=update)).status_code == 403

        session = uuid4()
        async def ask():
            response = await client.post("/api/v1/chat/completions", json={"question": "WX-410 的盘点周期是多少天？", "session_id": str(session)})
            frame = next(frame for frame in response.text.split("\n\n") if frame.startswith("event: answer_done"))
            return loads(frame.splitlines()[1].removeprefix("data: "))

        conflict = await ask()
        assert conflict["refusal"]["code"] == "source_conflict"
        assert conflict["answer"] is None and not called
        assert [item["document_id"] for item in conflict["partial_citations"]] == [1, 2]
        trace = (await client.get(f"/api/v1/agent-runs/{conflict['run_id']}/trace")).json()
        assert trace["status"] == "refused"
        assert any(step["step_type"] == "source_conflict" for step in trace["steps"])
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as editor:
            login = await editor.post("/api/v1/auth/login", json={"username": "source-manager", "password": "fixture-only-password"})
            assert login.status_code == 200
            assert (await editor.patch("/api/v1/documents/3/source-priority", json=update)).status_code == 404
            saved = await editor.patch(path, json=update)
            assert saved.json() == {**update, "lifecycle_version": 2}
            assert (await editor.patch(path, json=update)).status_code == 409
            assert (await editor.patch(path, json=saved.json())).status_code == 200
        assert await web_db.scalar(text("SELECT count(*) FROM source_priority_changes WHERE document_id = 2 AND changed_by = 12")) == 1
        resolved = await ask()
        assert resolved["refusal"] is None and not called
        assert "60 天" in resolved["answer"] and "30 天" not in resolved["answer"]
        assert resolved["source_resolution"] == {"document_id": 2, "source_priority": 2}
        assert [item["document_id"] for item in resolved["partial_citations"]] == [1]
        history_path = f"/api/v1/conversations/{session}/messages"
        assert (await client.get(history_path)).json()["items"][0]["source_resolution"] == resolved["source_resolution"]
        await web_db.execute(text("UPDATE chunks SET classification = 'confidential' WHERE document_id = 2"))
        history = (await client.get(history_path)).json()["items"][0]
        assert history["withheld"] and history["source_resolution"] is None
        visible = await ask()
        assert visible["refusal"] is None and "30 天" in visible["answer"] and "60 天" not in str(visible)


@pytest.mark.parametrize("revoked", [False, True])
async def test_resume_checks_current_owner_evidence_and_runs_only_the_remaining_hop(web_db, monkeypatch, revoked):
    engine = app.state.engine
    question = "F42 由谁负责？该团队的返修流程有哪些步骤？"
    owner_text = "F42 由硬件返修组负责。"
    owner = await web_db.scalar(text("UPDATE chunks SET content = :note WHERE document_id = 1 AND ordinal = 0 RETURNING id"), {"note": owner_text})
    process = await web_db.scalar(text("UPDATE chunks SET content = '硬件返修组返修流程：登记序列号。' WHERE document_id = 1 AND ordinal = 1 RETURNING id"))
    session = uuid4()
    run = await start_run(engine, 1, session, 11)
    await append_step(engine, run, "multi_hop_plan", {"route": "owner_process"})
    checkpoint = Checkpoint(
        question=question, search_query=question, session_id=session, top_k=5, action=None,
        plan=route_question(question), context=TopicContext(question=question),
        progress=HopProgress(next_hop=1, team="硬件返修组", first=[
            Citation(cmark="c1", document_id=1, chunk_id=owner, ordinal=0, heading_path=[], snippet=owner_text),
        ]),
    )
    step = await append_step(engine, run, "multi_hop_lookup", {"hop": "owner", "chunk_ids": [owner]}, snapshot=checkpoint.model_dump(mode="json"))
    if revoked:
        await web_db.execute(text("UPDATE chunks SET classification = 'confidential' WHERE id = :id"), {"id": owner})
    calls = []

    async def retrieve(engine, question, tenant_id, mode, top_k, *, user_id, classification, rerank, wait_for_rerank):
        calls.append((question, classification))
        return Retrieved([{"chunk_id": process, "document_id": 1, "ordinal": 1, "heading_path": [],
                           "content": "硬件返修组返修流程：登记序列号。"}], 1)

    monkeypatch.setattr("app.harness.multihop.retrieve_hits", retrieve)
    path = f"/api/v1/agent-runs/{run}:resume"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})).status_code == 200
        assert "检查点已变化" in (await client.post(path, json={"seq": step.seq - 1})).text
        response = await client.post(path, json={"seq": step.seq})
        result = next(frame for frame in response.text.split("\n\n") if frame.startswith("event: answer_done"))
        answer = loads(result.splitlines()[1].removeprefix("data: "))
        duplicate = await client.post(path, json={"seq": step.seq})
        assert "event: run_state" in duplicate.text and "event: answer_done" not in duplicate.text
        trace = (await client.get(f"/api/v1/agent-runs/{run}/trace")).json()
        assert trace["resume_seq"] is None
        assert [item["seq"] for item in trace["steps"]] == list(range(1, len(trace["steps"]) + 1))
    assert await web_db.scalar(text("SELECT count(*) FROM messages WHERE run_id = :run"), {"run": run}) == 1
    if revoked:
        assert not answer["citations"] and not calls
        assert trace["status"] == "refused"
    else:
        assert calls == [("硬件返修组 返修流程有哪些步骤？", "public")]
        assert [item["chunk_id"] for item in answer["citations"]] == [owner, process]
        assert trace["status"] == "succeeded"


@pytest.mark.parametrize(("stage", "changed", "expected"), [
    ("run_intake", None, ["retrieval", "evidence_relevance", "llm_call"]),
    ("retrieval", None, ["evidence_relevance", "llm_call"]),
    ("evidence_relevance", None, ["llm_call"]),
    ("llm_call", None, []),
    ("retrieval", "revoked", []),
    ("llm_call", "revoked", []),
    ("llm_call", "edited", []),
])
async def test_single_hop_resumes_from_the_persisted_stage(web_db, monkeypatch, stage, changed, expected):
    engine = app.state.engine
    session = uuid4()
    run = await start_run(engine, 1, session, 11)
    question = "E17 联网故障怎么处理？"
    snippet = "E17 表示设备未获取 IP 地址。"
    chunk_id = await web_db.scalar(text("SELECT id FROM chunks WHERE document_id = 1 AND ordinal = 0"))
    cite = Citation(cmark="c1", document_id=1, chunk_id=chunk_id, ordinal=0, heading_path=["E17 联网故障"], snippet=snippet)
    usage = {"prompt_tokens": 37, "completion_tokens": 5}
    progress = {
        "run_intake": None,
        "retrieval": SingleProgress(next_step="relevance", decision="candidates_found", candidates=[cite]),
        "evidence_relevance": SingleProgress(next_step="selection", decision="relevant_candidates", candidates=[cite]),
        "llm_call": SingleProgress(next_step="finalize", decision="relevant_citations", citations=[cite], usage=usage),
    }[stage]
    checkpoint = Checkpoint(
        question=question, session_id=session, top_k=5, action=None,
        search_query=question if progress else None, context=TopicContext(question=question) if progress else None,
        prior_context=None if progress else TopicContext(), single=progress,
    )
    step = await append_step(engine, run, stage, {}, snapshot=checkpoint.model_dump(mode="json"))
    if changed == "revoked":
        await web_db.execute(text("UPDATE chunks SET classification = 'confidential' WHERE id = :id"), {"id": chunk_id})
    if changed == "edited":
        await web_db.execute(text("UPDATE chunks SET content = '该故障码暂未归档。' WHERE id = :id"), {"id": chunk_id})
    calls = []

    async def retrieve(*args, **kwargs):
        calls.append("retrieval")
        return Retrieved([{"chunk_id": chunk_id, "document_id": 1, "ordinal": 0, "heading_path": cite.heading_path, "content": snippet}], 1)

    async def relevant(query, citations, *, scope):
        calls.append("evidence_relevance")
        return citations

    async def select(query, candidates, *, tier):
        calls.append("llm_call")
        return EvidenceSelection(ids=["c1"]), usage

    monkeypatch.setattr("app.harness.singlehop.retrieve_hits", retrieve)
    monkeypatch.setattr("app.harness.singlehop.relevant_citations", relevant)
    monkeypatch.setattr("app.harness.singlehop.select_evidence", select)
    checkpoint_path = f"/api/v1/conversations/{session}/checkpoint"
    resume_path = f"/api/v1/agent-runs/{run}:resume"
    if stage == "retrieval" and changed is None:
        await web_db.execute(text("""
            INSERT INTO users (id, tenant_id, username, password_hash, role, dept_code)
            SELECT 12, tenant_id, 'other-actor', password_hash, role, dept_code FROM users WHERE id = 11
        """))
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as other:
            login = await other.post("/api/v1/auth/login", json={"username": "other-actor", "password": "fixture-only-password"})
            assert login.status_code == 200
            assert (await other.get(checkpoint_path)).json() is None
            assert (await other.post(resume_path, json={"seq": step.seq})).status_code == 404
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.post("/api/v1/auth/login", json={"username": "auth-test", "password": "fixture-only-password"})
        assert (await client.get(checkpoint_path)).json() == {"run_id": run, "seq": step.seq, "question": question}
        assert (await client.get(f"/api/v1/conversations/{uuid4()}/checkpoint")).json() is None
        response = await client.post(resume_path, json={"seq": step.seq})
        frame = next(frame for frame in response.text.split("\n\n") if frame.startswith("event: answer_done"))
        answer = loads(frame.splitlines()[1].removeprefix("data: "))
        assert (await client.get(checkpoint_path)).json() is None
    assert calls == expected
    if changed:
        assert not answer["citations"] and answer["answer"] is None and answer["usage"] is None
    else:
        assert answer["citations"] == [cite.model_dump()] and answer["usage"] == usage


@pytest.mark.skipif(
    not os.getenv("KNOWFORGE_EMBED_MODEL_DIR"),
    reason="Set KNOWFORGE_EMBED_MODEL_DIR to run the offline BGE regression",
)
async def test_real_manual_rejects_expense_query_and_keeps_ticket_evidence(search_db: AsyncConnection) -> None:
    from app.ingestion.embedder import embed_passages, embed_query

    path = Path(__file__).resolve().parents[3] / "examples" / "ax100-troubleshooting.md"
    title, sections = split_markdown(path.read_text(encoding="utf-8"), path.stem)
    vectors = embed_passages([" / ".join([*section.heading_path, section.content]) for section in sections])
    await search_db.execute(
        text("INSERT INTO documents (id, tenant_id, title, content_hash) VALUES (3, 3, :title, 'manual')"),
        {"title": title},
    )
    await search_db.execute(
        text("""
            INSERT INTO chunks (document_id, ordinal, heading_path, content, embedding, classification)
            VALUES (3, :ordinal, :heading_path, :content, CAST(:embedding AS vector), 'public')
        """),
        [
            {"ordinal": ordinal, "heading_path": section.heading_path, "content": section.content, "embedding": vector}
            for ordinal, (section, vector) in enumerate(zip(sections, vectors, strict=True))
        ],
    )

    for query, expected in [("财务报销额度", []), ("工单要附哪些信息？", [3])]:
        vector_hits = await search_vectors(search_db, embed_query(query), tenant_id=3)
        keyword_hits = await search_chunks(search_db, query, tenant_id=3)
        assert [hit["ordinal"] for hit in reciprocal_rank_fusion(keyword_hits, vector_hits)] == expected
