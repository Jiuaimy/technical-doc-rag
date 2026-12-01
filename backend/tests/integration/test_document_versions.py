from json import loads
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from app.main import app
from app.llm.gateway import EvidenceSelection
from app.harness.checkpoints import Checkpoint
from app.harness.context import TopicContext
from app.harness.state import append_step, start_run

from test_document_ingestion import document_db, login

pytestmark = pytest.mark.integration


@pytest.fixture
async def version_client(document_db, monkeypatch):
    await document_db.execute(text("""
        INSERT INTO documents (tenant_id,title,content_hash,dedupe_scope,owner_dept,source_name,series_key,version,effective_at,status)
        VALUES (1,'KFD-742 V1','version-one','versions','support','v1.md','kfd-742','V1','2024-01-01','active'),
               (1,'KFD-742 V2','version-two','versions','support','v2.md','kfd-742','V2','2025-01-01','active'),
               (1,'KFD-742 V3','version-three','versions','support','v3.md','kfd-742','V3','2099-01-01','active')
    """))
    await document_db.execute(text("""
        INSERT INTO chunks (document_id,ordinal,heading_path,content,classification)
        SELECT id,0,ARRAY[title], 'KFD-742 完成上电自检时，电源灯呈' ||
            CASE version WHEN 'V1' THEN '绿色闪烁' WHEN 'V2' THEN '绿色常亮' ELSE '蓝色常亮' END || '。','public'
        FROM documents WHERE series_key='kfd-742'
    """))

    async def relevant(question, citations, **kwargs):
        return citations

    async def select(question, sentences, **kwargs):
        return EvidenceSelection(ids=[row["id"] for row in sentences]), {}

    async def retrieve(*args, **kwargs):
        from app.retrieval.service import retrieve_hits
        return await retrieve_hits(*args[:3], "keyword", args[4], user_id=kwargs["user_id"])

    monkeypatch.setattr("app.harness.singlehop.retrieve_hits", retrieve)
    monkeypatch.setattr("app.harness.singlehop.relevant_citations", relevant)
    monkeypatch.setattr("app.harness.singlehop.select_evidence", select)
    monkeypatch.setattr("app.retrieval.reranker.score_pairs", lambda question, passages: [3.0] * len(passages))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await login(client, "manager")
        yield client, document_db


async def answer(client, **fields):
    response = await client.post("/api/v1/chat/completions", json={"question": "KFD-742 电源灯是什么状态？", **fields})
    assert response.status_code == 200, response.text
    frame = next(frame for frame in response.text.split("\n\n") if frame.startswith("event: answer_done"))
    return loads(frame.splitlines()[1].removeprefix("data: "))


async def test_current_version_excludes_old_and_future_evidence(version_client):
    client, _ = version_client
    result = await answer(client)
    assert "绿色常亮" in result["answer"]
    assert "绿色闪烁" not in result["answer"] and "蓝色常亮" not in result["answer"]
    assert {note["version"] for note in result["version_notes"]} == {"V2"}


async def test_explicit_history_can_read_archived_revision_without_polluting_current(version_client):
    client, db = version_client
    await db.execute(text("UPDATE documents SET status='archived' WHERE version='V1'"))
    result = await answer(client, question="KFD-742 V1 电源灯是什么状态？")
    assert "绿色闪烁" in result["answer"] and "绿色常亮" not in result["answer"]
    assert {note["version"] for note in result["version_notes"]} == {"V1"}
    assert "绿色常亮" in (await answer(client))["answer"]


async def test_multiple_revisions_share_keyword_vector_and_bm25_visibility(version_client, monkeypatch):
    client, db = version_client
    await db.execute(text("UPDATE chunks SET embedding=CAST(:embedding AS vector) WHERE document_id IN (SELECT id FROM documents WHERE series_key='kfd-742')"),
                     {"embedding": str([1.0] + [0.0] * 511)})
    monkeypatch.setattr("app.ingestion.embedder.embed_query", lambda q: str([1.0] + [0.0] * 511))
    for mode in ("keyword", "vector", "bm25", "hybrid"):
        response = await client.get("/api/v1/search/retrieve", params={"q": "KFD-742 电源灯", "mode": mode})
        assert response.status_code == 200
        assert response.json() and all("绿色常亮" in hit["content"] for hit in response.json())


async def test_conflicting_metadata_refuses_instead_of_joining_versions(version_client):
    client, db = version_client
    await db.execute(text("""
        INSERT INTO documents (tenant_id,title,content_hash,dedupe_scope,owner_dept,series_key,version,effective_at,status)
        VALUES (1,'KFD-742 conflict','conflict-version','other-scope','support','kfd-742','V9','2025-01-01','active')
    """))
    result = await answer(client, question="KFD-742 当前版本电源灯是什么状态？")
    assert result["answer"] is None and not result["citations"]
    assert result["refusal"]["code"] == "version_information_missing"


async def test_missing_metadata_or_future_version_produces_explicit_refusal(version_client):
    client, db = version_client
    future = await answer(client, document_series="kfd-742", document_version="V3")
    assert future["refusal"]["code"] == "version_information_missing"
    await db.execute(text("UPDATE documents SET series_key=NULL,effective_at=NULL WHERE version IN ('V1','V2')"))
    result = await answer(client, document_series="kfd-742")
    assert result["answer"] is None and result["refusal"]["code"] == "version_information_missing"
    result = await answer(client)
    assert result["answer"] is None and result["refusal"]["code"] == "version_information_missing"


async def test_quote_edit_between_selection_and_response_is_rejected(version_client, monkeypatch):
    client, db = version_client

    async def changed(question, sentences, **kwargs):
        await db.execute(text("UPDATE chunks SET content='已经改成其他内容。' WHERE document_id IN (SELECT id FROM documents WHERE version='V2')"))
        return EvidenceSelection(ids=[sentences[0]["id"]]), {}

    monkeypatch.setattr("app.harness.singlehop.select_evidence", changed)
    result = await answer(client)
    assert result["answer"] is None and not result["citations"]


async def test_explicit_history_keeps_acl_and_never_exposes_abolished_documents(version_client):
    client, db = version_client
    await db.execute(text("UPDATE documents SET status='archived',expire_at='2025-01-01' WHERE version='V1'"))
    fields = {"document_series": "kfd-742", "document_version": "V1"}
    assert "绿色闪烁" in (await answer(client, **fields))["answer"]
    await db.execute(text("""
        INSERT INTO chunk_acl (chunk_id,subject_type,subject_id,effect)
        SELECT c.id,'user',CAST(u.id AS text),'deny' FROM chunks c JOIN documents d ON d.id=c.document_id
        CROSS JOIN users u WHERE d.version='V1' AND u.username='manager'
    """))
    denied = await answer(client, **fields)
    assert denied["answer"] is None and not denied["citations"]
    await db.execute(text("DELETE FROM chunk_acl WHERE effect='deny'"))
    await db.execute(text("UPDATE documents SET status='abolished' WHERE version='V1'"))
    abolished = await answer(client, **fields)
    assert abolished["answer"] is None and not abolished["citations"]


async def test_reused_version_label_with_different_dates_is_ambiguous(version_client):
    client, db = version_client
    await db.execute(text("""
        INSERT INTO documents (tenant_id,title,content_hash,dedupe_scope,owner_dept,series_key,version,effective_at,status)
        VALUES (1,'Ambiguous V1','reused-label','other-scope','support','kfd-742','V1','2024-02-01','active')
    """))
    result = await answer(client, document_series="kfd-742", document_version="V1")
    assert result["answer"] is None and not result["citations"]
    assert result["refusal"]["code"] == "version_information_missing"


async def test_history_scope_survives_a_persisted_stream_checkpoint(version_client):
    client, db = version_client
    session = uuid4()
    user_id = await db.scalar(text("SELECT id FROM users WHERE username='manager'"))
    run_id = await start_run(app.state.engine, 1, session, user_id)
    question = "电源灯是什么状态？"
    checkpoint = Checkpoint(question=question, search_query=question, session_id=session, top_k=5, action=None,
                            context=TopicContext(question=question), document_series="kfd-742", document_version="V1")
    step = await append_step(app.state.engine, run_id, "run_intake", {}, snapshot=checkpoint.model_dump(mode="json"))
    response = await client.post(f"/api/v1/agent-runs/{run_id}:resume", json={"seq": step.seq})
    assert response.status_code == 200
    frame = next(frame for frame in response.text.split("\n\n") if frame.startswith("event: answer_done"))
    result = loads(frame.splitlines()[1].removeprefix("data: "))
    assert "绿色闪烁" in result["answer"] and "绿色常亮" not in result["answer"]
    assert {note["version"] for note in result["version_notes"]} == {"V1"}
