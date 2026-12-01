from contextlib import AsyncExitStack, asynccontextmanager
from json import loads
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from app.auth.session import PASSWORD_HASH
from app.evals.runs import claim_eval, finish_eval
from app.llm.gateway import EvidenceSelection
from app.main import app
from app.retrieval.service import Retrieved

pytestmark = pytest.mark.integration


async def test_feedback_has_owner_scope_revision_and_history_respects_revocation(migrated_db, monkeypatch):
    class TestDatabase:
        @asynccontextmanager
        async def connect(self):
            yield migrated_db

        begin = connect

    monkeypatch.setattr(app.state, "engine", TestDatabase(), raising=False)
    await migrated_db.execute(text("INSERT INTO tenants (id, name, code) VALUES (22, 'Other', 'other-feedback')"))
    await migrated_db.execute(text("""
        INSERT INTO users (tenant_id, username, password_hash, role, dept_code)
        VALUES (1, 'reporter', :hash, 'staff', 'support'), (1, 'reviewer', :hash, 'platform_admin', NULL),
            (22, 'other-reviewer', :hash, 'platform_admin', NULL)
    """), {"hash": PASSWORD_HASH.hash("feedback-fixture")})
    doc = await migrated_db.scalar(text("""
        INSERT INTO documents (tenant_id, title, content_hash, owner_dept)
        VALUES (1, '部门流程', 'message-fixture', 'support') RETURNING id
    """))
    snippet = "重试失败后，请登记内部测试单号。"
    chunk = await migrated_db.scalar(text("""
        INSERT INTO chunks (document_id, ordinal, heading_path, content, classification)
        VALUES (:doc, 0, ARRAY['内部测试'], :content, 'internal') RETURNING id
    """), {"doc": doc, "content": snippet})

    async def hits(*args, **kwargs):
        return Retrieved([{"chunk_id": chunk, "document_id": doc, "ordinal": 0, "heading_path": ["内部测试"], "content": snippet}], 1)

    async def rank(question, citations, *, scope=None):
        return citations

    async def choose(question, candidates, *, tier):
        assert tier == "economy"
        assert candidates[0]["heading"] == "内部测试"
        return EvidenceSelection(ids=[candidates[0]["id"]]), {}

    monkeypatch.setattr("app.harness.singlehop.retrieve_hits", hits)
    monkeypatch.setattr("app.harness.singlehop.relevant_citations", rank)
    monkeypatch.setattr("app.harness.singlehop.select_evidence", choose)
    async with AsyncExitStack() as stack:
        async def login(username, tenant="demo"):
            client = await stack.enter_async_context(AsyncClient(transport=ASGITransport(app=app), base_url="http://test"))
            assert (await client.post("/api/v1/auth/login", json={"tenant": tenant, "username": username, "password": "feedback-fixture"})).status_code == 200
            return client

        reporter = await login("reporter")
        reviewer = await login("reviewer")
        foreign = await login("other-reviewer", "other-feedback")
        session = str(uuid4())
        question = "重试失败后的下一步是什么？"
        response = await reporter.post("/api/v1/chat/completions", json={"question": question, "session_id": session})
        frame = next(item for item in response.text.split("\n\n") if item.startswith("event: answer_done\n"))
        answer = loads(frame.splitlines()[1].removeprefix("data: "))
        message_id = answer["message_id"]
        history = f"/api/v1/conversations/{session}/messages"
        assert (await reporter.get(history)).json()["items"][0]["citations"][0]["snippet"] == snippet
        assert (await reviewer.get(history)).json()["items"] == []

        feedback = f"/api/v1/messages/{message_id}/feedback"
        review = f"/api/v1/feedback/{message_id}/review"
        queue = "/api/v1/feedback/review"
        body = {"verdict": "wrong_citation", "note": "仅本人可见的备注", "review_context": "可共享复现摘要"}
        assert (await reviewer.post(feedback, json=body)).status_code == 404
        saved = (await reporter.post(feedback, json=body)).json()
        assert saved["revision"] == 1 and (await reporter.post(feedback, json=body)).json() == saved
        assert (await reporter.get(queue)).status_code == 403
        observed = await reviewer.get(queue)
        assert all(value not in observed.text for value in (question, snippet, body["note"]))
        assert observed.json()["items"][0]["review_context"] == body["review_context"]
        assert observed.json()["total"] == 1

        rating = {"revision": 1, "quality": "poor", "issue": "unsupported"}
        assert (await foreign.put(review, json=rating)).status_code == 404
        assert (await foreign.get(queue)).json()["items"] == []
        result = (await reviewer.put(review, json=rating)).json()
        assert result["quality"] == "poor" and result["revision"] == 2
        assert (await reviewer.put(review, json=rating)).status_code == 409

        case_path = f"/api/v1/feedback/{message_id}/eval-case"
        case_body = {"feedback_revision": 2, "question": "E17 链路正常时如何检查地址池？", "expect": "answer", "gold_anchor": "检查 DHCP 地址池"}
        assert (await reporter.put(case_path, json=case_body)).status_code == 403
        assert (await foreign.put(case_path, json=case_body)).status_code == 404
        assert (await reviewer.put(case_path, json={**case_body, "gold_anchor": "KF-RCA-91"})).status_code == 422
        candidate = (await reviewer.put(case_path, json=case_body)).json()
        put_again = (await reviewer.put(case_path, json=case_body)).json()
        assert candidate["id"] == put_again["id"] and candidate["revision"] == put_again["revision"] == 1
        accept = f"/api/v1/evals/cases/{candidate['id']}:accept"
        run_path = "/api/v1/evals/runs"
        assert (await reviewer.post(accept)).status_code == 409
        assert (await foreign.post(run_path, json={"case_id": candidate["id"]})).status_code == 404
        assert (await reviewer.post(run_path, json={"suite": "expanded"})).status_code == 409

        async def pass_trial(case):
            queued = await reviewer.post(run_path, json={"case_id": case["id"]})
            assert queued.status_code == 202 and queued.json()["suite"] == "trial"
            job = await claim_eval(app.state.engine)
            snapshot = loads(job["case_snapshot"])
            assert snapshot[0]["question"] == case["question"] and len(snapshot) == 1
            assert await finish_eval(app.state.engine, job, {"dataset_sha256": job["dataset_sha256"], "summary": {"passed": 1}, "cases": snapshot})

        await pass_trial(candidate)
        revised = (await reviewer.put(case_path, json={**case_body, "question": "E17 链路正常时应请管理员检查什么？"})).json()
        assert revised["revision"] == 2 and revised["trial_id"] is None
        assert (await reviewer.post(accept)).status_code == 409
        await pass_trial(revised)
        assert (await reviewer.post(accept)).json()["accepted_at"] is not None
        expanded = await reviewer.post(run_path, json={"suite": "expanded"})
        assert expanded.status_code == 202 and expanded.json()["case_count"] == 17
        snapshot_job = await claim_eval(app.state.engine)
        final_case = loads(snapshot_job["case_snapshot"])[-1]
        assert (final_case["id"], final_case["question"], final_case["gold"]) == (
            f"feedback-{revised['id']}", revised["question"], ["检查 DHCP 地址池"],
        )

        assert (await reporter.post(feedback, json={"verdict": "stale"})).json()["revision"] == 3
        assert await finish_eval(app.state.engine, snapshot_job, None, error_code="evaluation_failed")
        assert (await reviewer.post(run_path, json={"suite": "expanded"})).status_code == 409
        changed = (await reviewer.get(queue)).json()["items"][0]
        assert changed["quality"] is None and changed["review_context"] is None
        assert (await reporter.post(feedback, json={"verdict": "useful"})).status_code == 200
        stats = (await reviewer.get(queue)).json()
        assert stats["items"] == [] and stats["useful"] == stats["total"] == 1

        await migrated_db.execute(text("UPDATE chunks SET classification = 'confidential' WHERE id = :id"), {"id": chunk})
        redacted = (await reporter.get(history)).json()["items"][0]
        assert redacted["withheld"] and redacted["citations"] == []
        assert redacted["feedback"]["verdict"] == "useful"
