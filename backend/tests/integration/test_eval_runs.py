from contextlib import AsyncExitStack, asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from app.auth.session import PASSWORD_HASH
from app.evals.runs import LeaseLost, claim_eval, finish_eval, save_progress
from app.main import app

pytestmark = pytest.mark.integration


async def test_eval_permissions_progress_expiry_and_tenant_scoped_reports(migrated_db, monkeypatch):
    class TestDatabase:
        @asynccontextmanager
        async def connect(self):
            yield migrated_db

        begin = connect

    engine = TestDatabase()
    monkeypatch.setattr(app.state, "engine", engine, raising=False)
    await migrated_db.execute(text("INSERT INTO tenants (id, name, code) VALUES (22, 'Other', 'other-eval')"))
    password = "integration-eval-password"
    await migrated_db.execute(text("""
        INSERT INTO users (tenant_id, username, password_hash, role)
        VALUES (1, 'eval-admin', :hash, 'platform_admin'), (1, 'eval-staff', :hash, 'staff'),
            (22, 'eval-other-admin', :hash, 'platform_admin')
    """), {"hash": PASSWORD_HASH.hash(password)})

    async with AsyncExitStack() as stack:
        async def login(username, tenant="demo"):
            client = await stack.enter_async_context(AsyncClient(transport=ASGITransport(app=app), base_url="http://test"))
            assert (await client.post("/api/v1/auth/login", json={"tenant": tenant, "username": username, "password": password})).status_code == 200
            return client

        admin = await login("eval-admin")
        staff = await login("eval-staff")
        foreign = await login("eval-other-admin", "other-eval")
        endpoint = "/api/v1/evals/runs"
        assert (await staff.post(endpoint, json={"top_k": 5})).status_code == 403
        assert (await staff.get(endpoint)).status_code == 403
        submission = await admin.post(endpoint, json={"top_k": 5})
        assert submission.status_code == 202, submission.text
        run = submission.json()
        detail_url = f"{endpoint}/{run['id']}"
        assert (await foreign.get(detail_url)).status_code == 404
        assert (await foreign.get(endpoint)).json()["items"] == []
        assert (await admin.post(endpoint, json={"top_k": 1})).status_code == 409

        acquired = await claim_eval(engine)
        assert acquired["id"] == run["id"] and await claim_eval(engine) is None
        await save_progress(engine, acquired, 1)
        state = (await admin.get(detail_url)).json()
        assert state["status"] == "running" and state["cases_done"] == 1

        await migrated_db.execute(text("UPDATE eval_runs SET lease_until = now() - interval '1 second' WHERE id = :id"), {"id": run["id"]})
        recovered = await claim_eval(engine)
        assert recovered["id"] == acquired["id"] and recovered["lease_token"] != acquired["lease_token"]
        with pytest.raises(LeaseLost):
            await save_progress(engine, acquired, 2)
        assert not await finish_eval(engine, acquired, None, error_code="late-arrival")

        assert await finish_eval(engine, recovered, {
            "dataset_sha256": recovered["dataset_sha256"], "summary": {"passed": run["case_count"]},
            "cases": [{"id": f"case-{i}", "passed": True, "run_id": 404, "error": "internal"} for i in range(run["case_count"])],
        })
        completed = (await admin.get(detail_url)).json()
        assert completed["status"] == "completed" and completed["gate_passed"]
        assert completed["report"]["cases"][0] == {"id": "case-0", "passed": True}
        assert (await foreign.post(endpoint, json={"baseline_id": run["id"]})).status_code == 404
        comparison = await admin.post(endpoint, json={"baseline_id": run["id"], "top_k": 1})
        assert comparison.status_code == 202 and comparison.json()["baseline_id"] == run["id"]
        page = (await admin.get(endpoint, params={"page_size": 1})).json()
        assert page["next_before"] == comparison.json()["id"]
        older = (await admin.get(endpoint, params={"page_size": 1, "before": page["next_before"]})).json()
        assert older["items"][0]["id"] == run["id"]
