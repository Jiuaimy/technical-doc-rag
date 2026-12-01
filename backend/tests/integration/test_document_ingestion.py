from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from app.auth.session import PASSWORD_HASH
from app.authz.chunks import verified_evidence, visible_chunk_ids
from app.ingestion.jobs import claim_job, complete_job, prepare_chunks, process_next
from app.main import app

pytestmark = pytest.mark.integration

MARKDOWN = "# 编号 KFD-611 的校验手册\n\n## KFD-611 上电校验\n\nKFD-611 的电源灯应为常亮。".encode()
EMBEDDING = str([1.0] + [0.0] * 511)


@pytest.fixture
async def document_db(migrated_db: AsyncConnection, monkeypatch: pytest.MonkeyPatch) -> AsyncConnection:
    class TransactionalDatabase:
        @asynccontextmanager
        async def connect(self):
            yield migrated_db

        begin = connect

    monkeypatch.setattr(app.state, "engine", TransactionalDatabase(), raising=False)
    monkeypatch.setattr("app.ingestion.jobs.embed_passages", lambda passages: [EMBEDDING for _ in passages])
    await migrated_db.execute(text("""
        INSERT INTO users (tenant_id, username, password_hash, role, dept_code)
        VALUES (1, 'manager', :hash, 'dept_admin', 'support'), (1, 'reader', :hash, 'hr', 'hr')
    """), {"hash": PASSWORD_HASH.hash("fixture-password")})
    return migrated_db


async def login(client: AsyncClient, username: str) -> None:
    response = await client.post("/api/v1/auth/login", json={"username": username, "password": "fixture-password"})
    assert response.status_code == 200


async def test_single_user_login_and_previous_sessions_are_restricted(document_db: AsyncConnection, monkeypatch) -> None:
    await document_db.execute(text("UPDATE users SET username='admin' WHERE username='manager'"))
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as owner, AsyncClient(transport=transport, base_url="http://test") as other:
        await login(other, "reader")
        monkeypatch.setitem(app.state._state, "agent_extensions", False)
        assert (await other.get("/api/v1/auth/me")).status_code == 401
        assert (await other.post("/api/v1/auth/refresh")).status_code == 401
        assert (await other.post("/api/v1/auth/login", json={"username": "reader", "password": "fixture-password"})).status_code == 401
        assert (await owner.post("/api/v1/auth/login", json={"tenant": "other", "username": "admin", "password": "fixture-password"})).status_code == 401
        await login(owner, "admin")
        assert (await owner.get("/api/v1/auth/me")).json()["username"] == "admin"
        assert (await owner.post("/api/v1/auth/refresh")).status_code == 204
        upload = await owner.post("/api/v1/documents", files={"file": ("manual.md", MARKDOWN, "text/markdown")})
        assert upload.status_code == 202
        assert (await owner.post("/api/v1/auth/logout")).status_code == 204
        assert (await owner.get("/api/v1/auth/me")).status_code == 401


async def test_upload_publish_grant_revoke_and_archive(document_db: AsyncConnection) -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as manager, AsyncClient(transport=transport, base_url="http://test") as reader:
        await login(manager, "manager")
        await login(reader, "reader")
        file = {"file": ("../manual.md", MARKDOWN, "text/markdown")}
        forbidden = await reader.post("/api/v1/documents", files=file)
        assert forbidden.status_code == 403
        binary = await manager.post("/api/v1/documents", files={"file": ("manual.md", b"\x00bad", "text/markdown")})
        assert binary.status_code == 415
        uploaded = await manager.post("/api/v1/documents", files=file)
        assert uploaded.status_code == 202, uploaded.text
        job = uploaded.json()
        doc = job["document_id"]
        same = (await manager.post("/api/v1/documents", files=file)).json()
        assert same["duplicate"] and same["task_id"] == job["task_id"]
        status_path = f"/api/v1/documents/{doc}/status"
        publish = {"status": "active", "lifecycle_version": 1}
        assert (await manager.patch(status_path, json=publish)).status_code == 409
        assert await process_next(app.state.engine)

        path = "/api/v1/search/retrieve"
        query = {"q": "KFD-611", "mode": "keyword"}
        assert not (await manager.get(path, params=query)).json()
        assert (await manager.patch(status_path, json=publish)).status_code == 200
        assert (await manager.get(path, params=query)).json()[0]["document_id"] == doc
        assert not (await reader.get(path, params=query)).json()

        chunks = (await manager.get(f"/api/v1/documents/{doc}/chunks")).json()
        acl = f"/api/v1/documents/{doc}/chunks/{chunks[0]['id']}/acl"
        assert (await manager.put(acl, json={"username": "reader", "effect": "allow"})).status_code == 204
        assert (await reader.get(path, params=query)).json()[0]["document_id"] == doc
        assert (await manager.put(acl, json={"username": "reader", "effect": "remove"})).status_code == 204
        assert not (await reader.get(path, params=query)).json()

        assert (await manager.delete(f"/api/v1/documents/{doc}?lifecycle_version=1")).status_code == 409
        assert (await manager.delete(f"/api/v1/documents/{doc}?lifecycle_version=2")).status_code == 200
        assert not (await manager.get(path, params=query)).json()
        assert (await manager.get("/api/v1/documents")).json()["items"][0]["status"] == "archived"


async def test_expired_lease_is_reclaimed_and_stale_worker_cannot_publish_chunks(document_db: AsyncConnection) -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await login(client, "manager")
        response = await client.post("/api/v1/documents", files={"file": ("manual.md", MARKDOWN, "text/markdown")})
        job_id = UUID(response.json()["task_id"])

    first = await claim_job(app.state.engine)
    assert first["id"] == job_id
    await document_db.execute(text("UPDATE ingest_jobs SET lease_until = now() - interval '1 second' WHERE id = :id"), {"id": job_id})
    second = await claim_job(app.state.engine)
    assert second["id"] == job_id and second["lease_token"] != first["lease_token"]
    title, sections = prepare_chunks(MARKDOWN, "manual.md")
    await complete_job(app.state.engine, first, title, sections, [EMBEDDING])
    assert not await document_db.scalar(text("SELECT count(*) FROM chunks WHERE document_id = :id"), {"id": first["document_id"]})
    await complete_job(app.state.engine, second, title, sections, [EMBEDDING])
    assert await document_db.scalar(text("SELECT count(*) FROM chunks WHERE document_id = :id"), {"id": first["document_id"]}) == 1


async def test_batch_ingestion_reports_bad_markdown_and_respects_future_effective_date(document_db: AsyncConnection) -> None:
    future = (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await login(client, "manager")
        response = await client.post("/api/v1/documents:batch_ingest", data={"effective_at": future}, files=[
            ("files", ("active-tomorrow.md", MARKDOWN, "text/markdown")),
            ("files", ("missing-body.md", b"# Only a heading", "text/markdown")),
        ])
        assert response.status_code == 202, response.text
        good, bad = response.json()
        assert await process_next(app.state.engine)
        assert await process_next(app.state.engine)
        items = {doc["id"]: doc for doc in (await client.get("/api/v1/documents")).json()["items"]}
        assert items[good["document_id"]]["ingestion_status"] == "ready"
        assert items[bad["document_id"]]["error_code"] == "invalid_markdown"

        response = await client.patch(f"/api/v1/documents/{good['document_id']}/status", json={"status": "active", "lifecycle_version": 1})
        assert response.status_code == 200
        assert not (await client.get("/api/v1/search/retrieve", params={"q": "KFD-611", "mode": "keyword"})).json()


async def test_document_series_prefers_current_revision_without_acl_fallback(document_db: AsyncConnection) -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as manager, AsyncClient(transport=transport, base_url="http://test") as reader:
        await login(manager, "manager")
        await login(reader, "reader")
        query = {"q": "KFD-611", "mode": "keyword"}
        reader_id = await document_db.scalar(text("SELECT id FROM users WHERE tenant_id = 1 AND username = 'reader'"))

        async def upload(version: str, date: str, classification: str = "public"):
            return await manager.post("/api/v1/documents", files={
                "file": (f"{version}.md", MARKDOWN.replace("常亮".encode(), version.encode()), "text/markdown"),
            }, data={"series_key": "kfd-611", "version": version, "effective_at": date, "classification": classification})

        async def publish(version: str, date: str, classification: str = "public") -> int:
            receipt = await upload(version, date, classification)
            assert receipt.status_code == 202, receipt.text
            doc = receipt.json()["document_id"]
            assert await process_next(app.state.engine)
            response = await manager.patch(f"/api/v1/documents/{doc}/status", json={"status": "active", "lifecycle_version": 1})
            assert response.status_code == 200, response.text
            return doc

        async def reader_hits() -> list[dict]:
            response = await reader.get("/api/v1/search/retrieve", params=query)
            assert response.status_code == 200, response.text
            return response.json()

        old = await publish("v1", "2024-01-01")
        old_ids = [hit["chunk_id"] for hit in await reader_hits()]
        assert old_ids
        current = await publish("v2", "2025-01-01")
        await publish("v3", (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat())
        assert (await upload("conflict", "2025-01-01")).status_code == 409
        assert (await upload("v2", "2025-01-01")).json()["duplicate"]
        assert (await upload("v2", "2025-02-01")).status_code == 409
        hits = await reader_hits()
        assert {hit["document_id"] for hit in hits} == {current}
        assert "v2" in hits[0]["content"] and "v1" not in hits[0]["content"]
        assert await visible_chunk_ids(app.state.engine, 1, reader_id, old_ids) == set()
        current_ids = {hit["chunk_id"] for hit in hits}
        assert await verified_evidence(app.state.engine, 1, reader_id, list(current_ids)) == (current_ids, [
            {"document_id": current, "version": "v2", "effective_at": "2025-01-01", "has_previous": True},
        ], {current: 0})
        rows = {row["id"]: row for row in (await manager.get("/api/v1/documents")).json()["items"]}
        assert rows[old]["superseded"] and not rows[current]["superseded"]
        private = await publish("v4", "2025-02-01", "confidential")
        assert not await reader_hits()
        assert not (await reader.get("/api/v1/documents")).json()["items"]
        assert (await manager.delete(f"/api/v1/documents/{private}?lifecycle_version=2")).status_code == 200
        assert {hit["document_id"] for hit in await reader_hits()} == {current}
