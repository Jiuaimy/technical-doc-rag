from os import getenv
from uuid import uuid4

import pytest
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from app.db.session import create_database_engine

pytestmark = pytest.mark.integration


async def test_postgres_vector_distance(db_connection: AsyncConnection) -> None:
    await db_connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    distance = await db_connection.scalar(text("SELECT '[0,0]'::vector <-> '[3,4]'::vector"))
    assert distance == 5.0


async def test_redis_round_trip() -> None:
    async with Redis.from_url(
        getenv("KNOWFORGE_TEST_REDIS_URL", "redis://127.0.0.1:16379/1"),
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    ) as client:
        key = f"knowforge:smoke:{uuid4()}"
        await client.set(key, "ok", ex=30)
        assert await client.get(key) == "ok"


@pytest.mark.parametrize("execution_locks", [False, True])
async def test_postgres_pool_recovers_when_idle_connection_closes(db_connection, monkeypatch, execution_locks):
    monkeypatch.setenv("KNOWFORGE_DATABASE_URL", db_connection.engine.url.render_as_string(hide_password=False))
    engine = create_database_engine(for_execution_locks=execution_locks)
    try:
        async with engine.connect() as connection:
            old_pid = await connection.scalar(text("SELECT pg_backend_pid()"))
        assert await db_connection.scalar(text("SELECT pg_terminate_backend(:pid, 3000)"), {"pid": old_pid})
        async with engine.connect() as connection:
            assert await connection.scalar(text("SELECT pg_backend_pid()")) != old_pid
    finally:
        await engine.dispose()
