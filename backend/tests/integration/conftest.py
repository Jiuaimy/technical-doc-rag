from collections.abc import AsyncIterator
from os import getenv
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine


@pytest.fixture
async def db_connection() -> AsyncIterator[AsyncConnection]:
    engine = create_async_engine(
        getenv("KNOWFORGE_TEST_DATABASE_URL", "postgresql+asyncpg://smoke:smoke@127.0.0.1:15432/knowforge_smoke"),
        connect_args={"timeout": 5},
    )
    try:
        async with engine.connect() as connection:
            await connection.begin()
            yield connection
    finally:
        await engine.dispose()


@pytest.fixture
async def migrated_db(db_connection: AsyncConnection) -> AsyncConnection:
    config = Config(Path(__file__).resolve().parents[3] / "alembic.ini")

    def migrate(connection: Connection) -> None:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    await db_connection.run_sync(migrate)
    return db_connection
