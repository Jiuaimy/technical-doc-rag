import os

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine


def create_database_engine(*, for_execution_locks: bool = False) -> AsyncEngine:
    url = os.getenv(
        "KNOWFORGE_DATABASE_URL",
        "postgresql+asyncpg://knowforge:knowforge_dev@127.0.0.1:25432/knowforge_dev",
    )
    if for_execution_locks:
        return create_async_engine(url, connect_args={"timeout": 5}, pool_pre_ping=True, pool_size=4, max_overflow=4, pool_timeout=2)
    return create_async_engine(url, connect_args={"timeout": 5}, pool_pre_ping=True)
