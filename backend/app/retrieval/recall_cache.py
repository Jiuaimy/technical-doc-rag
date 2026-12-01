from collections import OrderedDict
from datetime import date
from hashlib import blake2b
from time import monotonic
from typing import Any

from anyio.lowlevel import RunVar
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from .hybrid import LexicalMode
from .version_scope import CURRENT_SCOPE

CACHE_TTL = 600
CACHE_LIMIT = 128
Stamp = tuple[int, date, int]
Channels = tuple[list[dict[str, Any]], list[dict[str, Any]]]
Key = tuple[AsyncEngine, int, int, Stamp, bytes, str | None, int, LexicalMode]
CACHE: RunVar[OrderedDict[Key, tuple[float, Channels]]] = RunVar("knowforge_recall_cache")


async def recall_stamp(connection: AsyncConnection, tenant_id: int) -> Stamp:
    row = (await connection.execute(text("""
        SELECT coalesce((SELECT revision FROM recall_revisions WHERE tenant_id = :tenant), 0) AS revision,
               CAST(statement_timestamp() AT TIME ZONE 'UTC' AS date) AS utc_day,
               (SELECT count(*) FROM chunk_acl AS a JOIN chunks AS c ON c.id = a.chunk_id
                JOIN documents AS d ON d.id = c.document_id
                WHERE d.tenant_id = :tenant AND a.expires_at <= statement_timestamp()) AS expired_acl
    """), {"tenant": tenant_id})).one()
    return row.revision, row.utc_day, row.expired_acl


def recall_key(
    engine: AsyncEngine, tenant_id: int, user_id: int, stamp: Stamp, query: str, classification: str | None, depth: int, lexical: LexicalMode,
) -> Key:
    scope = CURRENT_SCOPE.get()
    scoped_query = repr((query, scope.series, scope.version)).encode()
    return engine, tenant_id, user_id, stamp, blake2b(scoped_query, digest_size=32).digest(), classification, depth, lexical


def get_channels(key: Key) -> Channels | None:
    cache = CACHE.get(None)
    if cache is None:
        return None
    entry = cache.pop(key, None)
    if entry is None or entry[0] <= monotonic():
        return None
    cache[key] = entry
    return entry[1]


def cache_channels(key: Key, channels: Channels) -> None:
    cache = CACHE.get(None)
    if cache is None:
        cache = OrderedDict()
        CACHE.set(cache)
    cache[key] = (monotonic() + CACHE_TTL, channels)
    cache.move_to_end(key)
    if len(cache) > CACHE_LIMIT:
        cache.popitem(last=False)
