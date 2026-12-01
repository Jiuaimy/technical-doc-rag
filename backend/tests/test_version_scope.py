import asyncio

import pytest

from app.retrieval.version_scope import CURRENT_SCOPE, VersionScope, resolve_version_scope, version_scope
from app.retrieval.recall_cache import recall_key


def test_version_intent_and_conflicting_request_are_explicit():
    assert resolve_version_scope("KFD-742的V1版本电源灯？") == VersionScope("kfd-742", "v1")
    assert resolve_version_scope("KFD-742 电源灯？") == VersionScope()
    assert resolve_version_scope("KFD-742 当前版本电源灯？") == VersionScope("kfd-742")
    with pytest.raises(ValueError):
        resolve_version_scope("KFD-742 V1 电源灯？", "kfd-742", "V2")
    with pytest.raises(ValueError):
        resolve_version_scope("KFD-742 V1 和 V2 有何不同？")
    with pytest.raises(ValueError):
        resolve_version_scope("V1 电源灯？")


async def test_concurrent_versions_and_recall_cache_are_isolated():
    async def scoped(version):
        with version_scope(VersionScope("kfd-742", version)):
            await asyncio.sleep(0)
            assert CURRENT_SCOPE.get().version == version
            return recall_key(None, 1, 1, (1, None, 0), "电源灯？", None, 40, "bm25")

    first, second = await asyncio.gather(scoped("V1"), scoped("V2"))
    assert first != second
    assert CURRENT_SCOPE.get() == VersionScope()
