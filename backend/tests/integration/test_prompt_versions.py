from contextlib import asynccontextmanager

import pytest
from sqlalchemy import text

from app.harness.scaffold import register_prompts
from app.llm.gateway import EvidenceSelection, PROMPT_VERSION, SYSTEM_PROMPT

pytestmark = pytest.mark.integration


async def test_prompt_registration_keeps_published_version_immutable(migrated_db):
    class Transaction:
        @asynccontextmanager
        async def begin(self):
            async with migrated_db.begin_nested():
                yield migrated_db

    engine = Transaction()
    version = f"fixture-{PROMPT_VERSION}"
    spec = (version, SYSTEM_PROMPT, EvidenceSelection)
    await register_prompts(engine, spec)
    await register_prompts(engine, spec)
    with pytest.raises(RuntimeError, match="Use a new version"):
        await register_prompts(engine, (version, "changed", EvidenceSelection))
    stored = (await migrated_db.execute(text("""
        SELECT definition, sha256 FROM prompt_versions WHERE version = :version
    """), {"version": version})).one()
    assert stored.definition["system"] == SYSTEM_PROMPT
    assert stored.definition["response_schema"] == EvidenceSelection.model_json_schema()
    assert len(stored.sha256) == 64
