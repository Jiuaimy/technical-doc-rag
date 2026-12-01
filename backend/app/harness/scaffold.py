from hashlib import sha256
from json import dumps

from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine


FORMAT_REPAIR = "\n上次输出格式无效。只输出符合指定 JSON Schema 的对象。"


def prompt_definition(system: str, schema: type[BaseModel]) -> str:
    return dumps(
        {"system": system, "format_repair_suffix": FORMAT_REPAIR,
         "schema_name": schema.__name__, "response_schema": schema.model_json_schema()},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )


def prompt_digest(definition: str) -> str:
    return sha256(definition.encode("utf-8")).hexdigest()


async def register_prompts(engine: AsyncEngine, *prompts: tuple[str, str, type[BaseModel]]) -> None:
    async with engine.begin() as connection:
        for version, system, schema in sorted(prompts, key=lambda prompt: prompt[0]):
            definition = prompt_definition(system, schema)
            digest = prompt_digest(definition)
            await connection.execute(text("""
                INSERT INTO prompt_versions (version, definition, sha256)
                VALUES (:version, CAST(:definition AS jsonb), :digest)
                ON CONFLICT (version) DO NOTHING
            """), {"version": version, "definition": definition, "digest": digest})
            matches = await connection.scalar(text("""
                SELECT sha256 = :digest AND definition = CAST(:definition AS jsonb)
                FROM prompt_versions WHERE version = :version
            """), {"version": version, "definition": definition, "digest": digest})
            if not matches:
                raise RuntimeError(f"Prompt version {version} already has a different definition. Use a new version.")
