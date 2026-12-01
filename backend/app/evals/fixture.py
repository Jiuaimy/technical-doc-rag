from asyncio import to_thread
from dataclasses import dataclass
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..auth.session import PASSWORD_HASH
from ..ingestion.markdown import split_markdown
from ..ingestion.seed_demo import DEMO_PASSWORD

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "examples"


@dataclass(frozen=True)
class Fixture:
    tenant: str
    tenant_id: int
    digest: str
    user_ids: dict[str, int]
    chunks: dict[int, dict]


def fixture_sections():
    files = ("ax100-troubleshooting.md", "ax100-support-internal.md", "multihop/device-ownership.md", "multihop/team-processes.md",
             "versions/kfd-742-v1.md", "versions/kfd-742-v2.md", "versions/kfd-742-v3.md")
    for index, name in enumerate(files):
        raw = (EXAMPLES / name).read_bytes()
        title, sections = split_markdown(raw.decode("utf-8"), Path(name).stem)
        chunks = []
        for ordinal, section in enumerate(sections):
            level = "public"
            if name == "ax100-support-internal.md":
                level = "internal" if ordinal == 0 else "confidential"
            if "接口运维组返修流程" in section.heading_path:
                level = "internal"
            headings = section.heading_path
            if name == "ax100-support-internal.md":
                headings = ["AX-100 网关现场排障手册", *headings]
            chunks.append({"ordinal": ordinal, "heading_path": headings, "content": section.content,
                           "classification": level})
        version = f"V{index - 3}" if index >= 4 else None
        effective = (date(2024, 1, 1), date(2025, 1, 1), date(2099, 1, 1))[index - 4] if version else None
        yield {"title": title, "hash": sha256(raw).hexdigest(), "name": name, "version": version, "effective": effective,
               "series_key": "kfd-742" if version else None}, chunks


def public_anchor(anchor: str) -> tuple[dict, dict] | None:
    today = datetime.now(timezone.utc).date()
    sources = list(fixture_sections())
    current = {}
    for source, _ in sources:
        series, effective = source["series_key"], source["effective"]
        if series and effective <= today and (series not in current or effective > current[series]):
            current[series] = effective
    matches = [(source, chunk) for source, chunks in sources for chunk in chunks if anchor in chunk["content"]]
    if len(matches) != 1:
        return None
    source, chunk = matches[0]
    if chunk["classification"] != "public" or (source["series_key"] and current.get(source["series_key"]) != source["effective"]):
        return None
    return source, chunk


def valid_public_anchor(anchor: str) -> bool:
    return public_anchor(anchor) is not None


async def prepare_fixture(engine: AsyncEngine) -> Fixture:
    from ..ingestion.embedder import MODEL_NAME, embed_passages
    if engine.url.host not in {"127.0.0.1", "localhost", "::1"} or engine.url.database != "knowforge_dev":
        raise ValueError("评测数据只允许写入本地 knowforge_dev 数据库。")
    sources = list(fixture_sections())
    digest = sha256(repr((MODEL_NAME, sources)).encode("utf-8")).hexdigest()
    tenant = f"eval-{digest[:12]}"
    password = await to_thread(PASSWORD_HASH.hash, DEMO_PASSWORD)
    async with engine.begin() as connection:
        tenant_id = await connection.scalar(text("""
            INSERT INTO tenants (name, code) VALUES ('KnowForge 固定评测语料', :code)
            ON CONFLICT (code) DO UPDATE SET code = excluded.code RETURNING id
        """), {"code": tenant})
        await connection.execute(text("""
            INSERT INTO users (tenant_id, username, password_hash, role, dept_code)
                VALUES (:tenant, 'staff', :password, 'staff', 'support'), (:tenant, 'hr', :password, 'hr', 'hr')
                ON CONFLICT (tenant_id, username) DO NOTHING
        """), {"tenant": tenant_id, "password": password})
        for source, chunks in sources:
            doc = await connection.scalar(text("""
                INSERT INTO documents (tenant_id, title, content_hash, dedupe_scope, owner_dept, source_name,
                    version, effective_at, series_key, initial_classification, source_type)
                VALUES (:tenant, :title, :hash, 'fixed-evaluation', 'support', :name, :version, :effective, :series_key, 'public', 'manual')
                ON CONFLICT (tenant_id, dedupe_scope, content_hash) DO NOTHING RETURNING id
            """), {"tenant": tenant_id, **source})
            if doc is None:
                continue
            passages = [" / ".join([*chunk["heading_path"], chunk["content"]]) for chunk in chunks]
            embeddings = await to_thread(embed_passages, passages)
            await connection.execute(text("""
                INSERT INTO chunks (document_id, ordinal, heading_path, content, classification, embedding)
                VALUES (:doc, :ordinal, :heading_path, :content, :classification, CAST(:embedding AS vector))
            """), [{**chunk, "doc": doc, "embedding": embedding} for chunk, embedding in zip(chunks, embeddings, strict=True)])
        users = dict((await connection.execute(text("SELECT username, id FROM users WHERE tenant_id = :tenant"), {"tenant": tenant_id})).all())
        rows = (await connection.execute(text("""
            SELECT c.id, c.document_id, c.ordinal, c.content, c.heading_path, c.classification, d.source_name,
                CAST(c.embedding AS text) AS embedding, d.version
            FROM chunks AS c JOIN documents AS d ON d.id = c.document_id
            WHERE d.tenant_id = :tenant ORDER BY d.source_name, c.ordinal
        """), {"tenant": tenant_id})).mappings().all()
        expected = [(source["name"], source["version"], chunk["ordinal"], chunk["content"], chunk["heading_path"], chunk["classification"])
                    for source, chunks in sources for chunk in chunks]
        fields = ("source_name", "version", "ordinal", "content", "heading_path", "classification")
        if sorted(expected) != [tuple(row[key] for key in fields) for row in rows] or not all(row["embedding"] for row in rows):
            raise ValueError("固定评测语料的数据库快照与文件不一致。")
        return Fixture(tenant, tenant_id, digest, users, {row["id"]: dict(row) for row in rows})
