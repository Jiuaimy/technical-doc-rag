import asyncio
from hashlib import sha256
from pathlib import Path
from os import getenv

from sqlalchemy import text

from ..auth.session import LOCAL_USERNAME, PASSWORD_HASH
from ..db.session import create_database_engine
from .markdown import split_markdown
from .version_samples import VERSION_SAMPLES

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
DEMO_PASSWORD = "KnowForge-demo!2026"
LOCAL_PASSWORD = "123456"
ACCOUNTS = (
    (LOCAL_USERNAME, "dept_admin", "support"),
    ("support", "staff", "support"),
    ("hr", "hr", "hr"),
    ("support-admin", "dept_admin", "support"),
    ("platform-admin", "platform_admin", None),
    ("auditor", "auditor", None),
)


async def seed() -> None:
    engine = create_database_engine()
    try:
        if engine.url.host not in {"127.0.0.1", "localhost", "::1"} or engine.url.database != "knowforge_dev":
            raise SystemExit("请在本地 knowforge_dev 数据库中运行演示数据初始化。")
        manual = EXAMPLES / "ax100-troubleshooting.md"
        fingerprint = sha256(manual.read_bytes()).hexdigest()
        additions = EXAMPLES / "ax100-support-internal.md"
        _, sections = split_markdown(additions.read_text(encoding="utf-8"), additions.stem)
        async with engine.begin() as connection:
            tenant_id = (await connection.execute(text("SELECT id FROM tenants WHERE code = 'demo'"))).scalar_one()
            if getenv("KNOWFORGE_AGENT_EXTENSIONS") != "on":
                await connection.execute(text("""
                    UPDATE users SET username = :username, password_hash = :password
                    WHERE tenant_id = :tenant AND username = 'support-admin'
                        AND NOT EXISTS (SELECT 1 FROM users WHERE tenant_id = :tenant AND username = :username)
                """), {"tenant": tenant_id, "username": LOCAL_USERNAME,
                       "password": await asyncio.to_thread(PASSWORD_HASH.hash, LOCAL_PASSWORD)})
            user_params = []
            for username, role, dept in ACCOUNTS:
                if getenv("KNOWFORGE_AGENT_EXTENSIONS") != "on" and username != LOCAL_USERNAME:
                    continue
                existing_user = await connection.scalar(
                    text("SELECT id FROM users WHERE tenant_id = :tenant AND username = :username"),
                    {"tenant": tenant_id, "username": username},
                )
                if existing_user is None:
                    user_params.append({"tenant": tenant_id, "username": username, "role": role, "dept": dept,
                                        "password_hash": await asyncio.to_thread(PASSWORD_HASH.hash, LOCAL_PASSWORD if username == LOCAL_USERNAME else DEMO_PASSWORD)})
            if user_params:
                await connection.execute(text("""
                    INSERT INTO users (tenant_id, username, password_hash, role, dept_code)
                    VALUES (:tenant, :username, :password_hash, :role, :dept)
                    ON CONFLICT (tenant_id, username) DO NOTHING
                """), user_params)

            result = await connection.execute(text("""
                SELECT id, title, owner_dept FROM documents
                WHERE tenant_id = :tenant AND content_hash = :hash AND dedupe_scope = 'legacy' FOR UPDATE
            """), {"tenant": tenant_id, "hash": fingerprint})
            document = result.first()
            if document is None:
                raise SystemExit("请先导入 AX-100 示例手册。")
            if document.owner_dept is None:
                await connection.execute(text("UPDATE documents SET owner_dept = 'support' WHERE id = :id"), {"id": document.id})
                await connection.execute(
                    text("UPDATE chunks SET classification = 'public' WHERE document_id = :id AND ordinal BETWEEN 0 AND 3"),
                    {"id": document.id},
                )

            for ordinal, (section, level) in enumerate(zip(sections, ("internal", "confidential"), strict=True), 4):
                chunk_id = await connection.scalar(text("""
                    INSERT INTO chunks (document_id, ordinal, heading_path, content, classification)
                    VALUES (:document_id, :ordinal, :headings, :content, :level)
                    ON CONFLICT (document_id, ordinal) DO NOTHING RETURNING id
                """), {"document_id": document.id, "ordinal": ordinal,
                        "headings": [document.title, *section.heading_path], "content": section.content, "level": level})
                if chunk_id is not None and level == "confidential":
                    await connection.execute(text("""
                        INSERT INTO chunk_acl (chunk_id, subject_type, subject_id, effect)
                        SELECT :chunk_id, 'user', CAST(id AS text), 'allow' FROM users
                        WHERE tenant_id = :tenant_id AND username = :username
                    """), {"chunk_id": chunk_id, "tenant_id": tenant_id,
                           "username": "support-admin" if getenv("KNOWFORGE_AGENT_EXTENSIONS") == "on" else LOCAL_USERNAME})

            for sample in ("multihop/device-ownership.md", "multihop/team-processes.md",
                           "source-conflict/inventory-a.md", "source-conflict/inventory-b.md",
                           "source-conflict/entry-a.md", "source-conflict/entry-b.md", *VERSION_SAMPLES):
                source = EXAMPLES / sample
                raw = source.read_bytes()
                title, sections = split_markdown(raw.decode("utf-8"), source.stem)
                series, version, effective = VERSION_SAMPLES.get(sample, (None, None, None))
                demo_id = await connection.scalar(text("""
                    INSERT INTO documents (tenant_id, title, content_hash, dedupe_scope, owner_dept, initial_classification, source_name,
                        series_key, version, effective_at)
                    VALUES (:tenant, :title, :hash, :scope, 'support', 'public', :name, :series, :version, :effective)
                    ON CONFLICT (tenant_id, dedupe_scope, content_hash) DO NOTHING RETURNING id
                """), {"tenant": tenant_id, "title": title, "hash": sha256(raw).hexdigest(),
                        "scope": f"demo-{source.parent.name}", "name": source.name,
                        "series": series, "version": version, "effective": effective})
                if demo_id is not None:
                    await connection.execute(text("""
                        INSERT INTO chunks (document_id, ordinal, heading_path, content, classification)
                        VALUES (:id, :ordinal, :headings, :content, :classification)
                    """), [{"id": demo_id, "ordinal": ordinal, "headings": [title, *section.heading_path],
                             "content": section.content,
                             "classification": "internal" if "接口运维组返修流程" in section.heading_path else "public"}
                            for ordinal, section in enumerate(sections)])
    finally:
        await engine.dispose()
    print("已准备本地演示账号、售后手册、设备责任表、返修流程和盘点规范冲突样例。")


if __name__ == "__main__":
    asyncio.run(seed())
