import argparse
import asyncio
from hashlib import sha256
from pathlib import Path

from sqlalchemy import text

from ..db.session import create_database_engine
from .markdown import Section, split_markdown


async def ingest(title: str, content_hash: str, sections: list[Section]) -> None:
    engine = create_database_engine()
    try:
        async with engine.begin() as connection:
            # The local CLI uses the demo tenant until authentication supplies tenant_id.
            document = {"tenant_id": 1, "title": title, "content_hash": content_hash}
            document_id = await connection.scalar(
                text("""
                    INSERT INTO documents (tenant_id, title, content_hash)
                    VALUES (:tenant_id, :title, :content_hash)
                    ON CONFLICT (tenant_id, dedupe_scope, content_hash) DO NOTHING
                    RETURNING id
                """),
                document,
            )
            created = document_id is not None
            if created:
                await connection.execute(
                    text("""
                        INSERT INTO chunks (document_id, ordinal, heading_path, content)
                        VALUES (:document_id, :ordinal, :heading_path, :content)
                    """),
                    [
                        {
                            "document_id": document_id,
                            "ordinal": ordinal,
                            "heading_path": section.heading_path,
                            "content": section.content,
                        }
                        for ordinal, section in enumerate(sections)
                    ],
                )

            result = await connection.execute(
                text("""
                    SELECT d.id, d.title, c.ordinal, c.heading_path, c.content
                    FROM documents AS d JOIN chunks AS c ON c.document_id = d.id
                    WHERE d.tenant_id = :tenant_id AND d.content_hash = :content_hash AND d.dedupe_scope = 'legacy'
                    ORDER BY c.ordinal
                """),
                document,
            )
            rows = result.all()
    finally:
        await engine.dispose()

    status = "导入完成" if created else "已存在，复用已有记录"
    print(f"{status} | 文档 {rows[0].id} | {rows[0].title} | {len(rows)} 个块")
    for row in rows:
        print(f"\n[{row.ordinal}] {' / '.join(row.heading_path)}\n{row.content}")


def main() -> None:
    parser = argparse.ArgumentParser(description="导入一份 UTF-8 Markdown 文档")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.path.suffix.lower() != ".md":
        parser.error("文件扩展名必须为 .md")
    try:
        raw = args.path.read_bytes()
        title, sections = split_markdown(raw.decode("utf-8-sig"), args.path.stem)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    asyncio.run(ingest(title, sha256(raw).hexdigest(), sections))


if __name__ == "__main__":
    main()
