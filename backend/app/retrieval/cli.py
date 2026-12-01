import argparse
import asyncio

from ..db.session import create_database_engine
from .keyword import search_chunks
from .vector import search_vectors


async def run_search(query: str, compare: bool) -> None:
    query_vector = None
    vector_rows = None
    if compare:
        from ..ingestion.embedder import embed_query

        query_vector = await asyncio.to_thread(embed_query, query)

    engine = create_database_engine()
    try:
        async with engine.connect() as connection:
            # Same local demo tenant as the ingestion CLI.
            rows = await search_chunks(connection, query, tenant_id=1)
            if query_vector is not None:
                vector_rows = await search_vectors(connection, query_vector, tenant_id=1)
    finally:
        await engine.dispose()

    if compare:
        print("关键词检索")
    if not rows:
        print("未找到达到关键词相似度阈值的正文块。")
    for rank, row in enumerate(rows, start=1):
        heading = " / ".join(row["heading_path"])
        print(f"{rank}. {heading} [文档 {row['document_id']} · 块 {row['ordinal']}]")
        print(f"   分数 {row['score']:.3f}（标题 {row['heading_score']:.3f}，正文 {row['body_score']:.3f}）")
        print(f"   {row['content']}\n")

    if vector_rows is not None:
        print("向量检索")
        if not vector_rows:
            print("当前租户没有可搜索的块向量。")
        for rank, row in enumerate(vector_rows, start=1):
            heading = " / ".join(row["heading_path"])
            print(f"{rank}. {heading} [文档 {row['document_id']} · 块 {row['ordinal']}]")
            print(f"   余弦相似度 {row['score']:.3f}\n   {row['content']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="检索演示租户的正文块")
    parser.add_argument("query")
    parser.add_argument("--compare", action="store_true", help="同时展示向量检索结果")
    args = parser.parse_args()
    query = args.query.strip()
    if not query:
        parser.error("请输入检索内容")
    asyncio.run(run_search(query, args.compare))


if __name__ == "__main__":
    main()
