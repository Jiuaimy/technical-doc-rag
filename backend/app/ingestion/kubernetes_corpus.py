import argparse
import asyncio
import re
import subprocess
from hashlib import sha256
from json import dumps
from pathlib import Path
from time import monotonic
from urllib.parse import quote

import yaml
from sqlalchemy import text

from ..auth.session import PASSWORD_HASH, Principal
from ..db.session import create_database_engine
from .seed_demo import DEMO_PASSWORD
from .uploads import MAX_FILE_BYTES, Upload, enqueue_uploads

ORIGIN = "https://github.com/kubernetes/website.git"
REVISION = "06fb965bdd1b625352ed3d6af501b5fec1b425d4"
CONTENT = Path("content/zh-cn/docs")
DEFAULT_CHECKOUT = Path(__file__).resolve().parents[3] / ".corpus" / "kubernetes-website"
SOURCE_SCOPE = ("concepts", "tasks")
FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
COMMENTS = re.compile(r"<!--.*?-->", re.DOTALL)
SHORTCODE = re.compile(r"\{\{[<%]\s*(.*?)\s*[>%]\}\}", re.DOTALL)


def git(checkout: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(checkout), *args], check=True, capture_output=True, text=True).stdout.strip()


def preserve_glossary(match: re.Match) -> str:
    shortcode = match.group(1)
    if shortcode.startswith("glossary_tooltip "):
        for attribute in ("text", "term_id"):
            value = re.search(rf'\b{attribute}="([^"]+)"', shortcode)
            if value:
                return value.group(1)
    return ""


def load_uploads(checkout: Path, limit: int) -> tuple[list[Upload], list[dict]]:
    if git(checkout, "rev-parse", "HEAD") != REVISION:
        raise SystemExit(f"请将 Kubernetes 文档库检出到已记录的提交 {REVISION}。")
    paths = []
    for folder in SOURCE_SCOPE:
        paths.extend(sorted((checkout / CONTENT / folder).rglob("*.md")))
    tracked = set(git(checkout, "ls-tree", "-r", "--name-only", "HEAD", CONTENT.as_posix()).splitlines())
    uploads: list[Upload] = []
    records = []
    seen: set[str] = set()
    for path in paths:
        relative_path = path.relative_to(checkout).as_posix()
        if relative_path not in tracked:
            continue
        # Read the pinned Git blob, so local edits cannot change a pinned corpus run.
        blob = subprocess.run(["git", "-C", str(checkout), "show", f"HEAD:{relative_path}"], check=True, capture_output=True).stdout
        source = blob.decode("utf-8-sig").replace("\r\n", "\n")
        match = FRONT_MATTER.match(source)
        if not match:
            continue
        try:
            metadata = yaml.safe_load(match.group(1))
        except yaml.YAMLError:
            continue
        if not isinstance(metadata, dict) or metadata.get("draft") or not isinstance(metadata.get("title"), str):
            continue
        title = " ".join(metadata["title"].split())
        body = SHORTCODE.sub(preserve_glossary, COMMENTS.sub("", source[match.end():])).strip()
        description = metadata.get("description")
        if isinstance(description, str) and description.strip() and description.strip() not in body:
            body = f"{description.strip()}\n\n{body}".strip()
        if not title or len(body) < 100:
            continue
        content = f"# {title}\n\n{body}\n".encode()
        fingerprint = sha256(content).hexdigest()
        if fingerprint in seen or len(content) > MAX_FILE_BYTES:
            continue
        seen.add(fingerprint)
        url = f"https://github.com/kubernetes/website/blob/{REVISION}/{quote(relative_path)}"
        # Legacy listings use source_name for display, while source_uri preserves the complete path.
        filename = f"{path.parent.name}.md" if path.name == "_index.md" else path.name
        uploads.append(Upload(filename, content, "public", REVISION[:12], None, None, "manual", url))
        records.append({"path": relative_path, "source_uri": url, "source_sha256": sha256(blob).hexdigest(), "ingested_sha256": fingerprint})
        if len(uploads) == limit:
            return uploads, records
    raise SystemExit(f"选中 {len(uploads)} 篇可摄取文档，少于要求的 {limit} 篇。检查稀疏检出目录。")


async def seed_corpus_identity(engine) -> Principal:
    password_hash = await asyncio.to_thread(PASSWORD_HASH.hash, DEMO_PASSWORD)
    async with engine.begin() as connection:
        tenant_id = await connection.scalar(text("""
            INSERT INTO tenants (name, code) VALUES ('公开技术文档', 'corpus')
            ON CONFLICT (code) DO UPDATE SET code = excluded.code RETURNING id
        """))
        await connection.execute(text("""
            INSERT INTO users (tenant_id, username, password_hash, role, dept_code)
            VALUES (:tenant, 'corpus-admin', :hash, 'dept_admin', 'docs'), (:tenant, 'corpus-reader', :hash, 'staff', 'docs')
            ON CONFLICT (tenant_id, username) DO NOTHING
        """), {"tenant": tenant_id, "hash": password_hash})
        admin_id = await connection.scalar(text("SELECT id FROM users WHERE tenant_id = :tenant AND username = 'corpus-admin'"), {"tenant": tenant_id})
    return Principal(id=admin_id, tenant_id=tenant_id, tenant_code="corpus", username="corpus-admin", role="dept_admin", dept_code="docs")


async def import_corpus(uploads: list[Upload], timeout: int) -> list[int]:
    engine = create_database_engine()
    try:
        if engine.url.host not in {"127.0.0.1", "localhost", "::1"} or engine.url.database != "knowforge_dev":
            raise SystemExit("公开样例导入需指向本地 knowforge_dev 数据库。")
        user = await seed_corpus_identity(engine)
        receipt_ids = []
        for batch in range(0, len(uploads), 5):
            receipts = await enqueue_uploads(engine, user, uploads[batch:batch + 5])
            receipt_ids.extend(receipt["document_id"] for receipt in receipts)
        print(f"排队完成：{len(receipt_ids)} 篇候选文档，租户 corpus。", flush=True)

        deadline = monotonic() + timeout
        previous = None
        while monotonic() < deadline:
            async with engine.connect() as connection:
                result = await connection.execute(text("""
                    SELECT j.status, j.error_code, d.id, d.source_uri FROM ingest_jobs AS j
                    JOIN documents AS d ON d.id = j.document_id
                    WHERE d.tenant_id = :tenant AND d.id = ANY(:ids)
                """), {"tenant": user.tenant_id, "ids": receipt_ids})
                rows = result.mappings().all()
            ready = sum(row["status"] == "ready" for row in rows)
            failed = [dict(row) for row in rows if row["status"] == "failed"]
            progress = (ready, len(failed))
            if progress != previous and (ready % 10 == 0 or ready == len(receipt_ids) or failed or previous is None):
                print(f"索引就绪 {ready}/{len(receipt_ids)}，失败 {len(failed)}。", flush=True)
                previous = progress
            if ready + len(failed) == len(receipt_ids):
                if failed:
                    raise SystemExit(dumps(failed, ensure_ascii=False))
                async with engine.begin() as connection:
                    await connection.execute(text("""
                        UPDATE documents SET status = 'active', lifecycle_version = lifecycle_version + 1
                        WHERE tenant_id = :tenant AND id = ANY(:ids) AND status = 'draft'
                    """), {"tenant": user.tenant_id, "ids": receipt_ids})
                return receipt_ids
            await asyncio.sleep(2)
        raise SystemExit("等待索引超时。已入队的文档任务会保留，可按相同命令继续核对。")
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="导入固定提交版本的 Kubernetes 中文公开文档")
    parser.add_argument("--checkout", type=Path, default=DEFAULT_CHECKOUT)
    parser.add_argument("--limit", type=int, default=200, choices=range(1, 201), metavar="1..200")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("等待时间必须大于 0 秒。")
    uploads, records = load_uploads(args.checkout, args.limit)
    ids = asyncio.run(import_corpus(uploads, args.timeout))
    manifest = args.checkout.parent / "kubernetes-import-manifest.json"
    manifest.write_text(dumps({"origin": ORIGIN, "revision": REVISION, "license": "CC BY 4.0", "documents": [
        {**record, "document_id": document_id} for record, document_id in zip(records, ids, strict=True)
    ]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成 {len(ids)} 篇。来源清单：{manifest}")


if __name__ == "__main__":
    main()
