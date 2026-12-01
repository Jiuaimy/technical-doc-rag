import argparse
import asyncio
from getpass import getpass
from json import loads

import httpx


async def ask(url: str, tenant: str, username: str, password: str, question: str) -> None:
    async with httpx.AsyncClient(base_url=url, timeout=httpx.Timeout(75, connect=5), trust_env=False) as client:
        login = await client.post("/api/v1/auth/login", json={"tenant": tenant, "username": username, "password": password})
        if login.status_code != 200:
            raise SystemExit("登录失败，请检查企业代码、账号和密码。")
        try:
            async with client.stream("POST", "/api/v1/chat/completions", json={"question": question}) as response:
                response.raise_for_status()
                event_type = ""
                async for line in response.aiter_lines():
                    if line.startswith("event: "):
                        event_type = line[7:]
                    elif line.startswith("data: ") and event_type in {"answer_done", "run_error"}:
                        result = loads(line[6:])
                        if event_type == "run_error":
                            raise SystemExit(result["message"])
                        print(result["answer"] or result["refusal"]["user_message"])
                        for citation in result["citations"]:
                            label = " / ".join(citation["heading_path"])
                            location = f" · 第 {citation['page']} 页" if citation.get("page") else ""
                            print(f"[{citation['cmark']}] {label}{location} · 文档 {citation['document_id']} · 块 {citation['ordinal']}")
                            if citation.get("source_uri"):
                                print(citation["source_uri"])
                        print(f"回放：{url.rstrip('/')}/api/v1/agent-runs/{result['run_id']}/trace")
                        return
            raise SystemExit("问答流已断开，请重试。")
        finally:
            try:
                await client.post("/api/v1/auth/logout")
            except httpx.HTTPError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="通过本地 KnowForge 问答并查看引用")
    parser.add_argument("question")
    parser.add_argument("--tenant", default="demo")
    parser.add_argument("--username", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    try:
        asyncio.run(ask(args.url, args.tenant, args.username, getpass("密码："), args.question))
    except httpx.HTTPError as error:
        raise SystemExit("无法完成问答，请检查本地 API 服务。") from error


if __name__ == "__main__":
    main()
