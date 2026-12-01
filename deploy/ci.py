import argparse
import os
import shutil
import socket
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import httpx

from backend.app.evals.ci_models import DEFAULT_MODEL_DIR, EMBED_DIR, ROOT, prepare_models


def command(*args, env=None, capture_output=False):
    return subprocess.run(args, cwd=ROOT, env=env, check=True, capture_output=capture_output, text=True)


@contextmanager
def services(output: Path, *names):
    project = f"knowforge-ci-{uuid4().hex[:12]}"
    compose = ("docker", "compose", "-p", project, "-f", "deploy/compose.ci.yml")
    try:
        command(*compose, "up", "-d", "--wait", "--wait-timeout", "90", *names)
        yield compose
    except BaseException:
        with (output / "ci-services.log").open("w", encoding="utf-8") as log:
            subprocess.run((*compose, "logs", "--no-color"), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        raise
    finally:
        active_error = sys.exc_info()[0] is not None
        removed = subprocess.run((*compose, "down", "--volumes", "--remove-orphans"), cwd=ROOT, check=False)
        if removed.returncode and not active_error:
            raise subprocess.CalledProcessError(removed.returncode, removed.args)


def bound_port(compose, name: str, target: int) -> int:
    binding = command(*compose, "port", name, str(target), capture_output=True).stdout.strip()
    host, separator, port = binding.rpartition(":")
    if separator != ":" or host != "127.0.0.1" or not port.isdigit():
        raise ValueError(f"服务 {name} 需要独立的回环端口。")
    return int(port)


def wait_for_health(url: str, *, timeout: float, process=None) -> None:
    deadline = monotonic() + timeout
    with httpx.Client(timeout=2, trust_env=False) as client:
        while monotonic() < deadline:
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"API 进程提前退出，退出码 {process.returncode}。")
            try:
                response = client.get(f"{url}/health")
                if response.is_success and response.json().get("status") == "ok":
                    return
            except (httpx.HTTPError, ValueError):
                pass
            sleep(0.5)
    raise TimeoutError(f"服务未在 {timeout:g} 秒内就绪：{url}")


def fixture_env(compose) -> dict[str, str]:
    db = bound_port(compose, "db", 5432)
    url = f"postgresql+asyncpg://knowforge:knowforge_ci@127.0.0.1:{db}/knowforge_dev"
    env = {key: value for key, value in os.environ.items() if not key.startswith("KNOWFORGE_")}
    return {**env, "KNOWFORGE_DATABASE_URL": url, "KNOWFORGE_TEST_DATABASE_URL": url,
            "KNOWFORGE_EMBED_MODEL_DIR": str(EMBED_DIR), "KNOWFORGE_RERANK_MODEL_DIR": str(DEFAULT_MODEL_DIR), "PYTHONUTF8": "1"}


def components(output: Path) -> None:
    with services(output, "db", "redis") as compose:
        env = fixture_env(compose)
        redis = bound_port(compose, "redis", 6379)
        env["KNOWFORGE_TEST_REDIS_URL"] = f"redis://127.0.0.1:{redis}/1"
        command(sys.executable, "-m", "pytest", "-q", f"--junitxml={output / 'ci-tests.xml'}", env=env)
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm is None:
        raise RuntimeError("未找到 Node.js 的 npm。")
    command(npm, "--prefix", "frontend", "ci")
    command(npm, "--prefix", "frontend", "run", "build")


def contract(output: Path, top_k: int, baseline: Path | None) -> None:
    with services(output, "db", "llm") as compose:
        env = fixture_env(compose)
        model_base = f"http://127.0.0.1:{bound_port(compose, 'llm', 8080)}"
        env["KNOWFORGE_LLM_BASE_URL"] = f"{model_base}/v1"
        log_path = output / "ci-api.log"
        wait_for_health(model_base, timeout=90)
        command(sys.executable, "-m", "alembic", "upgrade", "head", env=env)
        command(sys.executable, "-m", "backend.app.ingestion.cli", "examples/ax100-troubleshooting.md", env=env)
        command(sys.executable, "-m", "backend.app.ingestion.seed_demo", env=env)
        command(sys.executable, "-m", "backend.app.ingestion.index_embeddings", env=env)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        api_url = f"http://127.0.0.1:{port}"
        with log_path.open("w", encoding="utf-8") as log:
            server = subprocess.Popen((sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1",
                                       "--port", str(port), "--no-access-log"), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_for_health(api_url, timeout=30, process=server)
                options = ("--baseline", str(baseline.resolve())) if baseline else ()
                command(sys.executable, "-m", "backend.app.evals.contract_suite", "--url", api_url, "--top-k", str(top_k),
                        "--rag-only", "--output", str(output / "ci-contract.json"), *options, env=env)
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description="在隔离的本地服务上运行 KnowForge CI 检查")
    parser.add_argument("mode", choices=("components", "contract"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / ".corpus" / "ci")
    parser.add_argument("--top-k", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        prepare_models(contract=args.mode == "contract")
        if args.mode == "components":
            components(output)
        else:
            contract(output, args.top_k, args.baseline)
    except subprocess.CalledProcessError as error:
        print(f"CI 命令退出码：{error.returncode}", file=sys.stderr)
        raise SystemExit(error.returncode)


if __name__ == "__main__":
    main()
