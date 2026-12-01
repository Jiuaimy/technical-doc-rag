from hashlib import file_digest
from pathlib import Path

from huggingface_hub import hf_hub_download

from ..retrieval.reranker import DEFAULT_MODEL_DIR, MODEL_FILE, RERANK_MODEL, REVISION, verified_model

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / ".models" / "ci"
EMBED_DIR = MODEL_DIR / "embedding"
LLM_DIR = MODEL_DIR / "llm"
EMBED_REPO = "Qdrant/bge-small-zh-v1.5"
EMBED_REVISION = "46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59"
EMBED_FILES = ("config.json", "model_optimized.onnx", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt")
EMBED_HASH = "1294ea4b6331115a353d81f96b85e8c8d7fdcc284453d5b2fab5b016230aad38"
LLM_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
LLM_REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
LLM_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
LLM_HASH = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"


def fetch(repo: str, revision: str, directory: Path, files: tuple[str, ...]) -> None:
    for filename in files:
        if not (directory / filename).is_file():
            hf_hub_download(repo, filename=filename, revision=revision, local_dir=directory)


def verify_hash(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"模型文件哈希不符：{path}")


def prepare_models(*, contract: bool) -> None:
    fetch(EMBED_REPO, EMBED_REVISION, EMBED_DIR, EMBED_FILES)
    verify_hash(EMBED_DIR / "model_optimized.onnx", EMBED_HASH)
    fetch(RERANK_MODEL, REVISION, DEFAULT_MODEL_DIR, (MODEL_FILE, "tokenizer.json"))
    verified_model(DEFAULT_MODEL_DIR)
    if contract:
        fetch(LLM_REPO, LLM_REVISION, LLM_DIR, (LLM_FILE,))
        verify_hash(LLM_DIR / LLM_FILE, LLM_HASH)
