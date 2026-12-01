import os
from functools import lru_cache

from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
PASSAGE_BATCH_SIZE = 16


@lru_cache(maxsize=1)
def load_model() -> TextEmbedding:
    model_dir = os.getenv("KNOWFORGE_EMBED_MODEL_DIR")
    return TextEmbedding(
        model_name=MODEL_NAME,
        specific_model_path=model_dir,
        local_files_only=bool(model_dir),
        threads=2,
    )


def embed_passages(passages: list[str]) -> list[str]:
    vectors = load_model().passage_embed(passages, batch_size=PASSAGE_BATCH_SIZE)
    return [str(vector.tolist()) for vector in vectors]


def embed_query(query: str) -> str:
    vector = next(load_model().embed([BGE_QUERY_PREFIX + query]))
    return str(vector.tolist())
