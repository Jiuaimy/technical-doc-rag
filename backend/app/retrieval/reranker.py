import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from hashlib import blake2b, file_digest
from secrets import token_bytes
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any

import numpy as np
import onnxruntime as ort
from anyio import CapacityLimiter, WouldBlock, fail_after
from anyio.lowlevel import RunVar
from anyio.to_thread import run_sync
from tokenizers import Tokenizer

RERANK_MODEL = "Xenova/bge-reranker-base"
REVISION = "cbd4c47f870c4bb77534e06b8853de9c6e958b82"
MODEL_FILE = "onnx/model_quantized.onnx"
MODEL_SHA256 = "dd98f3e67837d23210a6b7550c08cced4f61845b940ac45be3565840a10f3244"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[3] / ".models" / "bge-reranker-base-int8"
MODEL_LOCK = Lock()
ASYNC_SLOT: RunVar[CapacityLimiter] = RunVar("knowforge_reranker_slot")
SCORE_CACHE: RunVar[OrderedDict[bytes, tuple[float, tuple[float, ...]]]] = RunVar("knowforge_reranker_cache")
CACHE_SECRET = token_bytes(32)
CACHE_TTL = 120
CACHE_LIMIT = 256


class RerankerUnavailable(RuntimeError):
    pass


class RerankerBusy(RerankerUnavailable):
    pass


def model_dir() -> Path:
    return Path(os.getenv("KNOWFORGE_RERANK_MODEL_DIR", DEFAULT_MODEL_DIR))


def verified_model(path: Path) -> Path:
    model = path / MODEL_FILE
    try:
        with model.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
                raise RerankerUnavailable("reranker checksum mismatch")
    except OSError as error:
        raise RerankerUnavailable("reranker weights missing") from error
    return model


@lru_cache(maxsize=1)
def load_model() -> tuple[Tokenizer, ort.InferenceSession]:
    directory = model_dir()
    model = verified_model(directory)
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=384, strategy="longest_first")
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return tokenizer, ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])


def score_pairs(question: str, passages: Sequence[str]) -> list[float]:
    if not passages:
        return []
    if not MODEL_LOCK.acquire(blocking=False):
        raise RerankerBusy("reranker is processing another request")
    try:
        tokenizer, model = load_model()
        inputs = {item.name for item in model.get_inputs()}
        scores = []
        for start in range(0, len(passages), 8):
            encodings = tokenizer.encode_batch([(question, passage) for passage in passages[start:start + 8]])
            fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
            batch = {
                name: np.asarray([getattr(item, field) for item in encodings], dtype=np.int64)
                for name, field in fields.items() if name in inputs
            }
            logits, = model.run(["logits"], batch)
            scores.extend(logits.reshape(-1).tolist())
        if len(scores) != len(passages) or not np.isfinite(scores).all():
            raise RerankerUnavailable("reranker returned invalid scores")
        return scores
    except RerankerUnavailable:
        raise
    except Exception as error:
        raise RerankerUnavailable("reranker inference failed") from error
    finally:
        MODEL_LOCK.release()


def cache_key(scope: tuple[int, int], question: str, passages: Sequence[str]) -> bytes:
    digest = blake2b(key=CACHE_SECRET, digest_size=32)
    for part in (*map(str, scope), question, *passages):
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.digest()


def cached_scores(cache, key: bytes) -> list[float] | None:
    entry = cache.pop(key, None)
    if entry is None or entry[0] <= monotonic():
        return None
    cache[key] = entry
    return list(entry[1])


async def score_passages(
    question: str, passages: Sequence[str], *, timeout: float, wait: bool = False, scope: tuple[int, int] | None = None,
) -> list[float]:
    cache = None
    if scope is not None and os.getenv("KNOWFORGE_RERANK_CACHE", "on") != "off":
        key = cache_key(scope, question, passages)
        cache = SCORE_CACHE.get(None)
        if cache is None:
            cache = OrderedDict()
            SCORE_CACHE.set(cache)
        if (scores := cached_scores(cache, key)) is not None:
            return scores
    limiter = ASYNC_SLOT.get(None)
    if limiter is None:
        limiter = CapacityLimiter(1)
        ASYNC_SLOT.set(limiter)
    with fail_after(timeout):
        if wait:
            await limiter.acquire()
        else:
            try:
                limiter.acquire_nowait()
            except WouldBlock as error:
                raise RerankerBusy("reranker is processing another request") from error
        try:
            if cache is not None and (scores := cached_scores(cache, key)) is not None:
                return scores
            scores = await run_sync(score_pairs, question, passages, abandon_on_cancel=True)
            if cache is not None:
                cache[key] = (monotonic() + CACHE_TTL, tuple(scores))
                if len(cache) > CACHE_LIMIT:
                    cache.popitem(last=False)
            return scores
        finally:
            limiter.release()


def render_passage(heading_path: Sequence[str], content: str) -> str:
    return " / ".join(heading_path)[:150] + "\n" + content


def apply_ranking(candidates: Sequence[Mapping[str, Any]], scores: Sequence[float]) -> list[dict[str, Any]]:
    pairs = sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1])
    return [{**candidate, "rerank_score": score} for candidate, score in pairs]


if __name__ == "__main__":
    directory = model_dir()
    if not (directory / MODEL_FILE).is_file() or not (directory / "tokenizer.json").is_file():
        from huggingface_hub import hf_hub_download

        for file in ("tokenizer.json", MODEL_FILE):
            hf_hub_download(RERANK_MODEL, file, revision=REVISION, local_dir=directory)
    verified_model(directory)
    print("已核验本地 BGE 交叉编码重排模型。")
