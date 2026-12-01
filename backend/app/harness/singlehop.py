from collections.abc import AsyncIterator
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncEngine

from ..auth.session import Principal
from ..llm.gateway import InvalidSelection, select_evidence
from ..retrieval.reranker import RerankerUnavailable
from ..retrieval.service import retrieve_hits
from ..retrieval.version_scope import CURRENT_SCOPE
from .answer import (
    MIN_EVIDENCE_RELEVANCE,
    Citation,
    authorized_citations,
    candidate_sentences,
    checkpoint_citations,
    evidence_offsets,
    evidence_spans,
    relevant_citations,
    same_level_candidates,
    selection_inputs,
    verified_citations,
)
from .conflicts import conflicting_claims


class SingleProgress(BaseModel):
    next_step: Literal["relevance", "selection", "finalize"]
    decision: str
    candidates: list[Citation] = Field(default_factory=list)
    candidate_offsets: dict[str, int] = Field(default_factory=dict)
    citations: list[Citation] = Field(default_factory=list)
    partial: list[Citation] = Field(default_factory=list)
    conflict_group_complete: bool = False
    usage: dict | None = None
    comparison_input: str | None = None


@dataclass(frozen=True)
class SingleStep:
    kind: str
    details: dict
    progress: SingleProgress
    latency_ms: int


async def execute_single(
    engine: AsyncEngine, user: Principal, question: str, top_k: int, *,
    draft: bool, progress: SingleProgress | None = None,
) -> AsyncIterator[SingleStep | SingleProgress]:
    if progress is not None:
        reused = [*progress.candidates, *progress.citations, *progress.partial]
        if reused and not await checkpoint_citations(engine, user, reused):
            yield SingleProgress(next_step="finalize", decision="authorization_changed")
            return
    else:
        started = perf_counter()
        retrieval = await retrieve_hits(engine, question, user.tenant_id, "hybrid", top_k, user_id=user.id, wait_for_rerank=True)
        hits = retrieval.hits
        candidates = list(candidate_sentences(hits, question).values())
        offsets = evidence_offsets(candidates, hits)
        progress = SingleProgress(
            next_step="relevance" if candidates else "finalize",
            decision="candidates_found" if candidates else "version_information_missing" if CURRENT_SCOPE.get().series else "no_candidates",
            candidates=candidates,
            candidate_offsets=offsets,
        )
        yield SingleStep("retrieval", {
            "candidate_count": retrieval.candidates, "evidence_chunks": len(hits), "rerank": retrieval.rerank,
            "timings_ms": retrieval.timings_ms, "recall_cache": retrieval.recall_cache, "lexical": retrieval.lexical,
            "chunk_ids": [hit["chunk_id"] for hit in hits],
            "document_series": CURRENT_SCOPE.get().series, "document_version": CURRENT_SCOPE.get().version,
            "candidate_spans": evidence_spans(candidates, offsets),
        }, progress, round((perf_counter() - started) * 1000))

    if progress.next_step == "relevance":
        started = perf_counter()
        tested = progress.candidates
        try:
            supported = await relevant_citations(question, tested, scope=(user.tenant_id, user.id))
            decision = "relevant_candidates" if supported else "evidence_not_relevant"
        except (RerankerUnavailable, TimeoutError):
            supported = []
            decision = "relevance_unavailable"
        offsets = progress.candidate_offsets
        progress = SingleProgress(next_step="selection" if supported else "finalize", decision=decision, candidates=supported,
                                  candidate_offsets=offsets)
        yield SingleStep("evidence_relevance", {
            "tested_count": len(tested), "supported_count": len(supported), "threshold": MIN_EVIDENCE_RELEVANCE, "decision": decision,
            **({"supported_spans": evidence_spans(supported, offsets)} if offsets else {}),
        }, progress, round((perf_counter() - started) * 1000))

    if progress.next_step == "selection":
        levels = await authorized_citations(engine, user, progress.candidates)
        if not levels:
            yield SingleProgress(next_step="finalize", decision="authorization_changed")
            return
        supported = [item for item in progress.candidates if item.chunk_id in levels]
        started = perf_counter()
        conflicts = conflicting_claims(question, supported)
        if conflicts:
            conflicting_sources = [claim.citation for group in conflicts for claim in group]
            progress = SingleProgress(next_step="finalize", decision="source_conflict", partial=conflicting_sources,
                                      conflict_group_complete=True)
            yield SingleStep("source_conflict", {
                "decision": "source_conflict", "document_ids": sorted({item.document_id for item in conflicting_sources}),
                "chunk_ids": sorted({item.chunk_id for item in conflicting_sources}),
            }, progress, round((perf_counter() - started) * 1000))
            yield progress
            return
        candidates = same_level_candidates(supported, levels)
        offsets = progress.candidate_offsets
        source_count = len({item.document_id for item in candidates.values()})
        tier = "performance" if draft else "balanced" if source_count > 1 or len(question) > 80 else "economy"
        attempts = []
        usage = None
        citations = []
        fingerprint = None
        try:
            inputs = selection_inputs(list(candidates.values()))
            selection, usage = await select_evidence(question, inputs, tier=tier)
            citations = verified_citations(selection, candidates)
            decision = "relevant_citations" if citations else "model_found_no_evidence"
            if usage and not draft:
                comparison = (
                    question, inputs, [item.chunk_id for item in candidates.values()],
                    usage.get("model"), usage.get("prompt_version"), usage.get("model_tier"),
                )
                fingerprint = sha256(dumps(comparison, ensure_ascii=False).encode()).hexdigest()
        except InvalidSelection as error:
            attempts = error.attempts
            decision = "invalid_model_output" if attempts else "invalid_citations"
        progress = SingleProgress(next_step="finalize", decision=decision, citations=citations, usage=usage,
                                  comparison_input=fingerprint)
        yield SingleStep("llm_call", {
            "requested_tier": tier, "model_attempts": attempts, **(usage or {}), "selection": decision,
            "classification_filtered": len(supported) - len(candidates),
            **({"model_input_spans": evidence_spans(list(candidates.values()), offsets)} if offsets else {}),
        }, progress, round((perf_counter() - started) * 1000))

    yield progress
