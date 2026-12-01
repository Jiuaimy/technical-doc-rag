import re
from asyncio import gather, timeout
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from os import getenv
from time import monotonic
from typing import Literal, TypeVar
from unicodedata import normalize

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncEngine

from ..auth.session import Principal
from ..authz.chunks import VersionMetadataMissing, verified_evidence
from ..llm.gateway import InvalidSelection, ModelUnavailable, select_evidence
from ..retrieval.reranker import RerankerUnavailable
from ..retrieval.service import RERANK_DEPTH, EmbeddingUnavailable, rerank_retrieved, retrieve_hits
from .answer import (
    Citation, authorized_citations, candidate_sentences, checkpoint_citations, evidence_offsets, evidence_spans,
    relevant_citations, same_level_candidates, selection_inputs, verified_citations,
)
from .loop import Action, ExecutionLoop, LoopStopped

MAX_LOOKUPS = 2
TIME_BUDGET = 22.0
OWNER_QUESTION = re.compile(
    r"^(?:请问[，, ]*)?(?P<asset>[\w -]{2,40}?)\s*(?:由哪个团队负责|由谁负责|的负责团队是谁|谁负责)"
    r"[？?，,。；;\s]+(?:然后)?\s*(?:该|这个|其)团队(?:的)?(?P<process>[\u3400-\u9fff]{0,10}流程)"
    r"(?:是什么|是怎样的|有哪些步骤|怎么办)[？?。\s]*$"
)
TEAM_NAME = r"[\u3400-\u9fffA-Za-z0-9-]{2,24}?(?:团队|小组|部门|中心|组)"
DEPENDENT_REFERENCE = re.compile(r"(?:^(?:然后|接着|基于|所以|那么)|前者|后者|上述|刚才|它(?:的|们)?|[该这那](?:团队|设备|组件|文档|部门|人|流程))")
Result = TypeVar("Result")


@dataclass(frozen=True)
class Plan:
    route: Literal["owner_process", "independent", "budget_exceeded", "unresolved_dependency"]
    questions: tuple[str, ...] = ()
    asset: str = ""
    process: str = ""


class Outcome(BaseModel):
    citations: list[Citation] = Field(default_factory=list)
    partial: list[Citation] = Field(default_factory=list)
    refusal: str | None = None


class HopProgress(BaseModel):
    next_hop: Literal[0, 1] = 0
    first: list[Citation] = Field(default_factory=list)
    team: str = ""
    outcome: Outcome | None = None
    rerank_independent: bool = False


@dataclass(frozen=True)
class HopStep:
    kind: str
    details: dict
    progress: HopProgress = field(default_factory=HopProgress)


def lookup_action(question: str, classification: str | None = None) -> Action:
    subject = " ".join(normalize("NFKC", question).strip().rstrip("?!。").casefold().split())
    return Action("knowledge_lookup", (subject, classification))


def route_question(question: str) -> Plan | None:
    if match := OWNER_QUESTION.fullmatch(question):
        return Plan("owner_process", asset=match["asset"].strip(), process=match["process"])
    questions = tuple(part.strip() for part in re.split(r"[；;]", question))
    if len(questions) > 1 and all(part.endswith(("？", "?")) for part in questions):
        if len(questions) > MAX_LOOKUPS:
            return Plan("budget_exceeded")
        if len(set(part.rstrip("？?").casefold() for part in questions)) < len(questions):
            return Plan("budget_exceeded")
        if any(DEPENDENT_REFERENCE.search(part) for part in questions):
            return Plan("unresolved_dependency")
        return Plan("independent", questions)
    return None


def ownership_citations(hits, asset: str) -> dict[str, list[Citation]]:
    relationship = re.compile(rf"^{re.escape(asset)}\s*由\s*(?P<team>{TEAM_NAME})\s*负责[。！!]?$", re.IGNORECASE)
    teams: dict[str, list[Citation]] = {}
    for citation in candidate_sentences(hits).values():
        if match := relationship.fullmatch(citation.snippet):
            teams.setdefault(match["team"], []).append(citation)
    return teams


async def transient_retry(operation: Callable[[], Awaitable[Result]], deadline: float) -> Result:
    async with timeout(max(0, deadline - monotonic())):
        try:
            return await operation()
        except (EmbeddingUnavailable, RerankerUnavailable):
            return await operation()


async def execute_plan(
    engine: AsyncEngine, user: Principal, plan: Plan, top_k: int, *, progress: HopProgress | None = None,
) -> AsyncIterator[HopStep | Outcome]:
    if progress is None:
        progress = HopProgress(rerank_independent=plan.route == "independent" and getenv("KNOWFORGE_MULTIHOP_RERANK") == "on")
        yield HopStep("multi_hop_plan", {"route": plan.route, "max_lookups": MAX_LOOKUPS, "time_budget_seconds": TIME_BUDGET,
                                        "steps": ["owner", "process"] if plan.route == "owner_process" else ["branch_1", "branch_2"],
                                        "dependency": "owner" if plan.route == "owner_process" else None,
                                        "branch_rerank": progress.rerank_independent}, progress)
    if plan.route == "budget_exceeded":
        yield Outcome(refusal="hop_budget_exceeded")
        return
    if plan.route == "unresolved_dependency":
        yield Outcome(refusal="hop_needs_subjects")
        return
    reused = [*progress.outcome.citations, *progress.outcome.partial] if progress.outcome else progress.first
    authorized = await checkpoint_citations(engine, user, reused)
    if {item.chunk_id for item in reused} != set(authorized):
        yield Outcome(refusal="authorization_changed")
        return
    if progress.outcome:
        yield progress.outcome
        return
    deadline = monotonic() + TIME_BUDGET
    owner_question = f"{plan.asset} 由哪个团队负责？"
    questions = plan.questions if plan.route == "independent" else (owner_question,)
    loop = ExecutionLoop(MAX_LOOKUPS, tuple(lookup_action(question) for question in questions[:progress.next_hop]))

    async def lookup(question: str, *, classification: str | None = None, rerank: bool = True):
        limit = RERANK_DEPTH if not rerank and progress.rerank_independent else top_k
        return await transient_retry(lambda: retrieve_hits(
            engine, question, user.tenant_id, "hybrid", limit,
            user_id=user.id, classification=classification, rerank=rerank, wait_for_rerank=True,
        ), deadline)

    async def choose(question, hits) -> tuple[list[Citation], dict]:
        candidates = list(candidate_sentences(hits).values())
        offsets = evidence_offsets(candidates, hits)
        details = {"retrieved_chunk_ids": [hit["chunk_id"] for hit in hits], "candidate_spans": evidence_spans(candidates, offsets)}
        if not candidates:
            return [], {**details, "supported_spans": [], "model_input_spans": []}
        kept = await transient_retry(lambda: relevant_citations(question, candidates, scope=(user.tenant_id, user.id)), deadline)
        levels = await authorized_citations(engine, user, kept)
        permitted = [item for item in kept if item.chunk_id in levels]
        checked = same_level_candidates(permitted, levels)
        details.update(supported_spans=evidence_spans(kept, offsets),
                       model_input_spans=evidence_spans(list(checked.values()), offsets),
                       classification_filtered=len(permitted) - len(checked))
        if not checked:
            return [], details
        try:
            async with timeout(max(0, deadline - monotonic())):
                selection, usage = await select_evidence(
                    question, selection_inputs(list(checked.values())), tier="performance", timeout=8,
                )
            return verified_citations(selection, checked), {**details, **usage}
        except InvalidSelection as error:
            return [], {**details, "model_attempts": error.attempts}

    first = progress.first
    try:
        if plan.route == "independent":
            # Only retrieve concurrently. The local sentence reranker admits one scorer at a time.
            pending = plan.questions[progress.next_hop:]
            loop.reserve(*(lookup_action(question) for question in pending))
            results = await gather(*(lookup(question, rerank=False) for question in pending), return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            for index, (question, result) in enumerate(zip(pending, results, strict=True), progress.next_hop + 1):
                if progress.rerank_independent:
                    async with timeout(max(0, deadline - monotonic())):
                        result = await rerank_retrieved(engine, question, user.tenant_id, user.id, result, top_k, wait=True)
                branch, usage = await choose(question, result.hits)
                outcome = Outcome(partial=first, refusal="branch_evidence_missing") if not branch else None
                if branch:
                    first = [*first, *branch]
                    if index == MAX_LOOKUPS:
                        outcome = Outcome(citations=first)
                yield HopStep("multi_hop_lookup", {"hop": f"branch_{index}", "candidate_count": result.candidates,
                                                   "rerank": result.rerank,
                                                   "timings_ms": result.timings_ms, "recall_cache": result.recall_cache, "lexical": result.lexical,
                                                   "chunk_ids": [item.chunk_id for item in branch], **usage},
                              HopProgress(next_hop=1, first=first, outcome=outcome, rerank_independent=progress.rerank_independent))
                if outcome:
                    yield outcome
                    return
            return

        team = progress.team
        if progress.next_hop == 0:
            loop.reserve(lookup_action(owner_question))
            owner = await lookup(owner_question)
            teams = ownership_citations(owner.hits, plan.asset)
            refusal = None
            if len(teams) != 1:
                refusal = "owner_evidence_missing" if not teams else "ambiguous_owner"
            else:
                team, citations = next(iter(teams.items()))
                citation = citations[0]
                visible, _, _ = await verified_evidence(engine, user.tenant_id, user.id, [citation.chunk_id])
                if team.casefold() == plan.asset.casefold():
                    refusal = "hop_repeated_entity"
                elif citation.chunk_id not in visible:
                    refusal = "authorization_changed"
                else:
                    first = [citation]
                    authorized = {citation.chunk_id: next(hit["classification"] for hit in owner.hits if hit["chunk_id"] == citation.chunk_id)}
            outcome = Outcome(refusal=refusal) if refusal else None
            yield HopStep("multi_hop_lookup", {"hop": "owner", "candidate_count": owner.candidates, "matches": len(teams),
                                              "timings_ms": owner.timings_ms, "recall_cache": owner.recall_cache, "lexical": owner.lexical,
                                              "chunk_ids": [item.chunk_id for citations in teams.values() for item in citations]},
                          HopProgress(next_hop=1, first=first, team=team, outcome=outcome))
            if outcome:
                yield outcome
                return

        citation = first[0]
        process_question = f"{team} {plan.process}有哪些步骤？"
        classification = authorized[citation.chunk_id]
        loop.reserve(lookup_action(process_question, classification))
        process = await lookup(process_question, classification=classification)
        starts_with_team_process = re.compile(rf"^{re.escape(team)}(?:的)?{re.escape(plan.process)}[：:]\s*\S")
        matches = [item for item in candidate_sentences(process.hits).values() if starts_with_team_process.match(item.snippet)]
        if not matches:
            outcome = Outcome(partial=first, refusal="process_evidence_missing")
        elif len({item.snippet for item in matches}) > 1:
            outcome = Outcome(partial=first, refusal="ambiguous_process")
        else:
            outcome = Outcome(citations=[citation, matches[0]])
        yield HopStep("multi_hop_lookup", {"hop": "process", "depends_on": "owner", "input_chunk_id": citation.chunk_id,
                                          "timings_ms": process.timings_ms, "recall_cache": process.recall_cache, "lexical": process.lexical,
                                          "candidate_count": process.candidates, "chunk_ids": [item.chunk_id for item in matches]},
                      HopProgress(outcome=outcome))
        yield outcome
    except VersionMetadataMissing:
        yield Outcome(refusal="version_information_missing")
    except LoopStopped as error:
        refusal = "hop_repeated_lookup" if error.reason == "repeated_action" else "hop_budget_exceeded"
        yield Outcome(partial=first, refusal=refusal)
    except ModelUnavailable as error:
        outcome = Outcome(partial=first, refusal="hop_unavailable")
        yield HopStep("multi_hop_lookup", {"model_attempts": error.attempts, "selection": "model_unavailable"}, HopProgress(outcome=outcome))
        yield outcome
    except (EmbeddingUnavailable, RerankerUnavailable, TimeoutError):
        yield Outcome(partial=first, refusal="hop_unavailable")
