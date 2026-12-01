import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..auth.session import Principal
from ..authz.chunks import VISIBLE_CHUNKS
from ..retrieval.version_scope import visible_query
from ..ingestion.table_lines import MARKDOWN_TABLE_LINE, TABLE_SEPARATOR
from ..llm.gateway import EvidenceSelection, InvalidSelection
from ..retrieval.bm25 import tokens
from ..retrieval.reranker import render_passage, score_passages

SENTENCE_BOUNDARY = r"(?:(?<=[。！？；])|(?<=[.!?])(?=\s))"
PARAGRAPH_BOUNDARY = r"\n[ \t]*\n|\n(?=[ \t]*(?:[-*+]\s|\d+[.)]\s|\|))"
EVIDENCE_BOUNDARY = re.compile(f"{SENTENCE_BOUNDARY}|{PARAGRAPH_BOUNDARY}")
CONTEXTUAL_BOUNDARY = re.compile(
    SENTENCE_BOUNDARY + r"(?![ \t]*(?:\n[ \t]*)?(?:默认值[为是]|默认为|缺省值[为是]))|" + PARAGRAPH_BOUNDARY
)
CANDIDATE_LIMIT = 24
EVIDENCE_CHARACTERS = 2200
MIN_EVIDENCE_RELEVANCE = 1.75
NUMBER_QUESTION = re.compile(r"编号\s*(?:为|是)?\s*(?:什么|多少|哪个|哪一个|几号)[？?。\s]*$")
STATED_NUMBER = re.compile(r"编号\s*(?:为|是|[：:])?\s*[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*")
STATED_DEFAULT = re.compile(r"(?:默认值|缺省值)\s*(?:为|是|[：:])|默认\s*(?:为|是)")
FIELD_PATH = re.compile(r"(?<![A-Za-z0-9_.])\.?((?:spec|status|metadata)(?:\.[A-Za-z_][A-Za-z0-9_]*)+)(?![A-Za-z0-9_-]|\.[A-Za-z_])")
CONDITION_ENDINGS = ("时", "后", "前", "的情况下")


class Citation(BaseModel):
    cmark: str
    chunk_id: int
    document_id: int
    ordinal: int
    heading_path: list[str]
    snippet: str
    page: int | None = None
    source_uri: str | None = None


async def authorized_citations(engine: AsyncEngine, user: Principal, citations: list[Citation]) -> dict[int, str]:
    if not citations:
        return {}
    async with engine.connect() as connection:
        rows = (await connection.execute(visible_query(f"""
            WITH {VISIBLE_CHUNKS} SELECT id, content, classification FROM visible_chunks WHERE id = ANY(:ids)
        """), {"tenant_id": user.tenant_id, "user_id": user.id, "ids": list({item.chunk_id for item in citations})})).all()
    current = {row.id: row for row in rows}
    changed = {item.chunk_id for item in citations if item.chunk_id in current and item.snippet not in current[item.chunk_id].content}
    return {chunk_id: row.classification for chunk_id, row in current.items() if chunk_id not in changed}


async def checkpoint_citations(engine: AsyncEngine, user: Principal, citations: list[Citation]) -> dict[int, str]:
    levels = await authorized_citations(engine, user, citations)
    return levels if all(item.chunk_id in levels for item in citations) else {}


def prose_parts(prose: str) -> Iterator[tuple[str, int]]:
    for part in CONTEXTUAL_BOUNDARY.split(prose):
        # Keep the subject with its dependent default-value sentence within the evidence budget.
        for snippet in EVIDENCE_BOUNDARY.split(part) if len(part.strip()) > 300 else (part,):
            yield snippet, 300


def evidence_parts(content: str, *, pdf_table: bool) -> Iterator[tuple[str, int]]:
    if pdf_table:
        yield content, 350
        return
    start = 0
    for row in MARKDOWN_TABLE_LINE.finditer(content):
        prose = content[start:row.start()]
        head = prose.strip()
        # Older chunks can begin midway through a table row.
        if not (start == 0 and "\n" not in head and head.endswith("|") and " | " in head):
            yield from prose_parts(prose)
        if not TABLE_SEPARATOR.fullmatch(row.group()):
            yield row.group(), 350
        start = row.end()
    yield from prose_parts(content[start:])


def candidate_sentences(hits: Sequence[Mapping[str, Any]], question: str | None = None) -> dict[str, Citation]:
    groups = []
    for row in hits:
        pdf_table = row.get("page") is not None and "表格" in row["heading_path"]
        parts = evidence_parts(row["content"], pdf_table=pdf_table)
        groups.append((row, [sentence for part, limit in parts if 0 < len(sentence := part.strip()) <= limit]))
    ordered = [(row, sentence) for row, group in groups for sentence in group]
    prioritized = []
    if question and (len(ordered) > CANDIDATE_LIMIT or sum(len(sentence) for _, sentence in ordered) > EVIDENCE_CHARACTERS):
        query_terms = set(tokens(question))
        default_terms = {term for term in query_terms if term.isascii() and not term.isdecimal()} if "默认" in question else set()
        for row, group in groups:
            matches = []
            for sentence in dict.fromkeys(group):
                overlap = query_terms.intersection(tokens(sentence))
                if overlap:
                    explicit_default = bool(default_terms & overlap and STATED_DEFAULT.search(sentence))
                    matches.append((explicit_default, len(overlap), sentence))
            best = sorted(matches, key=lambda match: (match[0], match[1]), reverse=True)[:2]
            prioritized.extend((row, sentence) for _, _, sentence in best)
        reserved = {(row["chunk_id"], sentence) for row, sentence in prioritized}
        ordered = prioritized + [(row, sentence) for row, sentence in ordered if (row["chunk_id"], sentence) not in reserved]

    candidates = {}
    remaining_characters = EVIDENCE_CHARACTERS
    for row, sentence in ordered:
        if len(sentence) > remaining_characters:
            continue
        mark = f"c{len(candidates) + 1}"
        candidates[mark] = Citation(
            cmark=mark, chunk_id=row["chunk_id"], document_id=row["document_id"],
            ordinal=row["ordinal"], heading_path=row["heading_path"], snippet=sentence,
            page=row.get("page"), source_uri=row.get("source_uri"),
        )
        remaining_characters -= len(sentence)
        if len(candidates) == CANDIDATE_LIMIT:
            break
    return candidates


def verified_citations(selection: EvidenceSelection, candidates: dict[str, Citation]) -> list[Citation]:
    if any(mark not in candidates for mark in selection.ids):
        raise InvalidSelection("citation id is outside retrieved evidence")
    return [candidates[mark] for mark in dict.fromkeys(selection.ids)]


def evidence_offsets(citations: Sequence[Citation], hits: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    contents = {hit["chunk_id"]: hit["content"] for hit in hits}
    return {item.cmark: contents[item.chunk_id].find(item.snippet) for item in citations}


def evidence_spans(citations: Sequence[Citation], offsets: dict[str, int]) -> list[dict]:
    return [
        {"chunk_id": item.chunk_id, "start": offsets[item.cmark], "length": len(item.snippet)}
        for item in citations if item.cmark in offsets and offsets[item.cmark] >= 0
    ]


def selection_inputs(citations: Sequence[Citation]) -> list[dict[str, str]]:
    return [{"id": item.cmark, "text": item.snippet, "heading": " / ".join(item.heading_path)[:150]} for item in citations]


def same_level_candidates(citations: Sequence[Citation], levels: dict[int, str]) -> dict[str, Citation]:
    if not citations or not levels:
        return {}
    level = levels[citations[0].chunk_id]
    return {item.cmark: item for item in citations if levels[item.chunk_id] == level}


async def relevant_citations(question: str, citations: Sequence[Citation], *, scope: tuple[int, int] | None = None) -> list[Citation]:
    if NUMBER_QUESTION.search(question):
        citations = [citation for citation in citations if STATED_NUMBER.search(citation.snippet)]
    fields = set(FIELD_PATH.findall(question))
    if fields:
        matching = [(citation, fields.intersection(FIELD_PATH.findall("\n".join([*citation.heading_path, citation.snippet]))))
                    for citation in citations]
        if not fields.issubset(set().union(*(mentioned for _, mentioned in matching))):
            return []
        citations = [citation for citation, mentioned in matching if mentioned]
    if not citations:
        return []
    passages = [render_passage(citation.heading_path, citation.snippet) for citation in citations]
    scores = await score_passages(question, passages, timeout=5, wait=True, scope=scope)
    ranked = sorted(zip(citations, scores, strict=True), key=lambda item: item[1], reverse=True)
    supported = [citation for citation, score in ranked if score >= MIN_EVIDENCE_RELEVANCE]
    condition_matches = [citation for citation in supported if any(
        3 <= len(heading) <= 30 and heading.endswith(CONDITION_ENDINGS) and heading in question for heading in citation.heading_path
    )]
    return condition_matches or supported
