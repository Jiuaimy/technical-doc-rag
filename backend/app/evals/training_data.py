from hashlib import sha256
from json import dumps

from ..harness.answer import candidate_sentences, selection_inputs
from ..llm.gateway import PROMPT_VERSION, SYSTEM_PROMPT
from .dataset import question_key
from .fixture import public_anchor


def reference_sentence(anchor: str, identifier: int) -> tuple[dict, dict] | None:
    match = public_anchor(anchor)
    if match is None:
        return None
    source, chunk = match
    candidates = candidate_sentences([{**chunk, "chunk_id": identifier, "document_id": identifier}])
    sent = [citation for citation in candidates.values() if anchor in citation.snippet]
    if len(sent) != 1:
        return None
    citation = sent[0].model_copy(update={"cmark": f"c{identifier}"})
    return selection_inputs([citation])[0], {"file": source["name"], "sha256": source["hash"], "ordinal": chunk["ordinal"]}


def training_record(case, distractor_anchor: str) -> tuple[dict, str] | None:
    positive_first = case["expect"] == "answer" and int(question_key(case["question"])[-1], 16) % 2 == 0
    distractor = reference_sentence(distractor_anchor, 2 if positive_first else 1)
    if distractor is None:
        return None
    references = [distractor]
    selected = []
    if case["expect"] == "answer":
        positive = reference_sentence(case["gold_anchor"], 1 if positive_first else 2)
        if positive is None or positive[0]["text"] == distractor[0]["text"] or case["gold_anchor"] in distractor[0]["text"]:
            return None
        selected = [positive[0]["id"]]
        references.append(positive)
        if positive_first:
            references.reverse()
    sentences = [item[0] for item in references]
    provenance = [item[1] for item in references]
    inputs = dumps({"question": case["question"], "sentences": sentences}, ensure_ascii=False)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": inputs},
                {"role": "assistant", "content": dumps({"ids": selected})}]
    record = {"messages": messages,
              "provenance": {"case_id": case["id"], "case_revision": case["revision"], "prompt_version": PROMPT_VERSION,
                             "origin": "execution" if case["source_run_id"] is not None else "feedback", "public_sources": provenance}}
    digest = sha256(dumps(record, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return record, digest
