"""Bind a recorded inquiry result to its original Work request."""
from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from core.runtime.chat_delivery_journal import canonical_request_hash

if TYPE_CHECKING:
    from core.understanding.requests_of_her import Part, Request

INQUIRY_RESULT = "registered_inquiry_result"


def result_identity(basis: str, text: str, parts: list[Part]) -> str:
    return canonical_request_hash({"request": basis, "answer": text, "parts": [asdict(part) for part in parts]})


def recorded_inquiry_result(request: Request) -> tuple[str, bool] | None:
    """Read the exact registered result, distinguishing a complete finding from a partial one."""
    from core.understanding.requests_of_her import MET, PARTLY, UNMET

    if request.effect != "found" or request.stands not in (MET, PARTLY, UNMET):
        return None
    text = request.made.get("told")
    if not isinstance(text, str) or not text or not request.parts:
        return None
    if request.made.get(INQUIRY_RESULT) != result_identity(request.retry_basis(), text, request.parts):
        return None
    return text, all(part.stands == MET for part in request.parts)


def asks_for_retrieved_work(said: str) -> bool:
    """Read a past or perfect question about what Aura found, with every operand covered."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import denied_predicates, requested_predicates

    parsed = parse(said)
    if parsed is None or len(sentences := tuple(parsed.sents)) != 1 or denied_predicates(parsed):
        return False
    root = sentences[0].root
    if root.lemma_ != "find" or requested_predicates(parsed) != {root.i}:
        return False
    subjects = [word for word in root.children if word.dep_ == "nsubj" and "2" in word.morph.get("Person")]
    objects = [word for word in root.children if word.dep_ in ("obj", "dobj") and word.tag_ == "WP"]
    auxiliaries = [word for word in root.children if word.dep_ == "aux"]
    if len(subjects) != 1 or len(objects) != 1 or len(auxiliaries) != 1:
        return False
    aux, = auxiliaries
    elapsed = (aux.lemma_ == "do" and aux.tag_ == "VBD") or (aux.lemma_ == "have" and root.tag_ == "VBN")
    covered = {root.i, aux.i, subjects[0].i, objects[0].i}
    return elapsed and all(word.is_space or word.is_punct or word.i in covered for word in parsed)
