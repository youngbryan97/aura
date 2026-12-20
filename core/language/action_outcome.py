"""Language substrate for references to completed or failed actions.

People normally ask about an earlier action without repeating its objective:
``what went wrong there?``, ``why did that break?``, or ``how did it go?``.
Those are questions about an action episode, not instructions to execute one.
This module identifies that grammatical relation without naming any tool,
application, or task domain.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

__all__ = ["ActionOutcomeQuestion", "action_outcome_question"]


@dataclass(frozen=True, slots=True)
class ActionOutcomeQuestion:
    """The bounded outcome relation expressed by one utterance."""

    asks_about_outcome: bool = False
    asks_about_failure: bool = False
    referential: bool = False


_FAILURE_PREDICATE = (
    r"(?:break|broke|broken|fail|failed|failing|go\s+wrong|went\s+wrong|"
    r"not\s+work|didn['’]?t\s+work|stop|stopped|error(?:ed)?|crash(?:ed)?)"
)
_OUTCOME_PREDICATE = (
    rf"(?:{_FAILURE_PREDICATE}|happen(?:ed)?|turn(?:ed)?\s+out|go|went|finish(?:ed)?|"
    r"complete(?:d)?|succeed(?:ed)?)"
)
_REFERENCE = r"(?:it|that|this|there|the\s+(?:attempt|action|task|run|operation|process))"

_FAILURE_QUESTION_RE = re.compile(
    rf"(?:\b(?:why|how)\b[^?.!;]{{0,80}}\b{_FAILURE_PREDICATE}\b"
    rf"|\bwhat\s+(?:exactly\s+)?(?:went\s+wrong|broke|failed)\b"
    rf"|\b(?:do|did|can|could)\s+you\s+(?:know|tell|explain)\b[^?.!;]{{0,80}}"
    rf"\b(?:why|how)\b[^?.!;]{{0,60}}\b{_FAILURE_PREDICATE}\b)",
    re.IGNORECASE,
)
_OUTCOME_QUESTION_RE = re.compile(
    rf"(?:\b(?:what|why|how)\b[^?.!;]{{0,80}}\b{_OUTCOME_PREDICATE}\b"
    rf"|\bhow\s+did\s+{_REFERENCE}\s+go\b"
    rf"|\bwhat\s+happened\b)",
    re.IGNORECASE,
)
_OUTCOME_CHECK_RE = re.compile(
    rf"^did\s+[^?.!;]{{1,80}}?\s+(?:{_OUTCOME_PREDICATE}|work)\s*\??$",
    re.IGNORECASE,
)
_REFERENTIAL_RE = re.compile(
    rf"\b{_REFERENCE}\b|\b(?:earlier|before|previous(?:ly)?|last\s+(?:time|attempt|run))\b",
    re.IGNORECASE,
)
_HYPOTHETICAL_RE = re.compile(
    r"\b(?:why|how|what)\s+(?:would|could|should|might)\b"
    r"|\b(?:hypothetically|in\s+theory|suppose|imagine)\b",
    re.IGNORECASE,
)


def _normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"\s+", " ", value).strip()


def action_outcome_question(text: str) -> ActionOutcomeQuestion:
    """Return the action-outcome relation expressed by ``text``.

    The function abstains on statements such as ``the task failed``. A
    question or explicit request for an explanation is required, because a
    failure report alone may be new evidence rather than a request for recall.
    """

    normalized = _normalize(text)
    if not normalized or _HYPOTHETICAL_RE.search(normalized):
        return ActionOutcomeQuestion()
    asks_failure = bool(_FAILURE_QUESTION_RE.search(normalized))
    asks_outcome = asks_failure or bool(_OUTCOME_QUESTION_RE.search(normalized) or _OUTCOME_CHECK_RE.fullmatch(normalized))
    if not asks_outcome:
        return ActionOutcomeQuestion()
    return ActionOutcomeQuestion(
        asks_about_outcome=True,
        asks_about_failure=asks_failure,
        referential=bool(_REFERENTIAL_RE.search(normalized)),
    )


def episode_nominals(text: str) -> frozenset[tuple[str, str]] | None:
    """Read nominal operands and the relations that qualify them."""
    from core.language.english_grammar import parse

    document = parse(text)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    operands = set()
    for chunk in document.noun_chunks:
        head = chunk.root
        if head.pos_ not in {"NOUN", "PROPN"}:
            continue
        relation = head.head.lemma_.casefold() if head.dep_ == "pobj" else ""
        if head.pos_ == "PROPN":
            name = " ".join(word.text.casefold() for word in chunk if word.pos_ != "DET")
            operands.add((name, relation))
            continue
        operands.add((head.lemma_.casefold(), relation))
        for child in head.children:
            if child not in chunk or child.pos_ in {"DET", "PRON", "PUNCT"}:
                continue
            modifier = " ".join(word.lemma_.casefold() for word in child.subtree if word in chunk)
            operands.add((modifier, relation))
    return frozenset(operands)


def past_action_reference(text: str) -> tuple[frozenset[str], frozenset[str]] | None:
    """Read a single past, second-person event in an interrogative clause."""
    from core.language.english_grammar import parse
    from core.language.typography import quotation_spans

    if quotation_spans(text):
        return None
    document = parse(text)
    sentences = tuple(document.sents) if document is not None else ()
    if len(sentences) != 1:
        return None
    root = sentences[0].root
    if any(token.dep_ == "parataxis" or (token.dep_ in {"conj", "advcl"} and token.pos_ == "VERB")
           for token in document):
        return None
    subjects = [child for child in root.children if child.dep_ == "nsubj"]
    if len(subjects) != 1 or "2" not in subjects[0].morph.get("Person"):
        return None
    if not any(child.dep_ in {"aux", "auxpass"} and child.i < subjects[0].i for child in root.children):
        return None

    def past_for_aura(verb: Any) -> bool:
        children = tuple(verb.children)
        if any(child.dep_ == "neg" or child.tag_ == "MD" for child in children):
            return False
        return any(child.dep_ == "nsubj" and "2" in child.morph.get("Person") for child in children) and (
            "Past" in verb.morph.get("Tense")
            or any(child.dep_ == "aux" and "Past" in child.morph.get("Tense") for child in children)
        )

    if any(child.dep_ == "neg" for child in root.children):
        return None
    events = [verb for verb in (root, *(child for child in root.children if child.dep_ == "ccomp"))
              if past_for_aura(verb)]
    if len(events) != 1:
        return None
    event = events[0]
    inside = set(event.subtree)
    targets = frozenset(" ".join(token.text.casefold() for token in chunk if token.dep_ != "det")
                        for chunk in document.noun_chunks if chunk.root in inside and chunk.root.pos_ != "PRON")
    result_terms = {
        chunk.root.lemma_.casefold() for chunk in document.noun_chunks
        if chunk.root in inside and chunk.root.dep_ in {"dobj", "attr", "pobj"}
    }
    return targets, frozenset({event.lemma_.casefold(), *result_terms})


_PAST_REACTION_RE = re.compile(
    r"^(?:how(?:\s+did|['’]d)\s+you\s+feel\s+about|"
    r"what\s+was\s+your\s+(?:emotional\s+)?reaction\s+to)\s+(?P<target>[^?.!;]+)[?]?$",
    re.IGNORECASE,
)


def past_reaction_target(text: str) -> str | None:
    """Read the object of a single past reaction question directed at Aura."""
    from core.language.english_grammar import parse
    from core.language.typography import quotation_spans

    match = _PAST_REACTION_RE.fullmatch(_normalize(text))
    if match is None or quotation_spans(text):
        return None
    target = match.group("target").strip()
    document = parse(text)
    if not target or document is None or len(tuple(document.sents)) != 1:
        return None
    if any(token.dep_ == "parataxis" or
           (token.dep_ in {"conj", "advcl", "xcomp", "ccomp"} and token.pos_ in {"VERB", "AUX"})
           for token in document):
        return None
    return target
