"""Read the clauses of a coordinated request without granting their effects."""

from __future__ import annotations

from dataclasses import dataclass

from core.cognition.what_each_input_is import (
    _back,
    _in_plain_words,
    _read_as_asked,
    _written_in,
    requested_predicates,
)
from core.language.what_she_is_asked_to_do import denied_predicates


@dataclass(frozen=True, slots=True)
class OperationClauses:
    parts: tuple[str, ...]
    denied: bool = False


def operation_clauses(said: str) -> OperationClauses | None:
    """Expose complete conjuncts or the operand of one expressed prohibition."""
    written = _written_in(said)
    plain, _ = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    sentence = next(document.sents)
    root = sentence.root
    requested = requested_predicates(document)
    denied = denied_predicates(document)
    if not requested and denied == {root.i}:
        if any(word.head != root or word.dep_ not in {"aux", "auxpass", "nsubj", "neg", "intj"}
               for word in document[sentence.start:root.i] if word.idx >= ahead and not word.is_punct):
            return None
        if any(word.dep_ == "neg" and word.i >= root.i for word in root.children):
            return None
        return OperationClauses((said[_back(written, root.idx - ahead):],), denied=True)
    if len(requested) < 2 or denied or root.i not in requested:
        return None
    acts = [document[position] for position in sorted(requested)]
    if acts[0] != root or any(act.dep_ != "conj" or act.head.i not in requested for act in acts[1:]):
        return None
    boundaries = []
    for previous, act in zip(acts, acts[1:], strict=False):
        joints = [word for word in document[previous.i + 1:act.i]
                  if word.dep_ == "cc" and word.head.i in requested]
        if len(joints) != 1:
            return None
        joint, = joints
        if joint.lemma_ != "and" or joint.i + 1 != act.i:
            return None
        boundaries.append((_back(written, joint.idx - ahead), _back(written, act.idx - ahead)))
    starts = [0, *(begin for _, begin in boundaries)]
    stops = [*(end for end, _ in boundaries), len(said)]
    return OperationClauses(tuple(said[start:stop].strip() for start, stop in zip(starts, stops, strict=True)))
