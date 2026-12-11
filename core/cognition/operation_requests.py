"""Read the clauses of a coordinated request without granting their effects."""

from __future__ import annotations

from dataclasses import dataclass
import re

from core.cognition.what_each_input_is import (
    _back,
    _in_plain_words,
    _read_as_asked,
    _written_in,
    requested_predicates,
)
from core.language.what_she_is_asked_to_do import denied_predicates, the_verbs_asked_of_her


@dataclass(frozen=True, slots=True)
class OperationClauses:
    parts: tuple[str, ...]
    denied: bool = False
    ordered_after: frozenset[int] = frozenset()


def operation_clauses(said: str) -> OperationClauses | None:
    """Expose complete conjuncts or the operand of one expressed prohibition."""
    written = _written_in(said)
    plain, _ = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None:
        return None
    sentences = tuple(document.sents)
    if not sentences:
        return None
    requested = requested_predicates(document)
    denied = denied_predicates(document)
    if len(sentences) > 1:
        sentence_roots = {sentence.root.i for sentence in sentences}
        if denied or sentence_roots != requested:
            return None
        starts = [0, *(_back(written, sentence.start_char - ahead) for sentence in sentences[1:])]
        parts = tuple(said[start:stop].strip() for start, stop in zip(starts, [*starts[1:], len(said)], strict=True))
        return OperationClauses(parts) if all(parts) else None

    sentence, = sentences
    root = sentence.root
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
    ordered_after = set()
    terminal_conjunction = False
    for previous, act in zip(acts, acts[1:], strict=False):
        between = document[previous.i + 1:act.i]
        joints = [word for word in between
                  if word.dep_ == "cc" and word.head.i in requested]
        terminal_conjunction = bool(joints)
        if not joints and between and between[-1].is_punct and between[-1].text == ",":
            # A serial comma separates two already proved conjuncts. The
            # terminal conjunction below still has to establish the series.
            joint = between[-1]
        elif len(joints) == 1 and joints[0].lemma_ == "and" and joints[0].i + 1 == act.i:
            joint, = joints
        elif (len(joints) == 1 and joints[0].lemma_ == "and" and joints[0].i + 2 == act.i
              and between[-1].lemma_ == "then" and between[-1].head == act and between[-1].dep_ == "advmod"):
            joint, = joints
            ordered_after.add(len(boundaries) + 1)
        else:
            return None
        boundaries.append((_back(written, joint.idx - ahead), _back(written, act.idx - ahead)))
    if not terminal_conjunction:
        return None
    starts = [0, *(begin for _, begin in boundaries)]
    stops = [*(end for end, _ in boundaries), len(said)]
    parts = tuple(said[start:stop].strip().rstrip(",").rstrip() for start, stop in zip(starts, stops, strict=True))
    return OperationClauses(parts, ordered_after=frozenset(ordered_after))


@dataclass(frozen=True, slots=True)
class ResultConsumer:
    """A requested operation on an earlier result with an optional destination."""

    destination: str | None


# Recognize an explicitly written relative path in a destination slot. The
# dependency parse below still has to attach the entire literal to that slot.
_RELATIVE_DESTINATION = re.compile(r"(?:[\w.@%+-]+/)*[\w.@%+-]+\.[\w@%+-]+$")


def result_consumer(
    said: str, *, predicate: str, destination_relation: str | None = None,
) -> ResultConsumer | None:
    """Read a complete consumer clause without supplying either of its inputs."""
    clause = said.rstrip(" .!?")
    written = _written_in(clause)
    if destination_relation and not written:
        tail = clause.rsplit(maxsplit=1)[-1] if clause else ""
        if _RELATIVE_DESTINATION.fullmatch(tail):
            written = [("file path", tail, len(clause) - len(tail), len(clause))]
    plain, begins = _in_plain_words(clause, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    if (root.lemma_ != predicate or requested_predicates(document) != {root.i} or denied_predicates(document)
            or the_verbs_asked_of_her(document.text) != [predicate]):
        return None
    operands = [word for word in root.children if word.dep_ in {"dobj", "obj"}]
    if len(operands) != 1:
        return None
    operand, = operands
    modifiers = tuple(word for word in operand.children if not word.is_punct)
    points_back = (
        operand.pos_ == "PRON" and not modifiers
        and ("Neut" in operand.morph.get("Gender")
             or ("Dem" in operand.morph.get("PronType") and "Sing" in operand.morph.get("Number")))
    )
    names_result = (
        operand.lemma_ == "result" and len(modifiers) == 1
        and modifiers[0].dep_ == "det" and "Def" in modifiers[0].morph.get("Definite")
    )
    if not (points_back or names_result):
        return None

    covered = {root.i, operand.i, *(word.i for word in modifiers)}
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    destination = None
    if destination_relation:
        locators = [word for word in root.children if word.dep_ == "prep" and word.lemma_ == destination_relation]
        if len(locators) > 1:
            return None
        if locators:
            locator, = locators
            objects = [word for word in locator.children if word.dep_ == "pobj"]
            if len(objects) != 1:
                return None
            target, = objects
            literal = begins.get(target.idx - ahead)
            if literal is not None:
                kind, value, _, _ = written[literal]
                exact_locator = all(
                    word == target or (word.head == target and word.dep_ == "det")
                    for word in target.subtree if not word.is_punct
                )
                quoted_path = kind == "quoted words" and (
                    value.startswith(("/", "./", "../", "~/")) or _RELATIVE_DESTINATION.fullmatch(value)
                )
                if exact_locator and len(written) == 1 and (kind == "file path" or quoted_path):
                    destination = value
            covered.update(word.i for word in locator.subtree)
    if any(word.i not in covered and not (word.is_punct or word.is_space) for word in document if word.idx >= ahead):
        return None
    return ResultConsumer(destination)
