"""Recover the subject and complement of a condition on a random sample."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

from core.reasoning.position_samples import Clause
from core.utils.english_cardinals import read_spoken_integer, read_spoken_ordinal


@dataclass(frozen=True, slots=True)
class Copula:
    subject: tuple[Any, ...]
    complement: tuple[Any, ...]
    negative: bool


def _copula(words: Sequence[Any]) -> Copula | None:
    """Every token must belong to the subject, the relation, or its complement."""
    body = list(words)
    # A question such as "How likely is it that ..." puts the event
    # in a complement of the matrix copula with an expletive subject.
    if len(body) >= 4:
        matrix, subject, marker = body[:3]
        if (matrix.lemma_ == "be" and subject.lower_ == "it" and subject.head == matrix
                and subject.dep_ in ("nsubj", "expl") and marker.lower_ == "that"
                and marker.head.head == matrix and marker.head.dep_ == "ccomp"):
            body = body[2:]
    if body and body[0].lower_ in ("that", "of"):
        body.pop(0)
    for verb in body:
        if verb.lemma_ != "be":
            continue
        subjects = [token for token in body if token.head == verb and token.dep_ in ("nsubj", "nsubjpass")]
        complements = [token for token in body if token.head == verb and
                       (token.dep_ in ("acomp", "attr", "oprd") or token.dep_ == "prep" and token.lower_ == "of")]
        if len(subjects) != 1 or len(complements) != 1:
            continue
        owner, value = subjects[0], complements[0]
        subjects = [token for token in body if token == owner or owner in token.ancestors]
        complements = [token for token in body if token == value or value in token.ancestors]
        negation = [token for token in body if token.head == verb and token.dep_ == "neg"]
        used = {verb.i, *(token.i for token in (*subjects, *complements, *negation))}
        if len(negation) <= 1 and used == {token.i for token in body}:
            return Copula(tuple(subjects), tuple(complements), bool(negation))
    return None


def uniformity(words: Sequence[Any], nouns: frozenset[str], sorts: tuple[str, ...],
               size: int) -> tuple[str, bool] | None:
    """Bind sameness or distinctness as a group predicate and retain its negation."""
    if (parsed := _copula(words)) is None:
        return None
    subject = [token for token in parsed.subject if token.dep_ != "det"]
    if not subject or not any(token.lower_ in ("they", "both", "all") or token.lemma_ in nouns for token in subject):
        return None
    for token in subject:
        if token.lower_ in ("they", "both", "all") or token.lemma_ in nouns:
            continue
        if read_spoken_integer(token.lower_) != size:
            return None
    names = [token.lemma_ for token in parsed.complement if token.dep_ != "det" and token.lower_ != "of"]
    modes = [name for name in names if name in ("same", "different")]
    if len(modes) != 1 or any(name not in ("same", "different", "color", "colour", "kind", "type", "sort")
                               for name in names):
        return None
    if "color" in names or "colour" in names:
        from core.language.what_a_word_names import names_a_kind_of

        if not all(names_a_kind_of(sort, "color") for sort in sorts):
            return None
    return modes[0], parsed.negative


def by_position(words: Sequence[Any], sorts: tuple[str, ...], nouns: frozenset[str],
                name: Callable[[Any], str]) -> tuple[Clause, ...] | None:
    """Read clauses about sampled items into a union of positional constraints."""
    chunks = []
    start = 0
    joins = set()
    for index, token in enumerate(words):
        if token.dep_ == "cc" and token.head.lemma_ == "be" and token.lower_ in ("and", "or", "but"):
            chunks.append(words[start:index])
            start = index + 1
            joins.add("or" if token.lower_ == "or" else "and")
            if len(chunks) >= 8:
                return None
    chunks.append(words[start:])
    if len(joins) > 1:
        return None  # Nested scope needs an explicit grouping.
    categories = frozenset(range(len(sorts)))
    groups = []
    for tokens in chunks:
        if (parsed := _copula(tokens)) is None:
            return None
        subjects = _position_subjects(parsed.subject, nouns)
        if subjects is None:
            return None
        positions, connective = subjects
        label = " ".join(name(token) for token in parsed.complement if token.dep_ != "det" and token.lemma_ not in nouns)
        if not label or label not in sorts:
            return None
        allowed = frozenset({sorts.index(label)})
        if connective == "nor" and parsed.negative:
            return None
        if parsed.negative or connective == "nor":
            allowed = categories - allowed
        restrictions = tuple((position, allowed) for position in positions)
        groups.append(tuple((constraint,) for constraint in restrictions) if connective == "or" else (restrictions,))
    if joins == {"or"}:
        clauses = tuple(merge for group in groups for merge in group)
        return clauses if len(clauses) <= 8 else None
    clauses: tuple[Clause, ...] = ((),)
    for group in groups:
        if len(clauses) * len(group) > 8:
            return None
        clauses = tuple((*left, *right) for left, right in product(clauses, group))
    return clauses


def _position_subjects(words: Sequence[Any], nouns: frozenset[str]) -> tuple[list[int], str] | None:
    """A shared predicate applies to each position in its coordinated subject."""
    positions: list[int] = []
    pending: int | None = None
    join, marker = "", ""
    for token in words:
        if token.dep_ == "preconj":
            if pending is not None or marker or token.lower_ not in ("both", "either", "neither"):
                return None
            marker = token.lower_
        elif token.dep_ == "cc":
            if pending is None or token.lower_ not in ("and", "or", "nor") or join and join != token.lower_:
                return None
            join = token.lower_
            positions.append(pending)
            pending = None
        elif (ordinal := read_spoken_ordinal(token.lower_)) is not None:
            if pending is not None:
                return None
            pending = ordinal - 1
        elif token.dep_ != "det" and token.lemma_ not in nouns:
            return None
    if pending is None or marker and {"both": "and", "either": "or", "neither": "nor"}[marker] != join:
        return None
    if join == "nor" and marker != "neither":
        return None
    positions.append(pending)
    return positions, join
