"""Turn count phrases into a single system of simultaneous equations.

Only the syntax of the relationships is fixed. The nouns become variables,
including their modifiers. A rate, a comparison and a total can constrain
the same quantities in any order. Unread clauses invalidate the reading.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from core.reasoning.count_constraints import CountEquation, prove_count

_LIMIT = 4096
_WORD = r"[^\W\d_]+(?:[-’'][^\W\d_]+)*"
_NAME = rf"{_WORD}(?: {_WORD}){{0,3}}"
_N = r"[0-9]{1,10}"
_RESERVED = frozenset("""
    and or not no if unless where when before after then at least most only approximately about almost exactly
    each every more fewer less extra other than as per for in of out through to with without on a an the
    times twice up down by are is was were total altogether there how many
""".split())
_EACH = re.compile(rf"(?:each|every) ({_NAME}) (?:has|holds|contains|requires|uses) ({_N}) ({_NAME})")
_PER = re.compile(rf"(?:there (?:are|is) )?({_N}) ({_NAME}) (?:per|(?:in|for) each|for every) ({_NAME})")
_RATE = re.compile(rf"for every ({_N}) ({_NAME}),? there (?:are|is) ({_N}) ({_NAME})")
_DELTA = re.compile(rf"there are ({_N}) (more|fewer) ({_NAME}) than ({_NAME})")
_FACTOR = re.compile(rf"there are (twice|{_N} times) as many ({_NAME}) as ({_NAME})")
_TOTAL = re.compile(rf"the (?:total|combined) number of ({_NAME}) and ({_NAME}) is ({_N})")
_ABSOLUTE = re.compile(rf"there (?:are|is) (?:exactly )?({_N}) ({_NAME}?)(?: in total| altogether)?")
_QUERY = re.compile(rf"how many ({_NAME}?)(?: are there)?(?: in total| altogether)?")
_FOR = re.compile(rf"how many ({_NAME}?) (?:are there in|are required for|are needed for|in) ({_N}) ({_NAME})")


class CountProblem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    text: str = Field(min_length=1, max_length=_LIMIT)


@dataclass(frozen=True, slots=True)
class _Reading:
    target: str
    equations: tuple[CountEquation, ...]
    spans: tuple[tuple[int, int], ...]
    question_span: tuple[int, int]


def _name(label: str, count: int | None = None) -> str:
    if not _RESERVED.isdisjoint(label.split()):
        raise ValueError("A count name includes an unresolved qualifier.")
    if count == 1:
        from core.language.english_grammar import plural

        return plural(label)
    return label


def _pair(left: str, a: int, right: str, b: int, total: int = 0) -> CountEquation:
    if left == right or not a or not b:
        raise ValueError("A relation needs two distinct quantities and nonzero rates.")
    return CountEquation({left: a, right: b}, total)


def _premise(sentence: str) -> CountEquation:
    if match := _EACH.fullmatch(sentence):
        parent, n, item = match.groups()
        return _pair(_name(item, int(n)), 1, _name(parent, 1), -int(n))
    if match := _PER.fullmatch(sentence):
        n, item, parent = match.groups()
        return _pair(_name(item, int(n)), 1, _name(parent, 1), -int(n))
    if match := _RATE.fullmatch(sentence):
        a, left, b, right = match.groups()
        return _pair(_name(left, int(a)), int(b), _name(right, int(b)), -int(a))
    if match := _DELTA.fullmatch(sentence):
        n, direction, left, right = match.groups()
        return _pair(_name(left), 1, _name(right), -1, int(n) if direction == "more" else -int(n))
    if match := _FACTOR.fullmatch(sentence):
        factor, left, right = match.groups()
        n = 2 if factor == "twice" else int(factor.split()[0])
        return _pair(_name(left), 1, _name(right), -n)
    if match := _TOTAL.fullmatch(sentence):
        left, right, n = match.groups()
        return _pair(_name(left), 1, _name(right), 1, int(n))
    if match := _ABSOLUTE.fullmatch(sentence):
        n, label = match.groups()
        return CountEquation({_name(label, int(n)): 1}, int(n))
    raise ValueError("A statement could not be bound to a complete count relation.")


def _read(text: str) -> _Reading:
    if (not 1 <= len(text) <= _LIMIT or not text.rstrip().endswith("?")
            or text.count("?") != 1 or not 1 <= text.count(".") <= 24):
        raise ValueError("A count problem needs complete statements followed by one question.")
    spans = []
    equations = []
    start = 0
    for marker in re.finditer(r"\.", text):
        end = marker.end()
        equations.append(_premise(" ".join(text[start:end - 1].casefold().split())))
        spans.append((start, end))
        start = end
    question = " ".join(text[start:].rstrip()[:-1].casefold().split())
    if match := _FOR.fullmatch(question):
        target, n, anchor = match.groups()
        equations.append(CountEquation({_name(anchor, int(n)): 1}, int(n)))
        spans.append((start, len(text)))
    elif match := _QUERY.fullmatch(question):
        target = match[1]
    else:
        raise ValueError("The question must identify a single count.")
    target = _name(target)
    if not any(len(eq.terms) > 1 for eq in equations) or len(equations) > 24:
        raise ValueError("The question needs a bounded set of related counts.")
    connected = {target}
    for _ in equations:
        for equation in equations:
            if not connected.isdisjoint(equation.terms):
                connected.update(equation.terms)
    if any(connected.isdisjoint(eq.terms) for eq in equations):
        raise ValueError("Some quantities have no stated connection to the question.")
    return _Reading(target, tuple(equations), tuple(spans), (start, len(text)))


def read_count_relations(said: str) -> dict[str, str] | None:
    try:
        _read(said)
    except ValueError:
        return None
    return {"text": said}


def solve_count_relations(given: Mapping[str, Any]) -> tuple[str, str, str, dict]:
    evidence: dict[str, Any] = {"status": "unresolved"}
    asked = "the requested count"
    try:
        text = CountProblem.model_validate(given).text
        reading = _read(text)
        asked = f"the number of {reading.target}"
        evidence.update(
            target=reading.target, question_span=list(reading.question_span),
            relations=[{"terms": dict(eq.terms), "total": eq.total, "span": list(span)}
                       for eq, span in zip(reading.equations, reading.spans, strict=True)],
        )
        checked = prove_count(reading.equations, reading.target)
    except ValueError as exc:
        return asked, "an unresolved result", str(exc)[:240], evidence
    evidence.update(status="proved", **checked)
    values = checked["assignment"]
    others = [f"{values[name]} {name}" for name in checked["determined"] if name != reading.target]
    how = "The same relationships give " + ", ".join(others) + ". " if others else ""
    how += (f"I checked all {len(reading.equations)} relationships together. A larger or smaller "
            f"count of {reading.target} would contradict them.")
    return asked, str(checked["result"]), how, evidence
