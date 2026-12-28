"""Resolve omitted parts of a follow-up against the last complete quantity.

A scalar answer cannot tell us what it was computed from. Keep the constituent
before evaluation. For a new case, rebuild it from the shared declarations.
For a changed argument or operation, retain its complementary constituent.
Every candidate goes through the original value grammar and domain checks.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from core.cognition.words_of_numbers import State, Way, Word, is_value, operation_named

if TYPE_CHECKING:
    from core.cognition.what_a_phrase_comes_to import _Reader


def parallel_targets(reader: _Reader, start: int, end: int, state: State,
                     values: tuple[Any, ...]) -> Iterator[Way]:
    """One request can govern several independently complete noun phrases.

    A conjunction inside an operand can still have a separate reading.
    Leave both in the parse forest until agreement is checked. Demand a
    determiner or possessor on each target, so a raw list of arguments
    can never be split into a series of requests.
    """
    if reader.word(start).tag not in ("DT", "PRP$") or end <= start:
        return
    at = end + int(reader.said(end, ","))
    joined = reader.said(at, "and")
    at += int(joined)
    if at == end or reader.word(at).tag not in ("DT", "PRP$"):
        return
    if len(values) >= 8:
        return
    for other, stop, after in reader.value(at, state):
        if not is_value(other):
            continue
        result = (*values, other)
        if joined:
            yield result, stop, after
        yield from parallel_targets(reader, at, stop, after, result)


def _projection(words: Sequence[Word]) -> bool:
    """An entire operator name, including possible compound nouns."""
    start = int(bool(words) and words[0].tag == "DT")
    if len(words) <= start or any(not word.tag.startswith(("NN", "JJ")) for word in words[start:]):
        return False
    return operation_named("_".join([*(word.low for word in words[start:-1]), words[-1].lemma])) is not None


def _parallel(previous: tuple[Word, ...], fragment: tuple[Word, ...]) -> Iterator[tuple[Word, ...]]:
    """Substitute at the argument boundary of the outermost application."""
    for split, marker in enumerate(previous):
        if marker.tag not in ("IN", "WRB"):
            continue
        head = previous[:split]
        if not _projection(head):
            return
        if fragment[0].lemma == marker.lemma:
            yield (*head, *fragment)
        if _projection(fragment):
            yield (*fragment, *previous[split:])
        return


def _variables(base: State, case: State) -> frozenset:
    """The interface of the local premises, excluding earlier declarations."""
    return frozenset().union(
        *(row.free_symbols for row in case.relations[len(base.relations):]),
        *(names for names, _ in case.tests[len(base.tests):]),
        set(case.things) - set(base.things),
    )


def _values(reader: _Reader, words: tuple[Word, ...], context: State) -> Iterator[State]:
    target = type(reader)(words, reader.functions)
    for value, end, after in target.value(0, context):
        if end == len(words) and is_value(value):
            yield target._keep_definedness(replace(after, asked=("value", value), focus=words), 0, end)


def continued_questions(reader: _Reader, state: State) -> Iterator[State]:
    """Complete a question fragment. All viable readings must still agree."""
    if not state.asked or state.asked[0] != "value" or not reader.words:
        return
    start = int(reader.said(0, "and"))
    fragment = tuple(reader.words[start:])
    if not fragment:
        return
    context = state.next_question()
    # An entire value may be a new projection of a group, figure or symbol.
    # A lone numeral can instead be a suggested answer.
    if fragment[0].tag in ("DT", "PRP$", "MATH") or start:
        yield from _values(reader, fragment, context)
    if not state.focus:
        return
    for projection in _parallel(state.focus, fragment):
        yield from _values(reader, projection, context)
    if state.case_base is None:
        return
    # A subordinate clause with no new question replaces the local case.
    # Its antecedent must cover exactly the same variables.
    start += int(fragment[0].tag == "WP" and fragment[0].low == "what")
    if reader.word(start).low not in ("if", "when", "given", "where", "provided"):
        return
    base = state.opening_case()
    original = _variables(base, state)
    if not original:
        return
    start += 1
    start += int(reader.said(start, "that"))
    for constraint, end, after in reader.clauses(start, base):
        if end != len(reader.words):
            continue
        local = reader._keep_definedness(after.given(constraint), start, end)
        if _variables(base, local) != original:
            continue
        for asked in _values(reader, state.focus, local):
            yield asked.under_case(base)
