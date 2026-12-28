"""Read independent uniform coordinates and replay the full event they define."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from typing import TYPE_CHECKING, Any

from core.cognition.what_a_phrase_comes_to import _Reader, words_of
from core.cognition.words_of_numbers import LeftError, State, verb_is
from core.reasoning.real_condition import real_region
from core.reasoning.tex_and_its_words import functions_named_in
from core.reasoning.uniform_affine_events import uniform_affine_probability

if TYPE_CHECKING:
    from core.cognition.drawn_at_random import Chance


@dataclass(frozen=True, slots=True)
class UniformCoordinates:
    names: tuple[Any, ...]
    bounds: tuple[tuple[Any, Any], ...]
    independent: bool


def _interval(reader: _Reader, at: int, state: State, name: Any) -> Iterator[tuple[tuple[Any, Any], int]]:
    import sympy as sp

    for condition, end, _ in reader.complement(name, at, state, after_noun=True):
        if not condition.relations or condition.tests:
            continue
        domain = real_region(condition.relations, name)
        if isinstance(domain, sp.Interval) and domain.start.is_Rational and domain.end.is_Rational:
            yield (domain.start, domain.end), end
    if reader.word(at).low in ("on", "in") and reader.word(at + 1).tag == "MATH":
        written = reader.word(at + 1).tex.strip()
        if written[:1] not in ("[", "(") or written[-1:] not in ("]", ")"):
            return
        found = reader.math(at + 1, state)
        if len(found) == 1 and isinstance(found[0], sp.Interval):
            interval = found[0]
            if interval.start.is_Rational and interval.end.is_Rational:
                yield (interval.start, interval.end), at + 2
            return
        values = found[0] if len(found) == 1 and isinstance(found[0], tuple) else found
        if len(values) == 2 and all(isinstance(edge, sp.Rational) for edge in values) and values[0] < values[1]:
            yield (values[0], values[1]), at + 2


def _distribution(reader: _Reader) -> Iterator[tuple[UniformCoordinates, int]]:
    state = State()
    begins = int(reader.word(0).low in ("let", "given", "suppose", "assume", "if"))
    begins += int(reader.said(begins, "that"))
    for names, end, after in reader.listed(begins, state):
        if not 1 <= len(names) <= 2 or len(set(names)) != len(names) or any(not getattr(v, "is_Symbol", False) for v in names):
            continue
        step = end + int(reader.word(end).lemma == "be")
        uniform = independent = relation = False
        while (word := reader.word(step)).tag != "END":
            if word.low in ("uniform", "uniformly"):
                uniform = True
            elif word.low in ("independent", "independently"):
                independent = True
            elif word.tag in ("VBN", "VBP", "VBZ", "VBG") and any(
                verb_is(word.lemma, root) for root in ("draw", "choose", "sample", "distribute", "pick")
            ):
                relation = True
            elif word.low == "and" and reader.word(step + 1).low in ("independent", "independently", "uniform", "uniformly"):
                pass
            else:
                break
            step += 1
        if not uniform or not (step > end and (relation or reader.word(end).lemma == "be")):
            continue
        for edges, stop in _interval(reader, step, after, names[0]):
            yield UniformCoordinates(names, (edges,) * len(names), independent), stop


def _events(reader: _Reader, start: int, stop: int) -> Iterator[Any]:
    import sympy as sp

    terms = type(reader)(reader.words[start:stop], reader.functions)
    ways = tuple(islice(terms.clauses(0, State()), 17))
    if len(ways) > 16:
        raise LeftError("the event grammar did not finish enumerating its readings")
    for condition, end, _ in ways:
        if end == len(terms.words) and condition.relations and not condition.tests:
            yield sp.And(*condition.relations)


def _asked(reader: _Reader) -> Iterator[tuple[Any, Any]]:
    # Identify a question's projection before reading its event as a clause.
    at = next((i for i, word in enumerate(reader.words) if word.lemma in ("probability", "chance")), None)
    if at is None:
        return
    prefix = tuple(word.low for word in reader.words[:at])
    if not prefix or prefix[0] not in ("what", "find", "compute", "calculate", "determine"):
        return
    if any(word.tag not in ("WP", "VBZ", "VBP", "VB", "DT") for word in reader.words[:at]):
        return
    start, end = at + 1, reader._ends()
    start += int(reader.said(start, "that"))
    splits = [i for i in range(start + 1, end) if reader.said(i, "given", "that")]
    if len(splits) > 1:
        return
    if not splits:
        yield from ((event, True) for event in _events(reader, start, end))
        return
    split, = splits
    given = tuple(_events(reader, split + 2, end))
    for event in _events(reader, start, split - int(reader.said(split - 1, ","))):
        for condition in given:
            yield event, condition


def asked_for_uniform(text: str, span: tuple[int, int]) -> Chance | None:
    """Every full, independently checked reading must agree on the probability."""
    from core.cognition.drawn_at_random import Chance

    try:
        rows = words_of(text)
        if not 2 <= len(rows) <= 3:
            return None
        functions = functions_named_in(text)
        declarations = [tuple(spec for spec, end in _distribution(reader) if end == reader._ends())
                        for row in rows[:-1] if (reader := _Reader(row, functions))]
        events = tuple(_asked(_Reader(rows[-1], functions)))
        if not events or not all(len(set(choices)) == 1 for choices in declarations):
            return None
        found = [choices[0] for choices in declarations]
        names = tuple(name for group in found for name in group.names)
        bounds = tuple(edges for group in found for edges in group.bounds)
        if len(names) == 2 and not all(group.independent for group in found[1:] or found):
            return None
        answers: set[Fraction] = {uniform_affine_probability(names, bounds, event, given=given) for event, given in events}
    except (LeftError, ValueError, TypeError, AttributeError, RecursionError):
        return None
    if len(answers) != 1:
        return None
    result, = answers
    measure = "length" if len(names) == 1 else "area"
    return Chance(((span, f"{result}."),), f"I divided the exact {measure} satisfying the event by the {measure} allowed by the premise.")
