"""Recover an omitted predicate from a parallel clause.

Only a complete, affirmative, literal binding licenses a gap. Its subject,
verb position, right side and end come from the successful parse. In
particular, a relation involving a multiplier, negation or comparison
cannot be shortened into an equality. Every later constituent supplies its
own subject and complement. Keep the group in order for later pronouns.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from core.cognition.number_projections import group_referent
from core.cognition.words_of_numbers import Condition, State, Way, is_value, operation_named, remainder_holds, verb_is
from core.reasoning.numbers_that_fit import Things

if TYPE_CHECKING:
    from core.cognition.what_a_phrase_comes_to import _Reader


def _join(reader: _Reader, end: int) -> int:
    at = end + int(reader.word(end).low in (",", ";"))
    return at + int(reader.said(at, "and"))


def _support(condition: Condition) -> set[Any]:
    return set().union(*(row.free_symbols for row in condition.relations),
                       *(keys for keys, _ in condition.tests))


def group_constraints(reader: _Reader, subject: Any, at: int, state: State) -> Iterator[Way]:
    """Bind one common modifier to the group it describes.

    A copula can introduce a relation directly or say something of
    each member before restricting the group jointly. Preserve both
    scopes. Require the modifier itself to account for every member.
    """
    if not isinstance(subject, tuple) or not 2 <= len(subject) <= 12:
        return
    if not all(getattr(x, "is_Symbol", False) for x in subject) or len(set(subject)) != len(subject):
        return
    names = set(subject)
    local = group_referent(state, subject)

    def linked(step: int, separate: Condition) -> Iterator[Way]:
        first = step + int(reader.said(step, ","))
        if reader.word(first).tag not in ("IN", "JJ", "RB"):
            return
        if reader.word(first).tag != "IN" and reader.word(first + 1).tag != "IN":
            return
        for joint, end, after in reader.said_after(subject, step, local):
            if after == local and _support(joint) == names:
                yield separate + joint, end, after

    yield from linked(at, Condition())
    if reader.word(at).tag == "JJ":
        for each, end, now in reader.complement(subject, at, local):
            if now == local and _support(each) == names:
                yield from linked(end, each)


def fronted_relation(reader: _Reader, at: int, state: State) -> Iterator[tuple[State, int]]:
    """Resolve a preposed relation against a subsequent domain declaration.

    Let the existing modifier grammar parse the prepositional phrase.
    The equation must bind exactly the names introduced in the clause.
    """
    if reader.word(at).tag != "IN":
        return
    for claim, end, now in reader.said_after(None, at, state):
        if not reader.said(end, ",") or now != state or not claim.relations:
            continue
        keys = _support(claim)
        if not keys or keys.intersection(state.things):
            continue
        for restrictions, stop, last in reader.domain_clause(end + 1, state):
            if keys == last.things.keys() - state.things.keys():
                yield last.holding(claim + restrictions), stop


def collective_remainders(reader: _Reader, at: int, state: State) -> Iterator[tuple[State, int]]:
    """Attach one stated result to each member of a pointwise division."""
    # Resolve the result role before attempting to read a dividend.
    # Most conditional clauses have no plural result predicate.
    results = {i for i in range(at + 1, len(reader.words) - 2)
               if reader.word(i).tag == "NNS" and reader.word(i + 1).lemma == "be"
               and operation_named(reader.word(i).lemma) == "remainder"}
    if not results:
        return
    for (members, divisor), end, now in reader._a_division(at, state, per_member=True):
        start = end + int(reader.said(end, ","))
        determiner = reader.word(start)
        if determiner.tag == "PRP$" and determiner.low != "their":
            continue
        noun = start + int(determiner.tag in ("DT", "PRP$"))
        if (noun not in results or not getattr(divisor, "is_Integer", False)
                or divisor <= 0 or len(set(members)) != len(members)
                or not all(x in now.things and now.things[x].whole for x in members)):
            continue
        for values, stop, after in reader.listed(noun + 2, now):
            final = stop + int(reader.said(stop, ","))
            if (len(values) != len(members) or after != now or not reader.said(final, "respectively")
                    or not all(x.is_Integer and 0 <= x < divisor for x in values)):
                continue
            bound = Condition()
            for member, value in zip(members, values, strict=True):
                bound += remainder_holds(member, divisor, value)
            yield group_referent(after, members).given(bound), final + 1


def _binding(reader: _Reader, subject: Any, at: int, state: State, *, domain: bool) -> Iterator[Way]:
    """Never copy a complement, including its modifiers, into the next binding."""
    import sympy as sp

    if domain:
        if subject.is_Symbol:
            for description, end, now in reader.value(at, state):
                if isinstance(description, Things):
                    yield from reader._declared_domain((subject,), description, end, now)
        return
    number, end = reader.number(at)
    if number is not None:
        yield Condition((sp.Eq(subject, number, evaluate=False),)), end, state
    elif reader.word(at).tag == "MATH":
        for value in reader.math(at, state):
            if is_value(value):
                yield Condition((sp.Eq(subject, value, evaluate=False),)), at + 1, state


def _series(reader: _Reader, end: int, predicate: int, state: State, subjects: tuple[Any, ...],
            previous: Condition, *, domain: bool = False, declaration: bool = False) -> Iterator[Way]:
    step = _join(reader, end)
    if step == end or len(subjects) >= 8:
        return
    for subject, stop, now in reader.value(step, state):
        if not is_value(subject) or not subject.free_symbols or subject in subjects or stop <= step:
            continue
        if declaration and not subject.is_Symbol:
            continue
        # Fully stated clauses already have their own conjunction grammar.
        # Declarations also permit repeating the same verb without 'let'.
        repeated = reader.word(stop).lemma == reader.word(predicate).lemma
        if repeated and not declaration:
            continue
        for cond, final, last in _binding(reader, subject, stop + int(repeated), now, domain=domain):
            members = (*subjects, subject)
            combined = previous + cond
            yield combined, final, group_referent(last, members)
            yield from _series(reader, final, predicate, last, members, combined,
                               domain=domain, declaration=declaration)


def shared_predicate(reader: _Reader, subject: Any, verb: int, condition: Condition,
                     end: int, state: State) -> Iterator[Way]:
    if _join(reader, end) == end or not is_value(subject) or not subject.free_symbols:
        return
    head = reader.word(verb)
    if head.lemma != "be" and not verb_is(head.lemma, "equal"):
        return
    # Reconstruct the literal assertion from exactly the complement span.
    # A number inside a larger relation cannot license an omitted verb.
    for direct, stop, _ in _binding(reader, subject, verb + 1, state, domain=False):
        if stop == end and direct == condition:
            yield from _series(reader, end, verb, state, (subject,), condition)
            return


def declarations(reader: _Reader, names: tuple[Any, ...], verb: int, state: State) -> Iterator[tuple[State, int]]:
    """Align parallel lists explicitly or bind each variable in its own clause."""
    import sympy as sp

    if not names or len(set(names)) != len(names):
        return
    if len(names) > 1:
        for values, end, after in reader.listed(verb + 1, state):
            final = end + int(reader.said(end, ","))
            if len(values) != len(names) or not all(map(is_value, values)) or not reader.said(final, "respectively"):
                continue
            equations = tuple(sp.Eq(name, value, evaluate=False) for name, value in zip(names, values, strict=True))
            yield group_referent(after, names).holding(Condition(equations)), final + 1
        return
    if not any(word.low in (",", ";", "and") for word in reader.words[verb + 1:]):
        return
    for domain in (False, True):
        for cond, end, after in _binding(reader, names[0], verb + 1, state, domain=domain):
            for terms, final, last in _series(reader, end, verb, after, names, cond, domain=domain, declaration=True):
                yield last.holding(terms), final
