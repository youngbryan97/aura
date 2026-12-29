"""Translate a complete single-coordinate counting request to an exact real root count."""
from __future__ import annotations

from typing import Any

from core.cognition.words_of_numbers import TESTS, NumberProperty, NumberSolutionSet, State, StatedNumberRelation
from core.reasoning.numbers_that_fit import Things
from core.reasoning.polynomial_fibers import real_input_count


def count_real_inputs(operand: Any, state: State) -> int | None:
    """Require explicit real scope. Every additional predicate must have a symbolic image."""
    import sympy as sp

    if isinstance(operand, NumberSolutionSet):
        if operand.direction:
            return None
        state = operand.in_state(state)
        operand = operand.domain
    if not isinstance(operand, Things) or state.figures or state.units:
        return None
    letter = operand.letter
    if set(state.things) - {letter}:
        return None
    rows = list(state.relations)
    tests = [test for keys, test in state.tests if keys <= {letter}]
    if len(tests) != len(state.tests):
        return None
    for domain in (operand, *state.things.values()):
        if (domain.letter != letter or domain.whole or domain.listed is not None or domain.many is not None
                or domain.in_a_row or domain.every != 1 or domain.goes_into is not None):
            return None
        if domain.low is not None:
            rows.append(sp.Ge(letter, domain.low))
        if domain.high is not None:
            rows.append(sp.Le(letter, domain.high))
        rows.extend(domain.said)
        tests.extend(domain.tests)
    real = False
    for test in tests:
        if isinstance(test, StatedNumberRelation):
            rows.append(test.relation)
        elif isinstance(test, NumberProperty) and test.expression == letter and test.test is TESTS["real"]:
            real = True
        else:
            return None
    if not real:
        return None
    return real_input_count(letter, tuple(dict.fromkeys(rows)), state.functions,
                            required_nonzero=state.required_nonzero)
