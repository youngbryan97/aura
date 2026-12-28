"""Replay closed recurrences without assuming a particular family of sequence."""
from math import factorial

import pytest
import sympy as sp

from core.reasoning.exact_ground_rules import UnfinishedRule, evaluate_closed_rule


def test_two_different_recurrences_over_one_shared_evaluator():
    n, a = sp.symbols("n a")
    count, total = sp.Function("count"), sp.Function("total")
    factorial_body = sp.Piecewise((1, sp.Eq(n, 0)), (n * count(n - 1), n > 0))
    fibonacci_body = sp.Piecewise((n, sp.And(n >= 0, n < 2)), (total(n-1) + total(n-2), n >= 2))
    assert evaluate_closed_rule(count(100), {"count": ((n,), factorial_body)}) == factorial(100)
    first, second = 0, 1
    for _ in range(100):
        first, second = second, first + second
    assert evaluate_closed_rule(total(100), {"total": ((n,), fibonacci_body)}) == first
    shifted = sp.Piecewise((a, sp.Eq(n, 0)), (total(a, n-1) + 3, n > 0))
    assert evaluate_closed_rule(total(13, 70), {"total": ((a, n), shifted)}) == 223


def test_only_the_selected_branch_runs_and_the_same_active_call_cannot_repeat():
    n = sp.Symbol("n")
    f, g = sp.Function("f"), sp.Function("g")
    body = sp.Piecewise((7, sp.Eq(n, 0)), (g(n), n > 0))
    rules = {"f": ((n,), body), "g": ((n,), f(n))}
    assert evaluate_closed_rule(f(0), rules) == 7
    with pytest.raises(UnfinishedRule):
        evaluate_closed_rule(f(1), rules)
    with pytest.raises(UnfinishedRule):
        evaluate_closed_rule(f(-1), rules)


def test_the_budget_and_open_or_unrelated_inputs_have_distinct_outcomes():
    n = sp.Symbol("n")
    f = sp.Function("f")
    rules = {"f": ((n,), sp.Pow(3, n, evaluate=False))}
    assert evaluate_closed_rule(f(n), rules) is None
    assert evaluate_closed_rule(sp.Integer(9), rules) is None
    with pytest.raises(UnfinishedRule):
        evaluate_closed_rule(f(10**6), rules)
