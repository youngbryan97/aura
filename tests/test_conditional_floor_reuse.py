"""Repeated subproblems can share their boundary without fixing its value."""
from functools import reduce
from itertools import product

import pytest

from core.cognition.factored_floor_game import FloorDecision, solve_factored_floor_game
from core.cognition.floor_classes import OpenFloorProgram
from core.cognition.the_floor_she_stands_on import IF, MINUS, PLUS, SAME, TIMES, N, V, run


def _game(names, terms, objectives, domains=None, **options):
    decisions = tuple(FloorDecision(name, objective, (domains or {}).get(name, (0, 1)))
                      for name, objective in zip(names, objectives, strict=True))
    payoff = OpenFloorProgram.from_expression(reduce(PLUS, terms), names)
    return solve_factored_floor_game(decisions, payoff, **options)


def _reply(root, leaf):
    return IF(SAME(V(root), N(1)), MINUS(N(3), V(leaf)), V(leaf))


def test_shared_earlier_choice_controls_the_whole_fan():
    leaves = tuple(f"y{i}" for i in range(80))
    solved = _game(("initial", *leaves), [_reply("initial", leaf) for leaf in leaves],
                   ("max", *("min" for _ in leaves)), max_table_entries=170, fuel=20_000)
    assert solved.unresolved is None and solved.value == 160
    assert solved.conditional_reuses == 79 and solved.component_reuses == 0
    assert solved.possible_sequences == 2**81
    assert solved.payoff_evaluations == 4 and solved.reduction_rows == 6
    assert solved.next_action(()) == ("initial", 1)
    for leaf, rule in zip(leaves, solved.policy[1:], strict=True):
        assert rule.variable == leaf and rule.observes == ("initial",)
        assert [rule.action({"initial": x}) for x in (0, 1)] == [0, 1]


@pytest.mark.parametrize("objectives", product(("max", "min"), repeat=4))
def test_shared_two_variable_boundary_matches_full_tree_at_every_prefix(objectives):
    names = ("a", "b", "c", "d")
    def term(leaf):
        return PLUS(TIMES(V("a"), V(leaf)), MINUS(V("b"), TIMES(V("b"), V(leaf))))

    solved = _game(names, [term("c"), term("d")], objectives)
    assert solved.unresolved is None
    assert solved.conditional_reuses == int(objectives[-1] == objectives[-2])

    def exact(prefix):
        if len(prefix) == 4:
            return run(solved.payoff.code, tuple(reversed(prefix)))
        best = min if objectives[len(prefix)] == "min" else max
        options = [exact((*prefix, n)) for n in (0, 1)]
        name, action = solved.next_action(prefix)
        assert name == names[len(prefix)] and options[action] == best(options)
        return best(options)

    assert exact(()) == solved.value


def test_same_unit_size_does_not_equate_distinct_domains_or_interactions():
    names = ("a", "b", "c", "d")
    solved = _game(names, [_reply("a", x) for x in names[1:]], ("max", "min", "min", "min"), {"c": (2, 3)})
    assert solved.conditional_reuses == 1
    assert solved.policy[2].action({"a": 1}) == 3
    assert solved.value == 4
    coupled = _game(names, [*[_reply("a", x) for x in names[1:]], TIMES(V("b"), V("d"))],
                    ("max", "min", "min", "min"))
    assert coupled.conditional_reuses == 0
    assert coupled.value == 7


def test_no_reuse_across_fixed_inputs_or_budget_shortfall():
    names = ("k", "l", "a", "b", "c")
    terms = [TIMES(PLUS(V(k), V("a")), V(leaf)) for k, leaf in (("k", "b"), ("l", "c"))]
    objectives = ("min", "min", "min", "max", "max")
    solved = _game(names, terms, objectives, observed_prefix=(0, 1))
    assert solved.value == 1 and solved.conditional_reuses == 0
    limited = _game(names, terms, objectives, observed_prefix=(1, 1), fuel=5)
    assert limited.value is None and limited.unresolved and not limited.policy


def test_registered_receipt_binds_conditional_reuse():
    from core.cognition.floor_problem import (
        FloorProblemRequest,
        floor_receipt_matches,
        solve_floor_problem,
    )
    from core.reasoning.quantified_integer_problem import read_quantified_integer_problem

    raw = read_quantified_integer_problem("max a in [0, 3] min b in [1, 3] min c in [1, 3]: a*b+a*c")
    request = FloorProblemRequest.model_validate(raw)
    receipt = solve_floor_problem(request)
    assert receipt["value"] == 6 and receipt["conditional_reuses"] == 1
    assert floor_receipt_matches(receipt, request)
    receipt["conditional_reuses"] = 2
    assert not floor_receipt_matches(receipt, request)
