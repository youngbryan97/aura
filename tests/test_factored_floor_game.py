from functools import reduce
from itertools import product

import pytest

from core.cognition.factored_floor_game import FloorDecision, solve_factored_floor_game
from core.cognition.floor_classes import OpenFloorProgram
from core.cognition.the_floor_she_stands_on import IF, MINUS, N, PLUS, SAME, TIMES, V, run


@pytest.mark.parametrize("interleaved", [False, True])
def test_additive_rounds_are_discovered_from_the_payoff_term(interleaved):
    pairs = tuple((f"offer{index}", f"response{index}") for index in range(75))
    scope = tuple(name for pair in (zip(*pairs, strict=True) if interleaved else pairs) for name in pair)
    objectives = {name: objective for offer, response in pairs for name, objective in ((offer, "max"), (response, "min"))}
    decisions = [FloorDecision(name, objectives[name], (0, 1)) for name in scope]
    rewards = []
    for offer, response in pairs:
        rewards.append(IF(SAME(V(offer), N(1)), MINUS(N(3), V(response)), V(response)))
    payoff = OpenFloorProgram.from_expression(reduce(PLUS, rewards), scope)
    solved = solve_factored_floor_game(decisions, payoff, max_table_entries=230, fuel=4_500)
    assert solved.unresolved is None and solved.value == 150
    assert solved.possible_sequences == 4**75
    assert solved.payoff_evaluations == 4
    assert solved.reduction_rows == 6
    assert solved.component_reuses == 74 and solved.work < 4_500
    assert solved.largest_separator == 1
    assert solved.peak_table_entries <= 230
    play = {}
    for rule in solved.policy:
        assert set(rule.observes) <= play.keys()
        play[rule.variable] = rule.action(play)
    assert run(payoff.code, tuple(play[name] for name in reversed(scope))) == solved.value


def test_component_reuse_is_bound_to_exact_domains_and_objectives():
    names = ("first", "different_domain", "third", "different_owner")
    domains = [range(3), range(1, 4), range(3), range(3)]
    objectives = ["max", "max", "max", "min"]
    decisions = [FloorDecision(name, objective, choices)
                 for name, objective, choices in zip(names, objectives, domains, strict=True)]
    payoff = OpenFloorProgram.from_expression(reduce(PLUS, [TIMES(V(name), V(name)) for name in names]), names)
    result = solve_factored_floor_game(decisions, payoff)
    assert result.unresolved is None and result.value == 4 + 9 + 4 + 0
    assert result.component_reuses == 1
    assert [rule.action({}) for rule in result.policy] == [2, 3, 2, 0]


def test_component_reuse_preserves_the_values_of_fixed_observations():
    anchors, axes = ("a", "b", "c"), ("u", "v", "w")
    names = (*anchors, *axes)
    decisions = [*(FloorDecision(name, "min", (1, 2)) for name in anchors),
                 *(FloorDecision(name, "max", range(3)) for name in axes)]
    payoff = OpenFloorProgram.from_expression(
        reduce(PLUS, [TIMES(V(anchor), V(axis)) for anchor, axis in zip(anchors, axes, strict=True)]), names,
    )
    result = solve_factored_floor_game(decisions, payoff, observed_prefix=(1, 1, 2))
    assert result.unresolved is None and result.value == 8
    assert result.component_reuses == 1
    assert result.next_action((1, 1, 2)) == ("u", 2)
    assert result.next_action((1, 1, 2, 2, 2)) == ("w", 2)


def test_same_component_cannot_be_reused_after_a_new_interaction():
    names = ("p", "q", "r", "s")
    decisions = [FloorDecision(name, "max" if index % 2 == 0 else "min", range(3))
                 for index, name in enumerate(names)]
    terms = [SAME(V("p"), V("q")), SAME(V("r"), V("s")), TIMES(V("q"), V("r"))]
    payoff = OpenFloorProgram.from_expression(reduce(PLUS, terms), names)
    actual = solve_factored_floor_game(decisions, payoff)
    expected = max(min(max(min(run(payoff.code, (s, r, q, p)) for s in range(3)) for r in range(3))
                       for q in range(3)) for p in range(3))
    assert actual.unresolved is None and actual.value == expected
    assert actual.component_reuses == 0


def test_registered_floor_request_exposes_compounded_component_proof():
    from core.cognition.floor_problem import FloorProblemRequest, floor_receipt_matches, solve_floor_problem
    from core.reasoning.quantified_integer_problem import read_quantified_integer_problem

    said = "max a in [0, 3] min b in [0, 3] max c in [0, 3] min d in [0, 3]: a*b+c*d"
    raw = read_quantified_integer_problem(said)
    assert raw is not None
    request = FloorProblemRequest.model_validate(raw)
    receipt = solve_floor_problem(request)
    assert floor_receipt_matches(receipt, request)
    assert receipt["status"] == "proved" and receipt["value"] == 0
    assert receipt["component_reuses"] == 1 and receipt["payoff_evaluations"] == 10
    assert receipt["possible_sequences"] == str(4**4)


def test_coupled_decisions_preserve_adversarial_order():
    first = FloorDecision("first", "max", range(2))
    second = FloorDecision("second", "min", range(2))
    payoff = OpenFloorProgram.from_expression(SAME(V("first"), V("second")), ("first", "second"))
    ordinary = solve_factored_floor_game((first, second), payoff)
    reversed_order = solve_factored_floor_game((second, first), payoff)
    assert ordinary.value == 0
    assert reversed_order.value == 1
    assert ordinary.policy[1].action({"first": 0}) == 1
    assert ordinary.policy[1].action({"first": 1}) == 0
    assert ordinary.next_action((0,)) == ("second", 1)
    assert ordinary.next_action((1,)) == ("second", 0)
    assert ordinary.next_action((1, 0)) is None
    with pytest.raises(ValueError, match="outside the decision domain"):
        ordinary.next_action((2,))
    assert reversed_order.policy[1].action({"second": 0}) == 0
    assert reversed_order.policy[1].action({"second": 1}) == 1


@pytest.mark.parametrize("expand", [False, True])
def test_a_large_final_axis_is_eliminated_against_each_admitted_prior_choice(expand):
    target = PLUS(N(10**24), TIMES(N(3), V("first")))
    choice = V("response")
    offset = MINUS(choice, target)
    square = (PLUS(MINUS(TIMES(choice, choice), TIMES(N(2), TIMES(choice, target))), TIMES(target, target))
              if expand else TIMES(offset, offset))
    reward = PLUS(square, V("first"))
    payoff = OpenFloorProgram.from_expression(reward, ("first", "response"))
    early = FloorDecision("first", "max", range(-1, 2))
    late = FloorDecision("response", "min", range(0, 10**26))

    solved = solve_factored_floor_game((early, late), payoff, fuel=2000, max_table_entries=16)
    assert solved.unresolved is None and solved.value == 1
    assert solved.possible_sequences == 3 * 10**26
    assert solved.largest_separator == 1 and solved.peak_table_entries <= 16
    assert solved.payoff_evaluations < 30
    for first in early.choices:
        assert solved.next_action((first,)) == ("response", 10**24 + 3 * first)
    assert solved.next_action(()) == ("first", 1)


def test_an_oversized_coupling_of_individually_small_axes_uses_the_exact_conditional_table():
    allocation, response = V("allocation"), V("response")
    target = PLUS(N(40), TIMES(N(8), allocation))
    reward = PLUS(
        MINUS(TIMES(response, response), TIMES(N(2), TIMES(response, target))),
        PLUS(TIMES(target, target), allocation),
    )
    payoff = OpenFloorProgram.from_expression(reward, ("allocation", "response"))
    choices = (FloorDecision("allocation", "max", range(-1, 2)),
               FloorDecision("response", "min", range(80)))

    solved = solve_factored_floor_game(choices, payoff, fuel=1800, max_table_entries=100)

    assert solved.value == 1 and solved.unresolved is None
    assert solved.peak_table_entries < 16
    for first in choices[0].choices:
        assert solved.next_action((first,)) == ("response", 40 + 8 * first)
    assert solved.next_action(()) == ("allocation", 1)


def test_overlapping_factors_match_exhaustive_minimax():
    scope = ("allocation", "demand", "response")
    decisions = (
        FloorDecision(scope[0], "max", range(3)),
        FloorDecision(scope[1], "min", range(3)),
        FloorDecision(scope[2], "max", range(3)),
    )
    payoff = OpenFloorProgram.from_expression(
        PLUS(SAME(V(scope[0]), V(scope[2])), SAME(V(scope[1]), V(scope[2]))), scope,
    )
    exact = max(min(max(run(payoff.code, (response, demand, allocation)) for response in range(3))
                    for demand in range(3)) for allocation in range(3))
    result = solve_factored_floor_game(decisions, payoff)
    assert result.value == exact
    assert result.payoff_evaluations == 18 and result.largest_separator == 2


def test_an_oversized_factor_can_be_proved_constant_or_stay_unresolved():
    names = ("supply", "use")
    decisions = (FloorDecision(names[0], "max", range(10**30)), FloorDecision(names[1], "min", range(10**25)))
    constant = OpenFloorProgram.from_expression(MINUS(V("supply"), V("supply")), names)
    solved = solve_factored_floor_game(decisions, constant, max_table_entries=2, fuel=100)
    assert solved.value == 0 and solved.possible_sequences == 10**55
    assert solved.abstract_factors == 1 and solved.payoff_evaluations == 0
    assert solved.peak_table_entries == 2

    coupled = OpenFloorProgram.from_expression(SAME(V("supply"), V("use")), names)
    limited = solve_factored_floor_game(decisions, coupled, max_table_entries=2, fuel=100)
    assert limited.value is None and limited.policy == ()
    assert "exceeds its entry budget" in limited.unresolved


def test_nonconstant_affine_payoff_proves_a_policy_across_huge_integer_progressions():
    names = ("quantity", "adjustment", "incidental")
    quantity = range(-7, 10**36, 7)
    adjustment = range(-10**32, 20, 3)
    decisions = (FloorDecision(names[0], "max", quantity), FloorDecision(names[1], "min", adjustment),
                 FloorDecision(names[2], "max", range(-30, 10**33, 13)))
    payoff = OpenFloorProgram.from_expression(MINUS(N(13), PLUS(TIMES(V(names[0]), N(-2)), V(names[1]))), names)
    solved = solve_factored_floor_game(decisions, payoff, max_table_entries=3, fuel=200)
    assert solved.value == 13 + 2 * quantity[-1] - adjustment[-1]
    assert solved.next_action(()) == ("quantity", quantity[-1])
    assert solved.next_action((quantity[0],)) == ("adjustment", adjustment[-1])
    assert solved.next_action((quantity[0], adjustment[0])) == ("incidental", -30)
    assert solved.payoff_evaluations == 1 and solved.reduction_rows == 0
    assert solved.possible_sequences > 10**95
    assert solved.work < 200 and solved.peak_table_entries == 3


def test_coupled_payoff_uses_a_discrete_difference_proof():
    names = ("allocation", "conversion")
    allocation = range(0, 10**31)
    conversion = range(3, 10**29, 2)
    payoff = OpenFloorProgram.from_expression(TIMES(V(names[0]), V(names[1])), names)
    decisions = (FloorDecision(names[0], "max", allocation), FloorDecision(names[1], "min", conversion))
    solved = solve_factored_floor_game(decisions, payoff, fuel=500, max_table_entries=2)

    assert solved.value == allocation[-1] * 3
    assert solved.next_action(()) == ("allocation", allocation[-1])
    assert solved.next_action((allocation[5],)) == ("conversion", 3)
    assert solved.payoff_evaluations == 1 and solved.reduction_rows == 0

    crossing = (FloorDecision(names[0], "max", range(-10**31, 10**31)), decisions[1])
    limited = solve_factored_floor_game(crossing, payoff, fuel=500, max_table_entries=2)
    assert limited.unresolved and limited.value is None and not limited.policy


def test_nonmonotone_payoff_refines_around_its_integer_extremum():
    x = V("x")
    offset = N(10**15 + 1)
    score = TIMES(MINUS(x, offset), MINUS(x, offset))
    choices = range(-10**30, 10**32, 7)
    payoff = OpenFloorProgram.from_expression(score, ("x",))
    decision = FloorDecision("x", "min", choices)
    result = solve_factored_floor_game((decision,), payoff, max_table_entries=2, fuel=10_000)

    center = 10**15 + 1
    below = center - (center - choices.start) % choices.step
    expected = min((below, below + choices.step), key=lambda value: abs(center - value))
    assert result.unresolved is None
    assert result.value == (center - expected) ** 2
    assert result.next_action(()) == ("x", expected)
    assert result.payoff_evaluations <= 4
    assert result.work < 300
    limited = solve_factored_floor_game((decision,), payoff, max_table_entries=2, fuel=15)
    assert limited.unresolved and not limited.policy and limited.value is None

@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("quadratic,linear", [(-3, -5), (-2, 1), (2, 1), (1, -4), (0, 0)])
def test_polynomial_extrema_on_disconnected_progressions_match_enumeration(maximize, quadratic, linear):
    from core.cognition.floor_monotonicity import piecewise_integer_extremum
    from core.cognition.integer_possibilities import IntegerProgressions
    from core.cognition.the_floor_she_stands_on import _Meter

    choices = IntegerProgressions((range(-16, -2, 3), range(1, 28, 4)))
    x = V("x")
    payoff = OpenFloorProgram.from_expression(
        PLUS(TIMES(TIMES(N(quadratic), x), x), PLUS(TIMES(N(linear), x), V("fixed"))),
        ("fixed", "x"),
    )
    score = lambda point: quadratic * point**2 + linear * point + 3
    ranked = max if maximize else min
    winner = ranked(choices, key=score)
    solved = piecewise_integer_extremum(
        payoff, choices, name="x", fixed={"fixed": 3}, maximize=maximize, meter=_Meter(500, integer_bits=4096),
    )
    assert solved is not None
    answer, assignment, evaluations = solved
    assert (answer, assignment) == (score(winner), {"fixed": 3, "x": winner})
    assert evaluations <= 8


@pytest.mark.parametrize("linear", [0, 6])
def test_independent_huge_payoff_terms_preserve_a_coupled_game_policy(linear):
    names = ("target", "offer", "response")
    target = V(names[0])
    choices = range(-10**25, 10**27, 3)
    centre = choices[10**21]
    difference = MINUS(target, N(centre))
    quadratic = TIMES(difference, difference)
    target_cost = PLUS(quadratic, TIMES(N(linear), difference)) if linear else quadratic
    payoff = OpenFloorProgram.from_expression(PLUS(target_cost, SAME(V("offer"), V("response"))), names)
    decisions = (FloorDecision("target", "min", choices), FloorDecision("offer", "max", range(2)),
                 FloorDecision("response", "min", range(2)))

    solved = solve_factored_floor_game(decisions, payoff, fuel=1000, max_table_entries=16)
    assert solved.unresolved is None and solved.value == -(linear // 2)**2
    assert solved.next_action(()) == ("target", centre - linear // 2)
    assert solved.next_action((choices[0], 0)) == ("response", 1)
    assert solved.next_action((choices[-1], 1)) == ("response", 0)
    assert solved.payoff_evaluations <= 8


def test_algebraic_cancellation_discovers_independent_decisions_inside_a_coupled_payoff():
    from core.cognition.integer_possibilities import IntegerProgressions

    x = MINUS(V("x"), N(3))
    y = MINUS(V("y"), N(2))
    both = PLUS(x, y)
    score = MINUS(TIMES(both, both), TIMES(N(2), PLUS(TIMES(x, y), TIMES(y, y))))
    payoff = OpenFloorProgram.from_expression(score, ("x", "y"))
    xs = range(3 - 3 * 10**30, 3 * 10**30, 3)
    ys = IntegerProgressions((range(-10**31, 0, 5), range(2, 10**31, 5)))
    huge = solve_factored_floor_game((FloorDecision("x", "min", xs), FloorDecision("y", "max", ys)),
                                    payoff, max_table_entries=2, fuel=2000)
    assert huge.unresolved is None and huge.value == 0
    assert huge.payoff_evaluations == 1 and huge.possible_sequences > 10**59
    assert huge.next_action(()) == ("x", 3)
    assert huge.next_action((xs[0],)) == ("y", 2)

    small_xs, small_ys = range(-6, 4, 2), range(-5, 6, 4)
    expected = min(max(run(payoff.code, (v, u)) for v in small_ys) for u in small_xs)
    small = solve_factored_floor_game((FloorDecision("x", "min", small_xs), FloorDecision("y", "max", small_ys)),
                                     payoff, max_table_entries=2, fuel=2000)
    assert small.unresolved is None and small.value == expected


def test_high_degree_integer_extrema_cover_nonmonotone_disjoint_progressions():
    from core.cognition.floor_monotonicity import piecewise_integer_extremum
    from core.cognition.integer_possibilities import IntegerProgressions
    from core.cognition.the_floor_she_stands_on import _Meter
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    small = IntegerProgressions((range(-25, -1, 3), range(1, 35, 4)))
    for expression in ("(x*x-81)**2", "(x-2)**3*(x+6)**2", "(x*x-5*x+3)**3", "x**7 - 2*x**4"):
        payoff = compile_open_integer_expression(expression)
        assert payoff is not None
        for maximize in (False, True):
            value, witness, evaluated = piecewise_integer_extremum(
                payoff, small, maximize=maximize, meter=_Meter(50_000, integer_bits=512),
            )
            expected = min(((-1 if maximize else 1) * run(payoff.code, (x,)), x) for x in small)
            assert (value, witness["x"]) == ((-1 if maximize else 1) * expected[0], expected[1])
            assert evaluated < small.count

    n = 10**21
    payoff = compile_open_integer_expression("(x*x-81)**2")
    huge = IntegerProgressions((range(-n - 1, -2, 2), range(4, n, 3)))
    result = solve_factored_floor_game((FloorDecision("x", "min", huge),), payoff,
                                       max_table_entries=1, fuel=18_000)
    assert result.unresolved is None and result.value == 0
    assert result.next_action(()) == ("x", -9)
    assert result.payoff_evaluations < 15


def test_polynomial_normalization_recovers_independent_axes_from_nested_payoff():
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    payoff = compile_open_integer_expression("((x*x-9)**2 - (y*y-16)**4) * 1")
    domain = range(-10**22, 10**22)
    result = solve_factored_floor_game(
        (FloorDecision("x", "min", domain), FloorDecision("y", "max", domain)),
        payoff, max_table_entries=2, fuel=80_000,
    )
    assert result.unresolved is None and result.value == 0
    assert result.next_action(()) == ("x", -3)
    assert result.next_action((domain[0],)) == ("y", -4)
    assert result.payoff_evaluations == 1


def test_independent_large_axes_do_not_repeat_the_analysis_of_a_coupled_game():
    axes = tuple(f"axis_{index}" for index in range(8))
    offer, reply = "offer", "reply"
    local = [MINUS(V(name), N(index)) for index, name in enumerate(axes, 1)]
    payoff = OpenFloorProgram.from_expression(
        reduce(PLUS, (TIMES(distance, distance) for distance in local), SAME(V(offer), V(reply))),
        (*axes, offer, reply),
    )
    domain_size = 10**22
    decisions = [FloorDecision(name, "min", range(domain_size)) for name in axes]
    decisions.extend((FloorDecision(offer, "max", range(2)), FloorDecision(reply, "min", range(2))))

    result = solve_factored_floor_game(decisions, payoff, fuel=2000, max_table_entries=18)

    assert result.unresolved is None and result.value == 0
    assert result.possible_sequences == 4 * domain_size**len(axes)
    for index, name in enumerate(axes, 1):
        assert result.next_action((0,) * (index - 1)) == (name, index)
    assert result.next_action((0,) * len(axes) + (1,)) == (reply, 0)


def test_normalised_discrete_difference_proves_coupled_monotonicity():
    x, y = V("x"), V("y")
    together = PLUS(x, y)
    reward = MINUS(TIMES(together, together), PLUS(TIMES(x, x), TIMES(y, y)))
    payoff = OpenFloorProgram.from_expression(PLUS(reward, TIMES(N(2), x)), ("x", "y"))
    xs, ys = range(1, 10**25, 3), range(4, 10**18, 2)
    result = solve_factored_floor_game(
        (FloorDecision("x", "max", xs), FloorDecision("y", "min", ys)),
        payoff, max_table_entries=2, fuel=10_000,
    )

    assert result.unresolved is None and result.value == 2 * xs[-1] * (ys[0] + 1)
    assert result.next_action(()) == ("x", xs[-1])
    assert result.next_action((xs[0],)) == ("y", ys[0])



def test_a_lower_value_at_an_observed_position_replaces_the_root_value():
    names = ("offer", "reply")
    decisions = (FloorDecision("offer", "max", range(8)), FloorDecision("reply", "min", range(4)))
    payoff = OpenFloorProgram.from_expression(MINUS(TIMES(N(5), V("offer")), V("reply")), names)
    root = solve_factored_floor_game(decisions, payoff)
    current = solve_factored_floor_game(decisions, payoff, observed_prefix=(2,))
    assert root.value == 32 and current.value == 7
    assert current.possible_sequences == 4
    assert len(current.policy) == 1 and current.next_action((2,)) == ("reply", 3)
    assert current.next_action((2, 0)) is None
    with pytest.raises(ValueError, match="observed position"):
        current.next_action(())
    with pytest.raises(ValueError, match="outside the decision domain"):
        current.next_action((7,))

    terminal = solve_factored_floor_game(decisions, payoff, observed_prefix=(2, 0), max_table_entries=1)
    assert terminal.value == 10 and terminal.possible_sequences == 1 and not terminal.policy


def test_observing_an_earlier_move_settles_a_large_coupling():
    names = ("x", "y")
    domain = range(-10**25, 10**25)
    decisions = (FloorDecision("x", "max", domain), FloorDecision("y", "min", domain))
    payoff = OpenFloorProgram.from_expression(TIMES(V("x"), V("y")), names)
    assert solve_factored_floor_game(decisions, payoff, max_table_entries=2, fuel=400).unresolved
    current = solve_factored_floor_game(decisions, payoff, observed_prefix=(-2,), max_table_entries=2, fuel=400)
    assert current.unresolved is None
    assert current.value == -2 * (domain.stop - 1)
    assert current.next_action((-2,)) == ("y", domain.stop - 1)


def test_conditioning_regroups_payoff_terms_on_their_remaining_axis():
    names = ("capacity", "amount", "offer", "reply")
    quantity = MINUS(V("amount"), N(10**12))
    payoff = OpenFloorProgram.from_expression(
        PLUS(
            PLUS(TIMES(quantity, quantity), TIMES(V("capacity"), quantity)),
            SAME(V("offer"), V("reply")),
        ),
        names,
    )
    decisions = (
        FloorDecision("capacity", "max", range(-10, 10)),
        FloorDecision("amount", "min", range(10**30)),
        FloorDecision("offer", "max", range(2)),
        FloorDecision("reply", "min", range(2)),
    )
    current = solve_factored_floor_game(decisions, payoff, observed_prefix=(6,), fuel=2_000, max_table_entries=16)

    assert current.unresolved is None and current.value == -9
    assert current.next_action((6,)) == ("amount", 10**12 - 3)
    assert current.next_action((6, 10**12, 0)) == ("reply", 1)


@pytest.mark.parametrize("order,expected", [
    ("max x in {-1 <= x <= 1 and x != 0} min y in {-1 <= y <= 1 and y != 0}", -26),
    ("min y in {-1 <= y <= 1 and y != 0} max x in {-1 <= x <= 1 and x != 0}", -24),
])
async def test_written_minimax_keeps_independent_quadratic_out_of_coupled_choices(order, expected):
    from core.cognition.floor_problem import FloorProblemRequest, solve_floor_problem
    from core.reasoning.quantified_integer_problem import read_quantified_integer_problem
    from interface.routes.chat_preflight import _read_native_chat_answer

    message = f"{order} min z in [0, 10^30]: x*y + z*z - 10*z"
    raw = read_quantified_integer_problem(message)
    assert raw is not None
    request = FloorProblemRequest.model_validate({**raw, "space": 16})
    receipt = solve_floor_problem(request)
    assert receipt["status"] == "proved", receipt
    assert receipt["value"] == expected
    assert receipt["largest_separator"] == 1
    assert receipt["peak_table_entries"] <= 16
    assert receipt["payoff_evaluations"] <= 8
    assert receipt["possible_sequences"] == str(4 * (10**30 + 1))

    response = await _read_native_chat_answer(message, None, floor_only=True)
    assert response is not None and response.status == "floor_proved"
    assert f"The exact minimax value is {expected}." in response.text


def test_written_payoff_keeps_undefined_arithmetic_even_inside_zero_power():
    from core.cognition.floor_problem import FloorProblemRequest, solve_floor_problem
    from core.reasoning.arithmetic_on_the_floor import integer_expression
    from core.reasoning.quantified_integer_problem import read_quantified_integer_problem

    assert integer_expression("(3**64 + 1)**2") == (3**64 + 1)**2
    assert integer_expression("(1//0)**0") is None
    assert integer_expression("(((2**64)**64)**64) % 7") is None
    statement = "max x in [-3, 3] min y in [0, 2]: x*y + (1//0)**0"
    raw = read_quantified_integer_problem(statement)
    assert raw is not None
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "unresolved"
    assert receipt["value"] is None and receipt["next_action"] is None


def test_coupled_discrete_difference_is_proved_over_the_whole_choice_box():
    from core.cognition.floor_problem import FloorProblemRequest, solve_floor_problem
    from core.reasoning.quantified_integer_problem import read_quantified_integer_problem

    extent = 10**14
    square = extent**2
    question = (f"max y in [0,{extent}] min z in [0,{extent}] max x in [0,{extent}]: "
                f"x*({square}-{extent}*y-{extent}*z+2*y*z)+{square}*(y-z)")
    raw = read_quantified_integer_problem(question)
    receipt = solve_floor_problem(FloorProblemRequest.model_validate({**raw, "fuel": 4_000, "space": 10}))
    assert receipt["status"] == "proved", receipt
    assert receipt["value"] == extent**3 and receipt["next_action"] == ("y", extent)
    assert receipt["possible_sequences"] == str((extent + 1)**3)
    assert receipt["payoff_evaluations"] == 1 and receipt["work"] < 2_000


async def test_the_chat_floor_can_prove_the_current_turn_when_the_policy_exceeds_memory():
    from core.cognition.floor_problem import FloorProblemRequest, floor_receipt_matches, solve_floor_problem
    from core.reasoning.quantified_integer_problem import read_quantified_integer_problem
    from interface.routes.chat_preflight import _read_native_chat_answer

    message = "max x in [0,519] min y in [0,39]: x*y % 17"
    raw = read_quantified_integer_problem(message)
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)
    assert floor_receipt_matches(result, request)
    assert result["status"] == "proved" and result["proof_scope"] == "current_position"
    assert result["value"] == 0 and result["next_action"] == ("x", 0)
    assert result["payoff_evaluations"] < 600 < int(result["possible_sequences"])

    response = await _read_native_chat_answer(message, None, floor_only=True)
    assert response is not None and response.status == "floor_proved"
    assert "The exact minimax value is 0." in response.text
    assert "An optimal next choice at this position is x = 0." in response.text


@pytest.mark.parametrize("expression,fuel", [("1 // (x-y)", 5000), ("x*y % 17", 250)])
def test_turn_search_leaves_undefined_or_unfinished_payoffs_open(expression, fuel):
    from core.cognition.floor_problem import FloorProblemRequest, solve_floor_problem
    from core.reasoning.quantified_integer_problem import read_quantified_integer_problem

    raw = read_quantified_integer_problem(f"max x in [0,39] min y in [0,39]: {expression}")
    result = solve_floor_problem(FloorProblemRequest.model_validate({**raw, "fuel": fuel}))
    assert result["status"] == "unresolved"
    assert result["value"] is None and result["next_action"] is None
    assert result["work"] <= fuel


def test_current_turn_checks_every_conditional_payoff_without_a_symbolic_coverage_proof():
    from core.cognition.factored_floor_game import prove_floor_turn

    decisions = (FloorDecision("x", "max", range(2)), FloorDecision("y", "min", range(4)))
    x, y = V("x"), V("y")
    payoff = OpenFloorProgram.from_expression(IF(SAME(x, y), PLUS(x, N(2)), TIMES(x, y)), ("x", "y"))
    limited = solve_factored_floor_game(decisions, payoff, max_table_entries=2, fuel=1000)
    assert limited.unresolved
    proved = prove_floor_turn(limited, fuel=1000)
    assert proved.value == 0 and proved.next_action == ("x", 0)
    assert not proved.symbolic_coverage and proved.evaluated == 8 and proved.reason is None


@pytest.mark.parametrize("maximize", [False, True])
def test_current_turn_stops_when_a_choice_attains_the_bound_for_all_continuations(maximize):
    from core.cognition.floor_problem import FloorProblemRequest, solve_floor_problem
    from core.reasoning.quantified_integer_problem import read_quantified_integer_problem

    first, second = ("max", "min") if maximize else ("min", "max")
    payoff = "16 - (x*y % 17)" if maximize else "x*y % 17"
    raw = read_quantified_integer_problem(f"{first} x in [0,10000000000000000] {second} y in [0,39]: {payoff}")
    result = solve_floor_problem(FloorProblemRequest.model_validate({**raw, "fuel": 5000, "space": 2}))

    assert result["status"] == "proved" and result["proof_scope"] == "current_position"
    assert result["value"] == (16 if maximize else 0)
    assert result["next_action"] == ("x", 0)
    assert result["state_search"]["payoff_coverage"] == "symbolic"
    assert result["payoff_evaluations"] <= 40


def test_offset_polynomial_proves_a_small_payoff_inside_its_bit_budget():
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    # The terms of the expanded polynomial exceed eight bits at the actual
    # coordinates. Each evaluation of the original payoff is small.
    choices = range(19, 22)
    decisions = (FloorDecision("x", "max", choices), FloorDecision("y", "min", choices))
    payoff = compile_open_integer_expression("(x-y)*(x+y-40)")
    assert payoff is not None
    expected = max(min(run(payoff.code, (y, x)) for y in choices) for x in choices)

    solved = solve_factored_floor_game(decisions, payoff, max_table_entries=2, fuel=1200, integer_bits=8)

    assert solved.unresolved is None and solved.value == expected == 0
    assert solved.next_action(()) == ("x", 19)
    assert all(solved.next_action((x,)) == ("y", 19) for x in choices)


@pytest.mark.parametrize("directional_cost", [0, 1])
def test_rotated_terminal_positions_share_checked_payoffs(directional_cost):
    names = ("north", "southeast", "southwest")
    a, b, c = tuple(map(V, names))
    directed_cycle = PLUS(PLUS(TIMES(TIMES(a, a), b), TIMES(TIMES(b, b), c)), TIMES(TIMES(c, c), a))
    expression = TIMES(PLUS(PLUS(a, b), c), PLUS(directed_cycle, TIMES(N(directional_cost), a)))
    payoff = OpenFloorProgram.from_expression(expression, names)
    choices = range(7)
    decisions = tuple(FloorDecision(name, objective, choices)
                      for name, objective in zip(names, ("max", "min", "max"), strict=True))

    def value(a, b, c):
        return (a + b + c) * (a * a * b + b * b * c + c * c * a + directional_cost * a)

    expected = max(min(max(value(a, b, c) for c in choices) for b in choices) for a in choices)
    solved = solve_factored_floor_game(decisions, payoff)
    assert solved.unresolved is None and solved.value == expected
    assert solved.possible_sequences == 343
    assert solved.payoff_evaluations == (343 if directional_cost else (343 - 7) // 3 + 7)
    assert solved.symmetry_reused_rows == 343 - solved.payoff_evaluations
    for a, b in product(choices, repeat=2):
        expected_c = max(choices, key=lambda c: value(a, b, c))
        assert solved.next_action((a, b)) == ("southwest", expected_c)


@pytest.mark.parametrize("directional_cost", [0, 1])
def test_independent_sign_flips_share_payoff_without_losing_original_policy(directional_cost):
    names = ("x", "y", "z")
    a, b, c = (TIMES(V(name), V(name)) for name in names)
    interaction = PLUS(PLUS(TIMES(a, b), TIMES(b, c)), TIMES(a, c))
    gap = MINUS(PLUS(interaction, TIMES(N(directional_cost), V("x"))), N(15))
    payoff = OpenFloorProgram.from_expression(MINUS(N(0), TIMES(gap, gap)), names)
    xs, ys, zs = map(lambda radius: range(-radius, radius + 1), (2, 3, 4))
    decisions = tuple(FloorDecision(name, direction, axis) for name, direction, axis in
                      zip(names, ("max", "min", "max"), (xs, ys, zs), strict=True))

    def value(x, y, z):
        return -(x**2 * y**2 + y**2 * z**2 + x**2 * z**2 + directional_cost * x - 15)**2

    solved = solve_factored_floor_game(decisions, payoff, fuel=100_000)

    expected = max(min(max(value(x, y, z) for z in zs) for y in ys) for x in xs)
    assert solved.unresolved is None and solved.value == expected
    assert solved.possible_sequences == 315
    assert solved.payoff_evaluations == (5 if directional_cost else 3) * 4 * 5
    assert solved.symmetry_reused_rows == 315 - solved.payoff_evaluations
    for x, y in product(xs, ys):
        assert solved.next_action((x, y)) == ("z", max(zs, key=lambda z: value(x, y, z)))


@pytest.mark.parametrize(("bias", "missing", "x_representatives"), [
    (0, False, 3), (1, False, 6), (0, True, 5),
])
def test_shifted_reflections_reuse_payoffs_only_when_support_and_value_agree(bias, missing, x_representatives):
    from core.cognition.factored_floor_game import prove_floor_turn

    names = ("x", "y", "z")
    offsets = (25, -9, 44)
    centered = tuple(MINUS(TIMES(N(2), V(name)), N(offset))
                     for name, offset in zip(names, offsets, strict=True))
    a, b, c = (TIMES(axis, axis) for axis in centered)
    interaction = PLUS(PLUS(TIMES(a, b), TIMES(b, c)), TIMES(a, c))
    gap = MINUS(PLUS(interaction, TIMES(N(bias), V("x"))), N(100))
    payoff = OpenFloorProgram.from_expression(MINUS(N(0), TIMES(gap, gap)), names)
    xs = range(10, 16) if not missing else (10, 11, 13, 14, 15)
    ys, zs = range(-7, -1), range(19, 26)
    decisions = tuple(FloorDecision(name, objective, choices) for name, objective, choices in
                      zip(names, ("max", "min", "max"), (xs, ys, zs), strict=True))

    def value(x, y, z):
        a, b, c = ((2 * coordinate - offset) ** 2 for coordinate, offset in zip((x, y, z), offsets, strict=True))
        return -(a * b + b * c + a * c + bias * x - 100) ** 2

    solved = solve_factored_floor_game(decisions, payoff, fuel=500_000)
    assert solved.unresolved is None
    assert solved.value == max(min(max(value(x, y, z) for z in zs) for y in ys) for x in xs)
    assert solved.payoff_evaluations == x_representatives * 3 * 4
    assert solved.symmetry_reused_rows == len(xs) * len(ys) * len(zs) - solved.payoff_evaluations
    for x, y in product(xs, ys):
        assert solved.next_action((x, y)) == ("z", max(zs, key=lambda z: value(x, y, z)))

    open_game = solve_factored_floor_game(decisions, payoff, max_table_entries=1, fuel=500_000)
    assert open_game.unresolved
    for proof in (prove_floor_turn(open_game, fuel=500_000),
                  prove_floor_turn(open_game, fuel=500_000, max_cache_entries=0)):
        assert proof.reason is None and proof.value == solved.value and proof.next_action == solved.next_action(())


def test_only_orbit_payoffs_are_held_when_a_dense_factor_cannot_fit():
    names = ("a", "b", "c")
    a, b, c = map(V, names)
    cyclic = PLUS(PLUS(TIMES(TIMES(a, a), b), TIMES(TIMES(b, b), c)), TIMES(TIMES(c, c), a))
    gap = MINUS(cyclic, N(18))
    payoff = OpenFloorProgram.from_expression(MINUS(N(0), TIMES(gap, gap)), names)
    choices = frozenset(range(7))
    decisions = tuple(FloorDecision(name, objective, choices)
                      for name, objective in zip(names, ("max", "min", "max"), strict=True))
    dense = solve_factored_floor_game(decisions, payoff, max_table_entries=1_000, fuel=100_000)
    compact = solve_factored_floor_game(decisions, payoff, max_table_entries=230, fuel=100_000)
    assert compact.unresolved is None and compact.value == dense.value == -36
    assert compact.payoff_evaluations == dense.payoff_evaluations == 119
    assert compact.peak_table_entries == 217 < dense.peak_table_entries
    assert compact.symmetry_reused_rows == dense.symmetry_reused_rows == 224
    for prefix in ((), *((value,) for value in range(7)), *product(range(7), repeat=2)):
        assert compact.next_action(prefix) == dense.next_action(prefix)

    # A directional term without the same symmetry cannot get space credit.
    changed = MINUS(PLUS(cyclic, a), N(18))
    asymmetric = OpenFloorProgram.from_expression(MINUS(N(0), TIMES(changed, changed)), names)
    held = solve_factored_floor_game(decisions, asymmetric, max_table_entries=230, fuel=100_000)
    assert held.unresolved and held.value is None


def test_rotational_payoff_reuse_preserves_limits_on_original_intermediates():
    names = ("a", "b")
    a, b = tuple(map(V, names))
    # The mathematical payoff is zero everywhere. The admitted expression can
    # still fail to form its square at one image of a candidate orbit.
    square = TIMES(a, a)
    payoff = OpenFloorProgram.from_expression(MINUS(square, square), names)
    decisions = tuple(FloorDecision(name, "max", (0, 16)) for name in names)
    solved = solve_factored_floor_game(decisions, payoff, integer_bits=8)
    assert solved.unresolved and "integer" in solved.unresolved


def test_a_distinguished_axis_leaves_the_other_two_axes_exchangeable():
    names = ("left", "right", "height")
    a, b, c = map(V, names)
    expression = TIMES(PLUS(PLUS(a, b), c), PLUS(TIMES(a, b), TIMES(N(2), TIMES(c, c))))
    payoff = OpenFloorProgram.from_expression(expression, names)
    choices = range(7)
    decisions = tuple(FloorDecision(name, objective, choices)
                      for name, objective in zip(names, ("max", "min", "max"), strict=True))

    def value(a, b, c):
        return (a + b + c) * (a * b + 2 * c * c)

    solved = solve_factored_floor_game(decisions, payoff)
    assert solved.unresolved is None
    assert solved.value == max(min(max(value(a, b, c) for c in choices) for b in choices) for a in choices)
    assert solved.payoff_evaluations == (343 - 49) // 2 + 49
    assert solved.symmetry_reused_rows == 343 - solved.payoff_evaluations
    for a, b in product(choices, repeat=2):
        expected = max(choices, key=lambda c: value(a, b, c))
        assert solved.next_action((a, b)) == ("height", expected)


def test_current_position_search_reuses_only_proved_exchangeable_histories():
    from core.cognition.factored_floor_game import prove_floor_turn

    names = ("north", "east", "south", "west")
    a, b, c, d = map(V, names)
    balance = MINUS(TIMES(PLUS(a, b), PLUS(c, d)), N(7))
    payoff = OpenFloorProgram.from_expression(MINUS(N(0), TIMES(balance, balance)), names)
    decisions = tuple(FloorDecision(name, objective, range(5))
                      for name, objective in zip(names, ("max", "min", "max", "min"), strict=True))
    limited = solve_factored_floor_game(decisions, payoff, max_table_entries=1, fuel=100_000)
    assert limited.unresolved

    baseline = prove_floor_turn(limited, fuel=100_000, max_cache_entries=0)
    compressed = prove_floor_turn(limited, fuel=100_000)
    assert baseline.reason is None and compressed.reason is None
    assert compressed.value == baseline.value
    assert compressed.next_action == baseline.next_action
    assert compressed.equivalent_positions_reused > 0
    assert compressed.evaluated < baseline.evaluated

    # The proof scope includes the observed prefix and cannot exchange an
    # already observed choice with a later decision.
    observed = solve_factored_floor_game(decisions, payoff, observed_prefix=(4,), max_table_entries=1, fuel=100_000)
    baseline = prove_floor_turn(observed, fuel=100_000, max_cache_entries=0)
    compressed = prove_floor_turn(observed, fuel=100_000)
    assert compressed.reason is None and compressed.value == baseline.value
    assert compressed.next_action == baseline.next_action


def test_current_position_search_reuses_proved_cycles_that_fix_the_future():
    from core.cognition.factored_floor_game import prove_floor_turn

    names = ("a", "b", "c")
    a, b, c = map(V, names)
    cyclic = PLUS(PLUS(TIMES(TIMES(a, a), b), TIMES(TIMES(b, b), c)), TIMES(TIMES(c, c), a))
    gap = MINUS(cyclic, N(4))
    payoff = OpenFloorProgram.from_expression(MINUS(N(0), TIMES(gap, gap)), names)
    decisions = tuple(FloorDecision(name, objective, range(4))
                      for name, objective in zip(names, ("max", "min", "max"), strict=True))
    open_game = solve_factored_floor_game(decisions, payoff, max_table_entries=1, fuel=100_000)
    assert open_game.unresolved
    plain = prove_floor_turn(open_game, max_cache_entries=0, fuel=100_000)
    reused = prove_floor_turn(open_game, fuel=100_000)
    assert plain.reason is None and reused.reason is None
    assert (reused.value, reused.next_action) == (plain.value, plain.next_action)
    assert reused.equivalent_positions_reused > 0 and reused.evaluated < plain.evaluated


def test_cyclic_cache_keys_distinguish_coupled_rotations_with_shared_periods():
    from itertools import product

    from core.cognition.floor_symmetry import coordinate_cycles, cyclic_payoff_key, payoff_orbit
    from core.cognition.the_floor_she_stands_on import _Meter

    # Each half can locally rotate into the same arrangement. The joint
    # rotation must preserve their relative phase, even when either half repeats.
    permutation = (1, 2, 3, 0, 5, 6, 7, 4)
    decomposition = coordinate_cycles(permutation)
    keyed = {}
    for point in product((0, 1), repeat=len(permutation)):
        least = min(payoff_orbit(point, (permutation,), meter=_Meter(1_000)))
        key = cyclic_payoff_key(point, decomposition, meter=_Meter(1_000))
        assert keyed.setdefault(key, least) == least
    assert len(keyed) == len(set(keyed.values()))


def test_large_coprime_rotation_key_visits_coordinates_instead_of_group_elements():
    from core.cognition.floor_symmetry import coordinate_cycles, cyclic_payoff_key, payoff_orbit
    from core.cognition.the_floor_she_stands_on import _Meter

    permutation = (1, 2, 0, 4, 5, 6, 7, 3, 9, 10, 11, 12, 13, 14, 8)
    initial = tuple(range(len(permutation) - 1, -1, -1))
    rotated = tuple(initial[i] for i in permutation)
    regular, compact = _Meter(1_000), _Meter(1_000)
    assert len(tuple(payoff_orbit(initial, (permutation,), meter=regular))) == 105
    decomposition = coordinate_cycles(permutation)
    key = cyclic_payoff_key(initial, decomposition, meter=compact)
    assert compact.used < regular.used
    assert key == cyclic_payoff_key(rotated, decomposition, meter=_Meter(1_000))


def test_current_position_search_can_attain_a_bound_before_trying_symmetry(monkeypatch):
    from core.cognition import factored_floor_game as floor

    names = tuple("abcdef")
    widths = (3, 2, 2, 3, 2, 4)
    decisions = tuple(FloorDecision(name, "min", range(width)) for name, width in zip(names, widths, strict=True))
    terms = [PLUS(x, TIMES(x, x)) for x in map(V, names)]
    gap = MINUS(reduce(PLUS, terms, N(0)), N(16))
    payoff = OpenFloorProgram.from_expression(MINUS(N(0), TIMES(gap, gap)), names)
    game = solve_factored_floor_game(decisions, payoff, fuel=100_000, max_table_entries=1)
    assert game.unresolved

    plain = floor.prove_floor_turn(game, max_cache_entries=0, fuel=100_000)
    assert plain.reason is None and plain.value == -256

    def unnecessary(*_args, **_kwargs):
        pytest.fail("the exact root bound should settle the first action before symmetry discovery")

    monkeypatch.setattr(floor, "proved_payoff_symmetries", unnecessary)
    settled = floor.prove_floor_turn(game, fuel=plain.work)
    assert settled == plain
