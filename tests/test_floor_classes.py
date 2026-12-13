from __future__ import annotations

import itertools
import json

import pytest

from core.cognition.floor_classes import (
    OpenFloorProgram,
    bound_integer_floor_program,
    classify_floor_program,
    classify_numbered_world,
    compare_floor_programs,
    observe_floor_result,
    require_numbered_world_result,
)
from core.cognition.the_floor_she_stands_on import A, BELOW, FST, IF, L, LET, N, PLUS, QUOTE, SAME, TIMES, V, Y, Code, run, steps_taken
from core.cognition.what_a_small_world_comes_to import HERS, worked_out_by_number
from core.cognition.what_could_still_be import WhatCouldStillBe


def test_a_branch_result_applies_to_every_unread_input_value():
    code = OpenFloorProgram.from_expression(IF(SAME(V("available"), N(0)), N(6), V("amount")), ("available", "amount", "unused"))
    inputs = {"available": [0, 1], "amount": [1, 2, 3], "unused": [-1, 1]}
    partition = classify_floor_program(code, inputs)
    assert partition.complete
    assert len(partition.classes) == 4
    assert sum(cell.size for cell in partition.classes) == 12
    for cell in partition.classes:
        assert all(run(code.code, row[::-1]) == cell.outcome for row in itertools.product(*(values for _, values in cell.domain)))
    assert partition.classes[0].size == 6
    reversed_inputs = dict(reversed(tuple(inputs.items())))
    assert classify_floor_program(code, reversed_inputs) == partition
    assert partition.counts == ((1, 2), (2, 2), (3, 2), (6, 6))


@pytest.mark.parametrize("divisor", [6, -6])
def test_exact_period_counts_whole_tiles_and_shifted_edges(divisor):
    from core.cognition.the_floor_she_stands_on import LEFTOVER

    period = abs(divisor)
    repetitions = 10**28
    first = -8
    x = range(first, first + period * repetitions + 3)
    y = range(10**10)
    program = OpenFloorProgram.from_expression(LEFTOVER(V("x"), N(divisor)), ("x", "y"))

    result = classify_floor_program(program, {"x": x, "y": y}, max_cells=period, fuel=800)

    assert result.complete and len(result.classes) == period
    extra = {(first + index) % divisor for index in range(3)}
    assert dict(result.counts) == {
        value: (repetitions + (value in extra)) * len(y) for value in dict(result.counts)
    }
    for outcome, count in result.counts:
        assert count > 0 and -(period - 1) <= outcome <= period - 1
    for cell in result.classes:
        axis = dict(cell.domain)["x"]
        assert axis.step == period
        assert axis[0] % divisor == axis[-1] % divisor == cell.outcome


def test_periodic_count_keeps_excluded_regions_and_coupled_residues():
    from core.cognition.integer_possibilities import IntegerPossibilities, IntegerProgressions
    from core.cognition.the_floor_she_stands_on import LEFTOVER

    x = IntegerProgressions((range(-91, -28, 7), range(3, 70, 4)))
    y = range(-12, 13, 2)
    worlds = IntegerPossibilities({"x": x, "y": y})
    removed = {"x": range(-128, 0), "y": range(0, 20)}
    worlds.exclude_products(((removed, "impossible joint reading"),))
    code = LEFTOVER(PLUS(TIMES(N(2), V("x")), V("y")), N(6))
    program = OpenFloorProgram.from_expression(code, ("x", "y"))
    expected = {0: 0, 2: 0, 4: 0}
    for a, b in itertools.product(x, y):
        if a not in removed["x"] or b not in removed["y"]:
            expected[(2 * a + b) % 6] += 1

    result = classify_floor_program(program, worlds, max_cells=9, fuel=3_000)

    assert result.complete and dict(result.counts) == expected


def test_a_computed_refutation_reaches_more_assignments_than_a_float_can_hold():
    inputs = {"capacity": [0, 1], **{f"item{i}": [0, 1] for i in range(1_040)}}
    code = OpenFloorProgram.from_expression(V("capacity"), tuple(inputs))
    possibilities = WhatCouldStillBe.of(inputs)
    assert possibilities.spread("capacity") == {0: 0.5, 1: 0.5}
    result = observe_floor_result(possibilities, code, 1, because="checked capacity", max_cells=2)
    assert result.complete
    assert result.counts == ((0, 2**1040), (1, 2**1040))
    assert possibilities.ways() == 2**1040
    assert possibilities.settled("capacity") == 1
    assert possibilities.chance_of({"item400": 0, "item200": 1}) == pytest.approx(0.25)
    restored = WhatCouldStillBe.from_record(json.loads(json.dumps(possibilities.as_record())))
    assert restored.ways() == possibilities.ways()
    impossible = {name: 0 for name in inputs}
    assert restored.why_not_these(impossible) == ["checked capacity: the program yields 0, observed 1"]
    possibilities.could_also_be("capacity", 2)
    assert possibilities.could_be("capacity") == {1, 2}


def test_a_stuck_or_unaffordable_class_stays_possible():
    diverges = Y("recur", L("x", A(V("recur"), V("x"))))
    code = OpenFloorProgram.from_expression(IF(V("selected"), A(diverges, N(0)), N(4)), ("selected",))
    possibilities = WhatCouldStillBe.of({"selected": [0, 1]})
    partition = observe_floor_result(possibilities, code, 9, because="checked output", fuel=200)
    assert not partition.complete
    assert {cell.status for cell in partition.classes} == {"computed", "fuel"}
    assert possibilities.could_be("selected") == {1}
    oversized = OpenFloorProgram.from_expression(TIMES(V("x"), V("x")), ("x",))
    [cell] = classify_floor_program(oversized, {"x": [128]}, integer_bits=8).classes
    assert cell.status == "integer_size"
    [cell] = classify_floor_program(code, {"selected": [0, 1]}, max_cells=1).classes
    assert cell.status == "cells" and cell.size == 2


def test_exact_world_results_lift_through_a_program_that_numbers_entrances():
    world = worked_out_by_number(
        3, lambda index: index, lambda index: (2,), lambda index: 1 if index == 2 else None, lambda _: HERS,
    )
    # The ordinary entrance is a move away. Completed workflows enter the
    # final situation immediately, independently of request metadata.
    entrance = OpenFloorProgram.from_expression(IF(V("complete"), N(2), N(0)), ("complete", "priority"))
    book = WhatCouldStillBe.of({"complete": [0, 1], "priority": range(50)})
    outcomes = require_numbered_world_result(book, world, entrance, (1, 0), because="require a zero-turn winning state")
    assert [(cell.forced, cell.turns, cell.entrance.size) for cell in outcomes] == [(1, 1, 50), (1, 0, 50)]
    assert book.settled("complete") == 1
    assert book.ways() == 50

    from core.cognition.integer_possibilities import IntegerPossibilities

    extent = 10**24
    implicit = IntegerPossibilities({"complete": [0, 1], "priority": range(extent)})
    require_numbered_world_result(implicit, world, entrance, (1, 0), because="require a zero-turn winning state")
    assert implicit.count() == extent
    assert implicit.count(complete=0) == 0
    assert implicit.term_count == 2

    incomplete = worked_out_by_number(
        2, lambda index: 0 if index == 0 else None, lambda _: (1,), lambda _: None, lambda _: HERS,
    )
    assert not incomplete.complete
    assert all(
        cell.forced is None
        for cell in classify_numbered_world(incomplete, entrance, {"complete": [0, 1], "priority": [0]})
    )


def test_incomplete_world_results_refute_only_impossible_classes():
    world = worked_out_by_number(
        4, lambda index: index if index < 3 else None,
        lambda index: (1, 3) if index == 0 else (3,),
        lambda index: 1 if index == 1 else None, lambda _: HERS,
    )
    assert not world.complete
    entrance = OpenFloorProgram.from_expression(V("entrance"), ("entrance", "description"))
    inputs = {"entrance": (0, 1, 2), "description": range(100)}
    possible = WhatCouldStillBe.of(inputs)
    outcomes = require_numbered_world_result(possible, world, entrance, (-1, 1), because="requires a forced loss")
    assert outcomes[0].proof.within_turns == 1 and outcomes[0].turns is None
    assert outcomes[1].turns == 0
    assert possible.settled("entrance") == 2
    assert possible.ways() == 100

    possible = WhatCouldStillBe.of(inputs)
    require_numbered_world_result(possible, world, entrance, (1, 1), because="requires a win in exactly one act")
    assert possible.could_be("entrance") == {0, 2}


def test_code_equivalence_leaves_a_concrete_counterexample_class():
    first = OpenFloorProgram.from_expression(PLUS(V("requests"), N(1)), ("requests", "verbosity"))
    second = OpenFloorProgram.from_expression(PLUS(N(1), V("requests")), ("requests", "verbosity"))
    inputs = {"requests": [0, 1, 2], "verbosity": [0, 1]}
    assert all(cell.outcome == 1 for cell in compare_floor_programs(first, second, inputs).classes)
    wrong = OpenFloorProgram.from_expression(IF(SAME(V("requests"), N(0)), N(2), PLUS(N(1), V("requests"))), ("requests", "verbosity"))
    failed = [cell for cell in compare_floor_programs(first, wrong, inputs).classes if cell.outcome == 0]
    assert len(failed) == 1
    assert dict(failed[0].domain) == {"requests": {0}, "verbosity": {0, 1}}


def test_quotation_work_counts_against_the_same_fuel_budget():
    nested = Code("a number", value=1)
    for _ in range(2000):
        nested = Code("given a thing", (nested,))
    quoted = OpenFloorProgram.from_expression(FST(QUOTE(nested)), ())
    assert classify_floor_program(quoted, {}, fuel=100).classes[0].status == "fuel"
    [cell] = classify_floor_program(quoted, {}, fuel=3000).classes
    assert cell.status == "computed"
    assert cell.outcome == run(quoted.code)


def test_one_witness_remains_one_observation_when_it_refutes_multiple_classes():
    program = OpenFloorProgram.from_expression(V("observed"), ("observed", "free"))
    possibilities = WhatCouldStillBe.of({"observed": (1, 2, 3, 4), "free": range(50)})
    observe_floor_result(possibilities, program, 1, because="independently checked result")
    assert possibilities.observed == 1
    assert len(possibilities.ruled_out) == 3
    assert {record.observation for record in possibilities.ruled_out} == {1}
    assert possibilities.ways() == 50
    possibilities.could_also_be("observed", 5)
    assert possibilities.could_be("observed") == {1, 5}


def test_a_split_reuses_the_computed_prefix_without_resetting_its_budget():
    prefix = Code("a number", value=0)
    for _ in range(150):
        prefix = Code("plus", (prefix, Code("a number", value=1)))
    program = OpenFloorProgram.from_expression(LET("prefix", prefix, PLUS(V("prefix"), V("choice"))), ("choice",))
    inputs = {"choice": range(32)}
    one_run = steps_taken(program.code, (0,))
    result = classify_floor_program(program, inputs, fuel=one_run + 32 * 10)
    assert result.complete
    assert result.counts == tuple((150 + value, 1) for value in inputs["choice"])
    assert result.steps < 2 * one_run


def test_unaffordable_snapshot_leaves_unused_fuel_visible():
    from core.cognition.the_floor_she_stands_on import BELOW, build

    names = ("choice",)
    code = build(BELOW(V("choice"), N(2)), names)
    for _ in range(10):
        code = Code("plus", (code, Code("a number", value=1)))
    result = classify_floor_program(OpenFloorProgram(code, names), {"choice": (1, 2)}, fuel=15)
    assert not result.complete
    assert result.classes[0].status == "fuel"
    assert result.steps < 15


def test_coupled_inputs_can_prove_a_constant_without_enumeration_or_a_domain():
    from core.cognition.floor_classes import prove_floor_constant
    from core.cognition.the_floor_she_stands_on import BELOW, MINUS

    x, y = V("x"), V("y")
    coupled = OpenFloorProgram.from_expression(
        IF(BELOW(PLUS(x, y), PLUS(y, PLUS(x, N(1)))), MINUS(PLUS(x, y), PLUS(y, x)), N(9)),
        ("x", "y"),
    )
    assert prove_floor_constant(coupled) == 0
    [cell] = classify_floor_program(coupled, {"x": range(5000), "y": range(5000)}, max_cells=1).classes
    assert cell.status == "computed" and cell.outcome == 0 and cell.size == 25_000_000


def test_abstraction_can_use_bounds_but_cannot_skip_an_undefined_operation():
    from core.cognition.floor_classes import prove_floor_constant
    from core.cognition.the_floor_she_stands_on import BELOW, MINUS, OVER

    inside = OpenFloorProgram.from_expression(IF(BELOW(V("x"), N(100)), N(7), N(0)), ("x",))
    assert prove_floor_constant(inside) is None
    assert classify_floor_program(inside, {"x": range(99)}, max_cells=1).counts == ((7, 99),)

    partial = OpenFloorProgram.from_expression(
        LET("unused", OVER(N(1), V("x")), MINUS(V("x"), V("x"))), ("x",),
    )
    assert prove_floor_constant(partial) is None
    [cell] = classify_floor_program(partial, {"x": range(-10, 11)}, max_cells=1).classes
    assert cell.outcome is None


def test_an_intermediate_outside_the_integer_budget_cannot_be_cancelled_away():
    from core.cognition.the_floor_she_stands_on import MINUS, _Meter

    multiplied = TIMES(V("x"), N(4))
    expression = OpenFloorProgram.from_expression(MINUS(multiplied, multiplied), ("x",))
    result = classify_floor_program(expression, {"x": range(60, 65)}, max_cells=1, integer_bits=8)
    assert not result.complete and not result.counts

    multiplied = TIMES(V("x"), V("y"))
    comparison = OpenFloorProgram.from_expression(SAME(multiplied, multiplied), ("x", "y"))
    inputs = {"x": range(60, 65), "y": range(3, 5)}
    assert bound_integer_floor_program(comparison, inputs, meter=_Meter(200, integer_bits=8)) is None
    result = classify_floor_program(comparison, inputs, max_cells=1, integer_bits=8)
    assert not result.complete and not result.counts
    assert classify_floor_program(comparison, inputs, max_cells=1, integer_bits=9).counts == ((1, 10),)


@pytest.mark.parametrize("divisors", [range(3, 7), range(-7, -3), range(9, -10, -2)])
def test_integer_quotient_and_remainder_bounds_are_sound_for_both_signs(divisors):
    from core.cognition.the_floor_she_stands_on import LEFTOVER, OVER, _Meter

    axes = {"x": range(-23, 14), "y": divisors}
    for operator in (OVER, LEFTOVER):
        term = OpenFloorProgram.from_expression(operator(V("x"), V("y")), ("x", "y"))
        bounds = bound_integer_floor_program(term, axes, meter=_Meter(100, integer_bits=8))
        assert bounds is not None
        low, high = bounds
        assert all(low <= run(term.code, (y, x)) <= high for x, y in itertools.product(*axes.values()))
        assert bound_integer_floor_program(term, axes | {"y": range(-1, 2)}, meter=_Meter(100)) is None


def test_disconnected_domains_prove_a_nonzero_product_through_a_branch():
    from core.cognition.integer_possibilities import IntegerProgressions
    from core.cognition.the_floor_she_stands_on import OVER, _Meter

    extent = 10**30
    x, y = V("x"), V("y")
    product = TIMES(x, y)
    term = OpenFloorProgram.from_expression(IF(SAME(product, N(0)), N(-1), OVER(x, product)), ("x", "y"))
    remaining = IntegerProgressions((range(-extent, 0), range(1, extent)))
    meter = _Meter(200, integer_bits=256)
    assert bound_integer_floor_program(term, {"x": remaining, "y": remaining}, meter=meter) == (-extent, extent)
    assert meter.used < 100
    assert bound_integer_floor_program(term, {"x": range(-extent, extent), "y": remaining}, meter=_Meter(200)) is None


def test_range_classes_compute_a_shared_result_without_walking_either_side():
    boundary = 10**40 + 13
    program = OpenFloorProgram.from_expression(
        IF(BELOW(V("quantity"), N(boundary)), N(0), N(1)), ("quantity", "unread"),
    )
    descending = range(2 * boundary - 1, -1, -1)
    inputs = {"quantity": descending, "unread": range(0, 10**30, 7)}
    outcome = classify_floor_program(program, inputs, fuel=100, max_cells=2)
    assert outcome.complete
    assert outcome.counts == tuple((side, boundary * ((10**30 - 1) // 7 + 1)) for side in (0, 1))
    assert outcome.steps < 100
    assert [dict(cell.domain)["quantity"] for cell in outcome.classes] == [
        range(boundary), range(boundary, 2 * boundary),
    ]


def test_range_boundaries_preserve_stride_and_strict_inequality():
    program = OpenFloorProgram.from_expression(
        IF(SAME(V("x"), N(0)), N(3), BELOW(TIMES(N(-2), V("x")), N(-3))), ("x",),
    )
    for values in (range(-999, 1000, 2), range(-1000, 1000, 2)):
        result = classify_floor_program(program, {"x": values}, fuel=200, max_cells=4)
        assert result.complete
        covered = {}
        for cell in result.classes:
            for value in dict(cell.domain)["x"]:
                assert value not in covered
                covered[value] = cell.outcome
        assert covered == {value: run(program.code, (value,)) for value in values}


def test_an_unaffordable_range_split_retains_the_entire_unresolved_domain():
    program = OpenFloorProgram.from_expression(BELOW(V("x"), N(50)), ("x",))
    [cell] = classify_floor_program(program, {"x": range(10**50)}, max_cells=1).classes
    assert cell.status == "cells" and cell.size == 10**50


def test_coupled_ranges_can_refute_equality_by_congruence():
    from core.cognition.the_floor_she_stands_on import LEFTOVER, MINUS

    x, y = V("x"), V("y")
    equal = OpenFloorProgram.from_expression(SAME(x, y), ("x", "y"))
    residue = OpenFloorProgram.from_expression(LEFTOVER(MINUS(x, y), N(4)), ("x", "y"))
    domains = {"x": range(-10**20, 10**20, 4), "y": range(-10**20 + 1, 10**20, 4)}
    count = (10**20 // 2)**2
    assert classify_floor_program(equal, domains, max_cells=1, fuel=200).counts == ((0, count),)
    assert classify_floor_program(residue, domains, max_cells=1, fuel=200).counts == ((3, count),)

    overlapping = {**domains, "y": range(-10**20, 10**20, 4)}
    result = classify_floor_program(equal, overlapping, max_cells=1, fuel=200)
    assert not result.complete and not result.counts


def test_exchangeable_corner_coordinates_cover_an_astronomical_integer_product():
    from itertools import combinations

    from core.cognition.floor_polynomial import multiaffine_box_bounds
    from core.cognition.the_floor_she_stands_on import _Meter

    width = 24
    edge = 10**32
    # Every pair contributes the same bilinear term. A corner's value
    # depends only on how many coordinates take the upper endpoint.
    form = {tuple(int(k in (i, j)) for k in range(width)): 1
            for i, j in combinations(range(width), 2)}
    meter = _Meter(3_000_000)
    total_pairs = width * (width - 1) // 2
    assert multiaffine_box_bounds(form, ((0, edge),) * width, meter=meter) == (0, total_pairs * edge**2)
    assert meter.used < 300_000


def test_reorder_preserves_binder_ownership_sharing_and_quoted_syntax():
    from core.cognition.floor_classes import reorder_floor_inputs
    from core.cognition.the_floor_she_stands_on import MINUS, OutOfFuel, _Meter, encode

    old = ("west", "north")
    new = ("north", "west")
    subtraction = MINUS(V("west"), V("north"))
    program = OpenFloorProgram.from_expression(LET("local", subtraction, MINUS(V("local"), V("west"))), old)
    rewritten = reorder_floor_inputs(program, new, meter=_Meter(100))
    assert run(program.code, (3, 20)) == run(rewritten.code, (20, 3)) == -3
    shared = OpenFloorProgram(Code("plus", (program.code, program.code)), old)
    parts = reorder_floor_inputs(shared, new, meter=_Meter(100)).code.parts
    assert parts[0] is parts[1]
    quoted = OpenFloorProgram.from_expression(QUOTE(program.code), old)
    assert encode(reorder_floor_inputs(quoted, new, meter=_Meter(100)).code) == encode(quoted.code)
    with pytest.raises(ValueError, match="permute"):
        reorder_floor_inputs(program, ("west", "east"), meter=_Meter(100))
    with pytest.raises(OutOfFuel):
        reorder_floor_inputs(program, new, meter=_Meter(1))


def test_a_coupled_comparison_proves_one_class_over_an_exactly_retained_support():
    from core.cognition.integer_possibilities import IntegerPossibilities

    extent = 10**38
    worlds = IntegerPossibilities({"spent": range(2 * extent), "reserved": range(2 * extent),
                                   "unrelated": range(extent)})
    for axis in ("spent", "reserved"):
        cut = worlds.exclude_product_within(((axis, range(extent, 2 * extent)),), "a measured cap", max_work=1000)
        assert not cut.reason
    total = PLUS(V("spent"), V("reserved"))
    guaranteed = OpenFloorProgram.from_expression(BELOW(total, N(2 * extent - 1)), ("spent", "reserved"))
    checked = classify_floor_program(guaranteed, worlds, fuel=5000, max_cells=1)
    assert checked.complete and checked.counts == ((1, extent**3),)
    assert checked.steps < 600

    can_vary = OpenFloorProgram.from_expression(BELOW(total, N(extent)), ("spent", "reserved"))
    opened = classify_floor_program(can_vary, worlds, fuel=5000, max_cells=1)
    assert not opened.complete
