from itertools import product

import pytest

from core.cognition.floor_classes import OpenFloorProgram, classify_floor_program, observe_floor_result
from core.cognition.integer_possibilities import IntegerPossibilities
from core.cognition.the_floor_she_stands_on import A, BELOW, IF, L, N, V, Y


def test_a_floor_observation_restricts_a_huge_domain_without_materializing_it():
    extent = 10**30
    worlds = IntegerPossibilities({"level": range(0, extent, 2), "source": range(extent)})
    test = OpenFloorProgram.from_expression(BELOW(V("level"), N(10)), ("level", "source"))
    reading = observe_floor_result(worlds, test, 1, because="A bounded level was observed", max_cells=4)
    assert reading.complete
    assert worlds.count() == 5 * extent
    assert worlds.count(level=8) == extent
    assert worlds.count(level=10) == 0
    assert worlds.term_count == 2
    assert len(worlds.refutations) == 1 and not worlds.deferred


def test_overlapping_progressions_preserve_correlations_with_other_axes():
    domain = {"position": range(-43, 89, 3), "mode": range(4)}
    worlds = IntegerPossibilities(domain)
    exclusions = [
        ({"position": range(-30, 60, 7), "mode": range(1, 4)}, "first observation"),
        ({"position": range(80, -50, -4), "mode": range(0, 3)}, "second observation"),
        ({"mode": {2}}, "third observation"),
    ]
    allowed = set(product(*domain.values()))
    for axes, reason in exclusions:
        expected = {
            pair for pair in allowed
            if not all(value in axes[name] for name, value in zip(domain, pair, strict=True) if name in axes)
        }
        assert worlds.exclude_products(((axes, reason),)) == len(allowed) - len(expected)
        allowed = expected
        assert worlds.count() == len(allowed)
        assert all(worlds.count(mode=mode) == sum(m == mode for _, m in allowed) for mode in domain["mode"])
    assert worlds.exclude_products(exclusions) == 0
    assert all(worlds.count(position=x, mode=y) == int((x, y) in allowed) for x, y in product(*domain.values()))


def test_an_unrepresentable_exclusion_leaves_the_remaining_space_unchanged():
    worlds = IntegerPossibilities({"level": range(10**24)}, max_terms=1)
    assert worlds.exclude_products((({"level": range(0, 10**24, 5)}, "multiples of five were ruled out"),)) == 0
    assert worlds.count() == 10**24
    assert worlds.count(level=5) == 1
    assert not worlds.refutations and len(worlds.deferred) == 1


def test_a_metered_slice_distinguishes_unread_worlds_from_a_proved_empty_slice():
    extent = 10**32
    worlds = IntegerPossibilities({"max_work": range(3), "sample": range(extent)})
    worlds.exclude_products((({"max_work": range(1, 2)}, "refuted interval"),))

    assert worlds.count_within(1, max_work=1) == (None, 0)
    assert worlds.count_within(6, max_work=1) == (0, 6)
    assert worlds.count_within(6, max_work=2) == (extent, 6)
    assert worlds.conditioned_within({"max_work": 2}, max_work=1) == (None, 0)
    observed, work = worlds.conditioned_within({"max_work": 2}, max_work=10)
    assert observed is not None and work == 10 and observed.count() == extent
    assert observed.unknowns["sample"] is worlds.unknowns["sample"]
    observed.exclude_products((({}, "new observation in the snapshot"),))
    assert worlds.count() == 2 * extent


@pytest.mark.parametrize("axis, exclude", [(range(2), {0, 1}), (range(2, 3), range(2, 5))])
def test_equal_integer_sets_cancel_the_same_product_at_the_term_limit(axis, exclude):
    worlds = IntegerPossibilities({"position": axis, "other": range(10**30)}, max_terms=1)
    population = worlds.count()

    assert worlds.exclude_products((({"position": exclude}, "proved impossible"),)) == population
    assert worlds.count() == worlds.term_count == 0
    assert len(worlds.refutations) == 1 and not worlds.deferred


def test_uncomputed_floor_classes_stay_possible():
    worlds = IntegerPossibilities({"level": range(10**24)})
    test = OpenFloorProgram.from_expression(BELOW(V("level"), N(10)), ("level",))
    reading = observe_floor_result(worlds, test, 1, because="Verified reading", fuel=1)
    assert not reading.complete
    assert worlds.count() == 10**24 and not worlds.refutations


def test_a_second_floor_observation_spends_its_cell_budget_only_on_possible_branches():
    end = 10**30
    axes = {"level": range(end), "source": range(end)}
    worlds = IntegerPossibilities(axes)
    scope = ("level", "source")
    guard = BELOW(V("level"), N(10))
    observe_floor_result(worlds, OpenFloorProgram.from_expression(guard, scope), 1, because="verified initial reading")

    diverges = Y("recur", L("x", A(V("recur"), V("x"))))
    check = OpenFloorProgram.from_expression(IF(guard, N(7), A(diverges, N(0))), scope)
    unconditioned = classify_floor_program(check, axes, fuel=200, max_cells=1)
    assert not unconditioned.complete

    retained = observe_floor_result(worlds, check, 7, because="second reading", fuel=200, max_cells=1)
    assert retained.complete
    assert retained.counts == ((7, 10 * end),)
    assert retained.steps < 200 and retained.restriction_terms > 0
    assert len(worlds.refutations) == 1


def test_constant_class_counts_only_worlds_that_survived_correlated_refutations():
    worlds = IntegerPossibilities({"x": range(10), "y": range(10)})
    worlds.exclude_products((({"x": range(3), "y": range(5, 10)}, "ruled out by measurement"),))
    check = OpenFloorProgram.from_expression(N(4), ("x", "y"))
    retained = classify_floor_program(check, worlds, max_cells=1)
    assert retained.counts == ((4, 85),)

    worlds.exclude_products((({}, "independent contradictory measurement"),))
    empty = classify_floor_program(check, worlds, max_cells=1)
    assert empty.complete and empty.counts == () and empty.steps == 0


@pytest.mark.parametrize("fuel, visits", [(1, 0), (7, 1)])
def test_the_floor_meters_restrictions_before_visiting_signed_products(monkeypatch, fuel, visits):
    worlds = IntegerPossibilities({"x": {0, 1, 2, 3}, "y": range(10**30)})
    worlds.exclude_products((({"x": {3}}, "empirically excluded"),))
    probe = OpenFloorProgram.from_expression(V("x"), ("x",))
    count_product = worlds.count_product_within
    inspected = []

    def count(cell, *, max_work):
        count, work = count_product(cell, max_work=max_work)
        if count is not None:
            inspected.append(cell)
        return count, work

    monkeypatch.setattr(worlds, "count_product_within", count)
    partial = observe_floor_result(worlds, probe, 0, because="verified reading", fuel=fuel)
    assert not partial.complete and not partial.counts and len(partial.classes) == 1
    assert len(inspected) == visits
    assert partial.restriction_terms == visits * 2 <= partial.steps <= fuel
    assert worlds.count() == 3 * 10**30

    complete = observe_floor_result(worlds, probe, 0, because="verified reading", fuel=100)
    assert complete.complete and worlds.count() == 10**30


def test_a_broad_explicit_intersection_is_refused_before_visiting_its_members(monkeypatch):
    from core.cognition import integer_possibilities as possible

    worlds = IntegerPossibilities({"x": frozenset(range(10_000)), "y": range(10**30)})
    cell = (("x", frozenset(range(2_500, 5_000))),)
    intersection_size = possible._intersection_size
    visited = []

    def inspect(left, right):
        visited.append((left, right))
        return intersection_size(left, right)

    monkeypatch.setattr(possible, "_intersection_size", inspect)
    assert worlds.count_product_within(cell, max_work=10) == (None, 3)
    assert not visited
    assert worlds.count_product_within(cell, max_work=3_000) == (2_500 * 10**30, 2_503)
    assert len(visited) == 1


def test_a_measured_transition_moves_previous_refutations_into_the_new_state():
    extent = 10**30
    worlds = IntegerPossibilities({"level": range(0, extent, 2), "source": range(extent)})
    scope = ("level", "source")
    first = OpenFloorProgram.from_expression(BELOW(V("level"), N(10)), scope)
    observe_floor_result(worlds, first, 1, because="verified initial range")

    moved = worlds.affine_image({"level": (-3, 17), "source": (2, 1)})
    assert moved.count() == worlds.count() == 5 * extent
    assert moved.count(level=17, source=7) == 1
    assert moved.count(level=-13, source=7) == 0
    assert moved.count(level=11, source=6) == 0
    assert len(moved.refutations) == 1

    second = OpenFloorProgram.from_expression(BELOW(V("level"), N(0)), scope)
    result = observe_floor_result(moved, second, 1, because="verified post-transition reading")
    assert result.counts == ((0, 3 * extent), (1, 2 * extent))
    assert moved.count() == 2 * extent and worlds.count() == 5 * extent


def test_an_affine_image_refuses_a_merge_and_preserves_deferred_exclusions():
    worlds = IntegerPossibilities({"x": range(20)}, max_terms=1)
    worlds.exclude_products((({"x": range(0, 20, 2)}, "even observations do not match"),))
    with pytest.raises(ValueError, match="nonzero"):
        worlds.affine_image({"x": (0, 1)})
    shifted = worlds.affine_image({"x": (1, 9)})
    assert shifted.count() == 20
    assert shifted.deferred[0].domain == (("x", range(9, 29, 2)),)
def test_disconnected_progressions_count_and_transform_without_expanding():
    from core.cognition.integer_possibilities import IntegerPossibilities, IntegerProgressions

    bound = 10**30
    choices = IntegerProgressions((range(0, bound), range(bound + 4, 2 * bound + 4)))
    worlds = IntegerPossibilities({"state": choices})
    assert worlds.count_product((("state", range(bound - 1, bound + 5)),)) == 2
    shifted = worlds.affine_image({"state": (-1, 0)})
    reflected = shifted.unknowns["state"]
    assert -bound not in reflected and -bound - 4 in reflected and 0 in reflected
    assert shifted.count_product((("state", range(-bound - 4, -bound + 2)),)) == 2


def test_a_reset_keeps_states_with_any_surviving_predecessor():
    extent = 10**30
    worlds = IntegerPossibilities({"previous": range(2), "level": range(extent), "source": range(extent)})
    worlds.exclude_products((
        ({"previous": {0}, "level": range(3 * extent // 4)}, "first predecessor ruled out"),
        ({"previous": {1}, "level": range(extent // 4, extent)}, "second predecessor ruled out"),
    ))
    old_count = worlds.count()
    transition = worlds.transition_affine({"previous": (0, 7), "level": (-3, 11)}, max_work=500)
    assert transition.worlds is not None, transition.reason
    current = transition.worlds
    assert current.count() == extent**2 // 2
    assert current.count(previous=7, level=11, source=0) == 1
    assert current.count(previous=7, level=11 - 3 * (extent // 3), source=0) == 0
    assert current.count(previous=7, level=11 - 3 * (extent - 1), source=0) == 1
    assert worlds.count() == old_count
    assert len(worlds.refutations) == 2 and not current.refutations
    assert worlds.transition_affine({"previous": (0, 7)}, max_work=1).worlds is None
    assert worlds.project((), max_work=100).worlds.count() == 1

    worlds.exclude_products((({}, "all source states ruled out"),))
    assert worlds.project((), max_work=100).worlds.count() == 0
    assert worlds.transition_affine({"previous": (0, 7)}, max_work=100).worlds.count() == 0


def test_simultaneous_affine_routing_preserves_a_correlated_image():
    domain = {"x": range(4), "y": range(3), "z": range(5)}
    worlds = IntegerPossibilities(domain)
    worlds.exclude_products((
        ({"x": {1, 2}, "y": {1}}, "first exclusion"),
        ({"x": {0, 1}, "z": {2, 3}}, "second exclusion"),
    ))
    first = worlds.transition_affine({"x": (-2, 8)}, sources={"x": "y", "y": "x"}, max_work=200)
    assert first.worlds is not None, first.reason
    assert len(first.worlds.refutations) == 2
    assert first.worlds.count() == worlds.count()
    second = first.worlds.transition_affine(
        {"x": (0, 20), "z": (3, -1)}, sources={"y": "x", "z": "y"}, max_work=200,
    )
    assert second.worlds is not None, second.reason
    expected = {
        (20, 8 - 2 * y, 3 * x - 1)
        for x, y, z in product(*domain.values())
        if not (x in {1, 2} and y == 1) and not (x in {0, 1} and z in {2, 3})
    }
    actual = {
        (x, y, z) for x, y, z in product(*second.worlds.unknowns.values())
        if second.worlds.count(x=x, y=y, z=z)
    }
    assert actual == expected
    assert second.worlds.count() == len(expected)
    assert tuple(worlds.unknowns) == tuple(second.worlds.unknowns)
    held = worlds.transition_affine({}, sources={"x": "y"}, max_work=200)
    assert held.worlds is None and "one predecessor axis" in held.reason


def test_budgeted_refutation_charges_symbolic_work_and_never_partially_applies():
    from core.cognition.integer_possibilities import IntegerPossibilities, IntegerProgressions

    huge = 10**32
    worlds = IntegerPossibilities({"x": range(huge), "y": range(2)})
    first_half = (("x", range(huge // 2)),)
    before = worlds.retained_worlds_key()
    refused = worlds.exclude_product_within(first_half, "measured restriction", max_work=1)
    assert refused.reason and refused.removed == 0 and refused.work == 0
    assert worlds.retained_worlds_key() == before

    cut = worlds.exclude_product_within(first_half, "measured restriction", max_work=30)
    assert not cut.reason and cut.removed == huge
    assert worlds.count() == huge
    repeated = worlds.exclude_product_within(first_half, "measured restriction", max_work=30)
    assert not repeated.reason and repeated.removed == 0
    assert worlds.count() == huge

    pieces = IntegerProgressions(tuple(range(index, index + 1) for index in range(0, 40, 2)))
    outside = (("x", pieces),)
    assert worlds.exclude_product_within(outside, "another reading", max_work=30).reason
    assert worlds.count() == huge


def test_budgeted_refutation_returns_the_capacity_limit_without_changing_the_space():
    from core.cognition.integer_possibilities import IntegerPossibilities

    worlds = IntegerPossibilities({"x": range(100)}, max_terms=1)
    before = worlds.retained_worlds_key()
    cut = worlds.exclude_product_within((("x", range(0, 100, 2)),), "partial reading", max_work=30)
    assert "representation budget" in cut.reason and cut.removed == 0 and cut.work > 0
    assert worlds.retained_worlds_key() == before
