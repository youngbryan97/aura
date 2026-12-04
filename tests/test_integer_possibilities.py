from itertools import product

from core.cognition.floor_classes import OpenFloorProgram, observe_floor_result
from core.cognition.integer_possibilities import IntegerPossibilities
from core.cognition.the_floor_she_stands_on import BELOW, V, N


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


def test_uncomputed_floor_classes_stay_possible():
    worlds = IntegerPossibilities({"level": range(10**24)})
    test = OpenFloorProgram.from_expression(BELOW(V("level"), N(10)), ("level",))
    reading = observe_floor_result(worlds, test, 1, because="Verified reading", fuel=1)
    assert not reading.complete
    assert worlds.count() == 10**24 and not worlds.refutations
