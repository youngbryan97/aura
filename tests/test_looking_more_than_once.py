"""The bound for a test looked at more than once: Pocock's for looks evenly spaced, and for any looks the chance asked
for, as a walk with nothing to find shows it."""
from __future__ import annotations

import numpy as np
import pytest

from core.cognition.looking_more_than_once import the_bound

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("looks", "pocock"), [(1, 1.960), (2, 2.178), (3, 2.289), (4, 2.361), (5, 2.413)])
def test_looks_evenly_spaced_have_pococks_bound(looks, pocock):
    """Pocock (1977), table 1, one chance in twenty either way: one in forty above."""
    assert the_bound(list(range(1, looks + 1)), 0.025) == pytest.approx(pocock, abs=0.002)


def test_a_walk_with_nothing_to_find_crosses_it_as_seldom_as_asked():
    looks = np.array([250, 500, 1000, 2000])
    bound = the_bound(looks.tolist(), 0.025)
    walks = np.random.default_rng(1).standard_normal((20_000, 2000)).cumsum(axis=1)
    crossed = (walks[:, looks - 1] / np.sqrt(looks) > bound).any(axis=1).mean()
    assert crossed == pytest.approx(0.025, abs=0.004)


def test_a_smaller_chance_and_more_looks_ask_more():
    assert the_bound([1, 2, 4, 8], 0.0125) > the_bound([1, 2, 4, 8], 0.025) > the_bound([8], 0.025)


def test_a_bound_needs_looks_and_a_chance():
    with pytest.raises(ValueError):
        the_bound([], 0.025)
    with pytest.raises(ValueError):
        the_bound([1, 2], 1.0)
