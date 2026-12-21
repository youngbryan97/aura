"""Whether what a turn took from her comes back, read from her own undertakings, reaches her appraisal (F08)."""
from __future__ import annotations

import numpy as np
import pytest

from core.cognition.how_far_her_judgement_holds import HowFarItHolds
from core.cognition.what_comes_back import ENOUGH_TO_SAY, WhatComesBack, falls_in
from core.interiority.service import InteriorityService
from core.together.as_it_goes import ATurnOfIt, what_it_is_to_her


def _walks(seed: int, runs: int, *, up: float, most: int = 5) -> list[list[float]]:
    """Levels that go up or down, by up to ``most`` twentieths at a time, until they reach an end; up is as likely as
    ``up``."""
    rng = np.random.default_rng(seed)
    found = []
    for _ in range(runs):
        at, path = int(rng.integers(7, 14)), []
        while 0 < at < 20:
            path.append(at / 20)
            at = min(20, max(0, at + int(rng.integers(1, most + 1)) * (1 if rng.random() < up else -1)))
        found.append([*path, at / 20])
    return found


def test_a_fall_is_read_with_whether_it_came_back_and_the_end_itself_is_not_one():
    assert falls_in([0.6, 0.3, 0.7, 1.0]) == [(0.5, True)]
    assert falls_in([0.6, 0.3, 0.2, 0.0]) == [(0.5, False), (pytest.approx(2 / 3), False)]
    assert falls_in([0.6, 0.0]) == []


def test_where_her_level_is_right_the_ratio_nearly_stands_and_where_it_sinks_less_comes_back():
    fair = WhatComesBack.seen_in(_walks(1, 200, up=0.5))
    sinking = WhatComesBack.seen_in(_walks(1, 200, up=0.35))
    # A fair level that moves in jumps passes where it was as often as it lands there, so a little less comes back.
    assert 1.0 <= fair.bend < 2.0
    assert sinking.bend > fair.bend
    assert sinking.chance(0.5, 0.4) < fair.chance(0.5, 0.4)


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_it_foretells_undertakings_it_never_saw(seed):
    seen = WhatComesBack.seen_in(_walks(2, 60, up=0.45))
    falls = [fall for path in _walks(seed, 400, up=0.45) for fall in falls_in(path)]
    rate = np.mean([came for _, came in falls])
    off = np.mean([(left ** seen.bend - came) ** 2 for left, came in falls])
    assert off < np.mean([(rate - came) ** 2 for _, came in falls])


def test_it_says_nothing_of_a_rise_nor_before_there_are_enough_nor_where_it_foretells_nothing():
    walks = _walks(2, 60, up=0.45)
    assert WhatComesBack.seen_in(walks).chance(0.4, 0.5) is None
    assert WhatComesBack.seen_in(walks[:ENOUGH_TO_SAY - 1]).chance(0.5, 0.4) is None
    # Falls all of one size, in a level that sinks: how much was left says little of whether it comes back.
    assert WhatComesBack.seen_in(_walks(1, 200, up=0.3, most=1)).chance(0.5, 0.4) is None
    # The deeper a fall here, the more surely it comes back, so the ratio foretells it worse than a plain rate does.
    upside_down = [[0.9, 0.8, 0.0], [0.9, 0.1, 1.0]] * 6
    assert WhatComesBack.seen_in(upside_down).chance(0.9, 0.8) is None


def _her_games() -> HowFarItHolds:
    held = HowFarItHolds()
    for path in _walks(5, 40, up=0.45):
        held.came_to([20 * (level - 0.5) for level in path[:-1]], path[-1])
    return held


def test_her_own_games_say_it_and_a_deeper_fall_comes_back_less():
    held = _her_games()
    slight, deep = held.comes_back(0.5, 0.45), held.comes_back(0.5, 0.2)
    assert slight is not None and deep is not None and 0.0 <= deep < slight <= 1.0
    held.came_to([1.0, -5.0, 9.0], 1.0)
    assert held._comes_back is None, "another game is read before anything more is said"


def test_a_turn_that_takes_what_will_not_come_back_is_felt_as_one():
    def felt(comes_back):
        service = InteriorityService()
        service.ledger.goal("a game", 0.8)
        return what_it_is_to_her(ATurnOfIt(doing="a game", other="the other side", chance_before=0.5, chance_now=0.2,
                                           comes_back=comes_back), service=service)

    lost, slight, unread = felt(0.1), felt(0.9), felt(None)
    assert lost.frame["irreversibility"].value == pytest.approx(0.9)
    assert slight.frame["irreversibility"].value == pytest.approx(0.1)
    assert not unread.frame["irreversibility"].present
    # Which of her faculties answered. How strongly each is felt also hangs on what was felt before it, and on chance
    # (core/interiority/cleft.py).
    assert "gentleness" in {name for name, _, _ in lost.stirred}
    assert "gentleness" not in {name for name, _, _ in unread.stirred}
