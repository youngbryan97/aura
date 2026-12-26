"""Where a drawing shows in a picture, and the least it would stand on, are told in few steps. The answer is that of looking at every square."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.how_she_goes_as_she_looks import GoesAsSheLooks
from core.agency.the_rules_of_a_waiting_world import Shape


def _drawings(seed: int):
    chance = np.random.default_rng(seed)
    for size, side in ((6, 1), (6, 3), (14, 5), (40, 22), (40, 40)):
        for whole in (True, False):
            picture = np.kron(chance.integers(0, 3, (size // 2, size // 2)), np.ones((2, 2), int))
            top, left = (int(at) for at in chance.integers(0, size - side + 1, 2))
            kept = np.ones((side, side), bool) if whole else chance.random((side, side)) < 0.7
            kept[0, 0] = True
            yield picture, Shape.of({(top + int(down), left + int(across)): int(picture[top + down, left + across]) for down, across in np.argwhere(kept)})[0]


@pytest.mark.parametrize("seed", range(6))
def test_it_is_found_wherever_every_square_of_it_shows(seed):
    for picture, look in _drawings(seed):
        rows, columns = picture.shape[0] - look.tall + 1, picture.shape[1] - look.wide + 1
        by_eye = [(down, across) for down in range(rows) for across in range(columns)
                  if all(picture[place] == colour for place, colour in look.squares((down, across)).items())]
        assert by_eye and look.found(picture) == by_eye


@pytest.mark.parametrize("seed", range(6))
def test_the_least_it_would_stand_on_is_that_of_its_worst_square(seed):
    for picture, look in _drawings(seed):
        least = look.least_under(picture)
        assert least.shape == (picture.shape[0] - look.tall + 1, picture.shape[1] - look.wide + 1)
        for down, across in np.ndindex(least.shape):
            assert least[down, across] == min(picture[place] for place in look.squares((down, across)))


def test_a_look_that_shows_all_over_the_floor_is_not_where_she_is():
    small, large = Shape.of({(0, 0): 3})[0], Shape.of({(0, 0): 3, (0, 1): 3, (1, 0): 5, (1, 1): 3})[0]
    her = GoesAsSheLooks(looks=[small, large], signs=[b"", b""])
    picture = np.zeros((9, 9), int)
    for place, colour in large.squares((4, 2)).items():
        picture[place] = colour
    her.begin(picture)
    assert her.now == (1, (4, 2)), "what shows within the larger look is a part of it"
    picture[0, 0] = 3
    her.begin(picture)
    assert her.now is None, "one square of her colour elsewhere may be she as well"
