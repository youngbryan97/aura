"""The small worlds that wait, drawn as a published game would draw them: things of two or three colours, a floor with a pattern, a
frame round the place, a bar below that grows shorter with every act. What there is to work out is the same.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import Waits

SIDE = 64
#: How the squares of one cell of four by four are drawn: 0 its own colour, 1 its second, 2 the ground's.
FACE = ((2, 0, 0, 2), (0, 1, 1, 0), (0, 0, 0, 0), (2, 0, 0, 2))
RING = ((0, 0, 0, 0), (0, 1, 1, 0), (0, 1, 1, 0), (0, 0, 0, 0))
BRICK = ((0, 0, 0, 1), (0, 0, 0, 1), (1, 1, 1, 1), (0, 1, 0, 0))
CROSS = ((2, 0, 0, 2), (0, 0, 0, 0), (0, 0, 0, 0), (2, 0, 0, 2))
DOT = ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 0))
#: The pattern each colour is drawn in, and the second colour of it.
DRESS = {0: (DOT, 2), 5: (BRICK, 2), 9: (FACE, 10), 14: (RING, 13), 12: (RING, 15), 8: (CROSS, 8), 11: (RING, 1), 6: (FACE, 3)}


class Dressed:
    """One of the small worlds with another picture. ``how`` is what is dressed: "bar" the frame and the bar alone, "things" what
    stands there too, "floor" the ground and the walls as well."""

    def __init__(self, world: Waits, how: str = "floor", acts: int = 200) -> None:
        self.world, self.how, self.most = world, how, acts
        self.keys, self.presses, self.maps = world.keys, world.presses, world.maps
        # The frame and the bar are of colours that nothing in the place is drawn in.
        used = set(world.colours.values())
        for stage in range(len(world.maps)):
            world.stage = stage
            world.begin()
            used |= set(np.unique(world.draw()).tolist())
        world.stage = 0
        world.begin()
        used |= {second for colour, (_pattern, second) in DRESS.items() if colour in used}
        free = [colour for colour in (4, 7, 3, 2, 1, 13, 10, 15, 6, 8, 11, 9, 12, 14) if colour not in used]
        self.frame, self.left, self.spent = (free + [4, 7, 8])[:3]

    stage = property(lambda self: self.world.stage)
    acts = property(lambda self: self.world.acts)
    over = property(lambda self: self.world.over)
    won = property(lambda self: self.world.won)

    def _corner(self, shape: tuple[int, int]) -> tuple[int, int, int]:
        """Where the place begins, and how many times larger than itself it is drawn."""
        times = max(1, min((SIDE - 8) // shape[0], (SIDE - 4) // shape[1]))
        return (SIDE - 6 - shape[0] * times) // 2 + 1, (SIDE - shape[1] * times) // 2, times

    def act(self, key: str, at: tuple[int, int] | None = None) -> None:
        if at is not None:
            shape = self.world.draw().shape
            down, across, times = self._corner(shape)
            at = (at[0] - down) // times, (at[1] - across) // times
            if not (0 <= at[0] < shape[0] and 0 <= at[1] < shape[1]):
                self.world.acts += 1
                return
        self.world.act(key, at)

    def draw(self) -> np.ndarray:
        plain = self.world.draw().astype(int)
        dressed = plain.copy()
        for colour, (pattern, second) in DRESS.items():
            if self.how == "bar" or self.how == "things" and colour in (0, 5):
                continue
            # A cell of another width has the pattern drawn to that width.
            of_it = [[square * 4 // self.world.wide % 4 for square in range(side)] for side in plain.shape]
            tile = np.array(pattern)[np.ix_(*of_it)]
            here = plain == colour
            dressed[here & (tile == 1)] = second
            dressed[here & (tile == 2)] = 0
        down, across, times = self._corner(plain.shape)
        picture = np.full((SIDE, SIDE), self.frame, np.int16)
        large = np.kron(dressed, np.ones((times, times), int))
        picture[down:down + large.shape[0], across:across + large.shape[1]] = large
        left = round((SIDE - 4) * max(0, self.most - self.acts % (self.most + 1)) / self.most)
        picture[-3:-1, 2:-2] = self.spent
        picture[-3:-1, 2:2 + left] = self.left
        return picture
