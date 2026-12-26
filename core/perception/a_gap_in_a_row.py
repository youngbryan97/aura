"""Where one is missing in a row of marks that are alike and evenly spaced: a wire with a piece out of it, a bridge with a plank gone.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from core.perception.a_picture_that_waits import patches

__all__ = ["gaps_in_rows"]

#: So many marks make a row, and so many places next to one another may be missing in one.
A_ROW, A_GAP = 3, 2


def gaps_in_rows(picture: np.ndarray, ground: int) -> list[tuple[int, int, int, int]]:
    """The boxes, top, left, height and width, of what is missing in each row of like marks, where there is bare ground."""
    alike: dict[Any, list[tuple[int, int]]] = defaultdict(list)
    for one in patches(picture, [int(colour) for colour in np.unique(picture) if colour != ground]):
        if one.size > 1:
            alike[one.kind].append((one.top, one.left))
    found = set()
    for (_colour, (tall, wide, _outline)), places in alike.items():
        for along in (0, 1):
            lines: dict[int, list[int]] = defaultdict(list)
            for place in places:
                lines[place[1 - along]].append(place[along])
            for across, line in lines.items():
                line.sort()
                between = [second - first for first, second in zip(line, line[1:], strict=False)]
                if len(line) < A_ROW or not (step := min(between, default=0)) or any(one % step or one > step * (A_GAP + 1) for one in between):
                    continue
                for first, far in zip(line, between, strict=False):
                    for at in range(first + step, first + far, step):
                        top, left = (at, across) if along == 0 else (across, at)
                        if (picture[top:top + tall, left:left + wide] == ground).all():
                            found.add((top, left, tall, wide))
    return sorted(found)
