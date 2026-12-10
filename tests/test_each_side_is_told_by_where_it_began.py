"""Each side's colour, at a game's start, is read at the level of its pieces' brightness that parts the two ends of the
board (core/perception/pieces_by_their_look.py, ``Looks.sides_told_by_where_they_began``).

A piece drawn with a thick dark outline and little fill is mostly outline: by the middle of its brightness, a light
side's piece of that kind is darker than the dark side's pieces, and a board at its start held both sides at each end.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from core.agency import playing_pieces_by_kind as playing
from core.perception.pieces_by_their_look import Looks

SQUARE, MARGIN = 48, 24
LIGHT, DARK = (238, 238, 210), (118, 150, 86)


def _a_board() -> np.ndarray:
    """Eight by eight. The light side, at the bottom: broad discs with a light middle on its back row, and small rings
    of thick outline in front of them. The dark side, at the top: dark discs, and dark rings."""
    image = Image.new("RGB", (8 * SQUARE + 2 * MARGIN, 8 * SQUARE + 2 * MARGIN), (30, 30, 34))
    draw = ImageDraw.Draw(image)
    for row in range(8):
        for column in range(8):
            x0, y0 = MARGIN + column * SQUARE, MARGIN + row * SQUARE
            draw.rectangle([x0, y0, x0 + SQUARE - 1, y0 + SQUARE - 1], fill=LIGHT if (row + column) % 2 == 0 else DARK)
    for row, fill, broad in ((0, (60, 50, 45), True), (1, (60, 50, 45), False),
                             (6, (245, 245, 245), False), (7, (245, 245, 245), True)):
        for column in range(8):
            x, y = MARGIN + column * SQUARE + SQUARE / 2, MARGIN + row * SQUARE + SQUARE / 2
            if broad:
                draw.ellipse([x - 17, y - 17, x + 17, y + 17], fill=fill, outline=(25, 25, 25), width=2)
            else:
                draw.ellipse([x - 12, y - 12, x + 12, y + 12], fill=fill, outline=(25, 25, 25), width=7)
    return np.asarray(image)


def test_a_light_side_drawn_mostly_in_outline_is_still_one_side() -> None:
    picture = _a_board()
    seat = playing.a_board_of_two_sides_at_its_start(picture)
    assert seat is not None
    sides = {row: {seat.looks.read(picture, seat.lattice).cells[row][column][0] for column in range(8)}
             for row in (0, 1, 6, 7)}
    assert sides[0] == sides[1] and sides[6] == sides[7] and len(sides[0] | sides[6]) == 2, sides
    assert seat.looks.side_level != 50.0


def test_read_by_the_middle_of_their_brightness_the_sides_are_mixed(monkeypatch) -> None:
    monkeypatch.setattr(Looks, "sides_told_by_where_they_began", lambda self, *args, **kwargs: False)
    assert playing.a_board_of_two_sides_at_its_start(_a_board()) is None


def test_the_level_sides_are_read_at_is_kept_with_the_looks() -> None:
    seat = playing.a_board_of_two_sides_at_its_start(_a_board())
    kept = Looks.from_memory(seat.looks.as_memory())
    assert kept.side_level == seat.looks.side_level and kept.sides == seat.looks.sides
    assert Looks.from_memory({k: v for k, v in seat.looks.as_memory().items() if k != "side_level"}).side_level == 50.0
