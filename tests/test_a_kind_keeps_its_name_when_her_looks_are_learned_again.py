"""A kind of piece keeps its name when the looks of a board's pieces are learned again.

Everything she learns of how a game's pieces move is kept under the names of their kinds, and a kind's name is its
place among the looks she keeps of that board. When a board's squares read as more than flat ground, she learns what
its empty squares look like and learns the pieces' looks again; they were numbered afresh in the order the reading met
them. LIVE 1 December 2026 the first look met was one she had not seen before, perhaps a piece under a mark. It took
the first name, and every real kind moved up one. Her record went on holding the ways of each kind under its old name,
the board's start under the new: her rook moved as a knight, her king as a pawn, and her queen was the piece she kept
safe. She was mated by the other player held to six plies in fifteen moves. Now a look learned again takes the name of
the look she kept that it is alike with, by the same cut that tells alike from unlike, and a look like none of them
takes a name after them all.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import core.agency.playing_pieces_by_kind as playing
from core.perception.pieces_by_their_look import Looks

PICTURE = Path(__file__).parent / "fixtures" / "a_board_of_two_sides.png"


def _names(looks: Looks, picture: np.ndarray, lattice) -> dict:
    return {(r, c): cell[1] for r, line in enumerate(looks.read(picture, lattice).cells)
            for c, cell in enumerate(line) if cell is not None}


def test_pieces_keep_their_names_when_a_mark_is_met_first_as_looks_are_learned_again() -> None:
    picture = np.asarray(Image.open(PICTURE).convert("RGB"))
    lattice = playing._ruled_by_its_period(picture)
    looks = Looks()
    looks.read(picture, lattice)
    looks.the_empty_squares_are(picture, lattice, (3, 4))
    before = _names(looks, picture, lattice)
    kept = len(looks.kinds)
    # The first piece in reading order under a mark: a bright ring drawn over its square.
    marked = picture.copy()
    top, left = int(lattice.top), int(lattice.left)
    side_h, side_w = int(lattice.height), int(lattice.width)
    first = min(before)
    y, x = top + first[0] * side_h, left + first[1] * side_w
    marked[y + 2:y + side_h - 2, x + 2:x + 6] = (255, 255, 0)
    marked[y + 2:y + side_h - 2, x + side_w - 6:x + side_w - 2] = (255, 255, 0)
    marked[y + 2:y + 6, x + 2:x + side_w - 2] = (255, 255, 0)
    looks.the_empty_squares_are(marked, lattice, (3, 4))
    after = _names(looks, marked, lattice)
    for square, name in before.items():
        if square != first:
            assert after.get(square) == name, (square, name, after.get(square))
    # The marked piece, where it reads as a look like none kept, is given a name after all the kept ones.
    assert after.get(first) in (before[first], *range(kept, len(looks.kinds)))
