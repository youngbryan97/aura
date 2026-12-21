"""Names for the kinds of piece on a board, by how she has seen each go and what is written of the pieces of its game.

Her kinds' drawings are read as a set of symbols fonts draw (core/perception/kinds_named_by_drawn_symbols.py), and that
gives the names there are and the game they belong to, but not always which kind is which: MEASURED 21 December 2026 on
En Croissant's window the set was read as WHITE CHESS and one kind of six was drawn alike in every font. What is written
of each named piece says how it goes, and she has seen how each kind goes. One pairing of names to kinds bears the most
of what is written out, taken all together, and a name is given where that pairing gives it, where what is written of
it is borne out more than it is contradicted, where no pairing without it does as well, and where some font draws the
kind as a piece of that name too.

Nothing here knows a game: the names and the game come from the symbols, how each goes from what her record holds, and
what is written from her library.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ["how_it_goes_in_words", "named_by_how_they_go"]

_STRAIGHT = frozenset({(1, 0), (-1, 0), (0, 1), (0, -1)})
_SLANTED = frozenset({(1, 1), (1, -1), (-1, 1), (-1, -1)})


def _toward(ways: Collection[tuple[int, int]]) -> str:
    """Which ways, each a direction as its own side faces, in words, every one said: "in any direction" is borne out by
    a passage that gives only some of them."""
    straight, slanted = frozenset(ways) & _STRAIGHT, frozenset(ways) & _SLANTED
    said = []
    for here, both_ways, along, ahead, behind in (
            (straight, {(1, 0), (-1, 0)}, "vertically", "forward", "backward"),
            (straight, {(0, 1), (0, -1)}, "horizontally", "", "sideways"),
            (slanted, _SLANTED, "diagonally", "diagonally forward", "diagonally backward")):
        if here >= both_ways:
            said.append(along)
        elif here := here & both_ways:
            said += [word for word, there in ((ahead, any(f > 0 for f, _r in here)),
                                              (behind, any(f <= 0 for f, _r in here))) if there]
    return " or ".join([", ".join(said[:-1]), said[-1]] if len(said) > 1 else said)


def _how_far(times: int) -> str:
    return "any number of squares" if times == 0 else "one square" if times == 1 else f"up to {times} squares"


def _said_of(steps: Iterable[Any]) -> str:
    near: dict[int, set[tuple[int, int]]] = {}
    leaps: set[tuple[int, int]] = set()
    for step in steps:
        for forward, right in step.offsets:
            if max(abs(forward), abs(right)) == 1:
                near.setdefault(int(step.rides), set()).add((forward, right))
            else:
                leaps.add((max(abs(forward), abs(right)), min(abs(forward), abs(right))))
    said = [f"{_how_far(times)} {_toward(ways)}" for times, ways in sorted(near.items())]
    said += [f"to a square {far} away in one direction and {aside} to the side, over anything between"
             for far, aside in sorted(leaps) if aside]
    said += [f"to a square {far} away in a straight line, over anything between" for far, aside in sorted(leaps)
             if not aside]
    return " or ".join(said)


def how_it_goes_in_words(steps: Sequence[Any], name: str) -> str:
    """One plain sentence of how a kind goes, of a piece called ``name``; "" where nothing is known of it. A longer step
    a piece may take only from its first square is not how it goes."""
    usual = [step for step in steps if not step.only_unmoved]
    going = _said_of(step for step in usual if step.may != "takes")
    taking = _said_of(step for step in usual if step.may == "takes")
    if going and taking:
        return f"The {name} moves {going} and captures {taking}."
    return f"The {name} moves {going or taking}." if going or taking else ""


def named_by_how_they_go(steps_of: Mapping[str, Sequence[Any]], drawn_as: Mapping[str, Collection[str]],
                         written_of: Mapping[str, str],
                         borne_out: Callable[[str, list[str]], list[float] | None]) -> dict[str, str]:
    """{kind: its name}, for the kinds of ``steps_of`` whose names are among those of ``written_of``, what is written of
    each named piece. ``drawn_as`` is what some font draws each kind as, and ``borne_out`` says how far a passage bears
    out each of some sentences, -1 to 1 (core/epistemics/what_her_record_refutes.py, how_far_each_follows). {} where
    there are not as many names as kinds, where how a kind goes is not known, or where nothing could be read."""
    from scipy.optimize import linear_sum_assignment

    kinds, names = sorted(steps_of), sorted(name for name, text in written_of.items() if str(text or "").strip())
    if len(kinds) < 2 or len(names) < len(kinds):
        return {}
    borne = np.zeros((len(kinds), len(names)))
    for column, name in enumerate(names):
        said = [how_it_goes_in_words(steps_of[kind], name) for kind in kinds]
        if not all(said):
            return {}
        read = borne_out(written_of[name], said)
        if read is None:
            return {}
        borne[:, column] = read

    def the_most(without: tuple[int, int] | None = None) -> tuple[float, list[tuple[int, int]]]:
        cost = -borne
        if without is not None:
            # More than every pairing together can gain or lose: taken only where there is no other.
            cost = cost.copy()
            cost[without] = 2.0 * len(kinds) + 1.0
        rows, columns = linear_sum_assignment(cost)
        return -float(cost[rows, columns].sum()), list(zip(rows.tolist(), columns.tolist(), strict=True))

    most, pairs = the_most()
    return {kinds[row]: names[column] for row, column in pairs
            if borne[row, column] > 0.0 and names[column] in drawn_as.get(kinds[row], ())
            and the_most(without=(row, column))[0] < most}
