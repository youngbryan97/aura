"""Noughts and crosses, and taking the numbers 1 to 9 in turn until three of them add to 15, are one game under two sets of names.

What is true is worked out here by trying every way of pairing what is left, with none of her code.
"""
from __future__ import annotations

from itertools import combinations, permutations

import pytest

from core.cognition.finite_state_abstraction import (
    AmbiguousActionCorrespondence,
    FiniteObservationWorld,
    FiniteStateObservation,
    abstract_finite_world,
    discover_finite_action_correspondence,
    recheck_finite_abstraction,
    transfer_finite_abstraction,
)

SQUARES = ("a1", "b1", "c1", "a2", "b2", "c2", "a3", "b3", "c3")
NUMBERS = tuple("123456789")
LINES = {frozenset(SQUARES[i] for i in line) for line in
         ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))}
FIFTEENS = {frozenset(three) for three in combinations(NUMBERS, 3) if sum(map(int, three)) == 15}


def game(names, wins, first, second):
    """All that can follow once the first player has ``first`` and the second has ``second``."""
    def called(x, o):
        return "+".join(sorted(x)) + "|" + "+".join(sorted(o))

    start = frozenset([first]), frozenset([second])
    states, todo = {}, [start]
    while todo:
        x, o = todo.pop()
        if called(x, o) in states:
            continue
        free = [name for name in names if name not in x | o]
        end = 1 if any(w <= x for w in wins) else -1 if any(w <= o for w in wins) else None if free else 0
        mine = len(x) == len(o)
        after = {} if end is not None else {name: (x | {name}, o) if mine else (x, o | {name}) for name in free}
        todo += after.values()
        states[called(x, o)] = FiniteStateObservation(
            observation="playing" if end is None else "over", owner="hers" if mine else "against", terminal=end,
            transitions={name: called(*to) for name, to in after.items()})
    return FiniteObservationWorld(states=states, start=called(*start))


def true_pairings(squares, numbers):
    """Every pairing under which the lines that can still be made are the fifteens that can still be made, for each side."""
    left = [s for s in SQUARES if s not in squares]

    def open_to(wins, own, other):
        return {w - {own} for w in wins if other not in w}

    wanted = open_to(FIFTEENS, *numbers), open_to(FIFTEENS, *numbers[::-1])
    out = []
    for order in permutations([n for n in NUMBERS if n not in numbers]):
        as_number = dict(zip(left, order, strict=True))
        got = tuple({frozenset(map(as_number.get, w)) for w in open_to(LINES, *pair)} for pair in (squares, squares[::-1]))
        if got == wanted:
            out.append({number: square for square, number in as_number.items()})
    return out


@pytest.mark.parametrize(("squares", "numbers", "pairings"), [
    (("a1", "b1"), ("2", "7"), 1),
    (("a1", "c2"), ("2", "1"), 1),
    (("a1", "b2"), ("2", "5"), 2),
    (("b2", "a1"), ("5", "2"), 2),
    (("a1", "b2"), ("2", "9"), 0),
])
def test_she_finds_which_number_is_which_square(squares, numbers, pairings):
    crosses, fifteen = game(SQUARES, LINES, *squares), game(NUMBERS, FIFTEENS, *numbers)
    true = true_pairings(squares, numbers)
    assert len(true) == pairings
    if not true:
        with pytest.raises(ValueError, match="no action correspondence fits"):
            discover_finite_action_correspondence(crosses, fifteen, {})
        return
    told = {}
    if len(true) > 1:
        # A board that is its own mirror image: she says which number is open and between which squares, and one pair settles it.
        with pytest.raises(AmbiguousActionCorrespondence) as disputed:
            discover_finite_action_correspondence(crosses, fifteen, {})
        number, could = disputed.value.target_action, disputed.value.source_candidates
        assert set(could) == {pairing[number] for pairing in true}
        told = {number: could[0]}
    found = discover_finite_action_correspondence(crosses, fifteen, told)
    assert found in true and told.items() <= found.items()
    at = {square: int(number) for number, square in (found | dict(zip(numbers, squares, strict=True))).items()}
    assert {sum(at[square] for square in line) for line in LINES} == {15}

    carried = transfer_finite_abstraction(crosses, abstract_finite_world(crosses), fifteen, None, found)
    assert recheck_finite_abstraction(fifteen, carried)
    from_nothing = abstract_finite_world(fifteen)
    assert carried["outcomes"][carried["start_class"]] == from_nothing["outcomes"][from_nothing["start_class"]]
