"""Readings of a long row are told apart by what they read, never by trying every ordering of it.

On 28 December 2026 rows of about thirty were put to her with three examples each. Once she had a rule, she looked for
others that mean the same by holding its result for every ordering of the row, and four processes took 50 GB apiece.
"""
from __future__ import annotations

import random
from itertools import combinations

import pytest

from core.cognition import an_invented_kind as kinds
from core.cognition.sequence_induction import answer_sequence_question


def _parted(by: object) -> set[frozenset[str]]:
    alike: dict[object, set[str]] = {}
    for meaning in kinds.every_meaning():
        alike.setdefault(by(meaning), set()).add(meaning.name)  # type: ignore[operator]
    return {frozenset(names) for names in alike.values()}


@pytest.mark.parametrize("size", [5, 6, 7])
def test_reading_the_places_parts_her_meanings_as_every_ordering_does(size: int) -> None:
    states = tuple(kinds._every_telling_state(size))
    walked = _parted(lambda meaning: tuple(meaning.read(state) for state in states))
    read = _parted(lambda meaning: kinds._what_each_position_reads(meaning, size))
    assert read == walked
    assert len(read) > 10


def test_two_meanings_that_differ_on_a_long_row_are_given_a_row_that_parts_them() -> None:
    meanings = list(kinds.every_meaning())
    for one, other in combinations(random.Random(4).sample(meanings, 12), 2):
        same = kinds._what_each_position_reads(one, 24) == kinds._what_each_position_reads(other, 24)
        row = next((state for state in kinds._rows_that_part(one, other, 24) if one.read(state) != other.read(state)), None)
        assert (row is None) == same, (one.name, other.name)


@pytest.mark.parametrize("size", [12, 30])
@pytest.mark.parametrize("does", [
    pytest.param(lambda row: row[-1:] + row[:-1], id="each moves one along"),
    pytest.param(lambda row: row[::-1], id="turned round"),
])
def test_a_rule_over_a_long_row_is_answered(size: int, does: object) -> None:
    roll = random.Random(size)
    rows = [[roll.randrange(10) for _ in range(size)] for _ in range(4)]
    asked = "\n".join(f"{row} -> {does(row)}" for row in rows[:3]) + f"\n{rows[3]} -> ?"  # type: ignore[operator]
    said = answer_sequence_question(asked)
    assert said.startswith(str(does(rows[3]))), said[:200]  # type: ignore[operator]


def test_a_long_row_her_readings_disagree_about_is_asked_for() -> None:
    # Every row shown is one value throughout, so which place each value comes from is anybody's guess.
    asked = "\n".join(f"{[value] * 14} -> {[value] * 14}" for value in (3, 5, 8)) + f"\n{list(range(14))} -> ?"
    said = answer_sequence_question(asked)
    assert "readings account for every example" in said or said.startswith(str(list(range(14)))), said[:300]
