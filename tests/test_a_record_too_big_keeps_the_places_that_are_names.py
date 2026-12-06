"""A record too big to keep is cut only where it grows as she goes; a list whose places are names keeps them all.

LIVE 5 December 2026 from 01:33 local, her record of En Croissant's board was over its bound at each keep, and the
store halved its longest lists, oldest first. Once her rounds' lengths were short, the longest list was her looks of the
pieces: eleven, and the first five went. Each look's place in that list is the name every rule, worth and start in the
record uses for its kind, so the six left took the names 0 to 5 of kinds that had been 5 to 10. The next sitting read
the board's start under other names than the game she knows begins with, and refused it: no game was played after it.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from core.perception.pieces_by_their_look import LOOK_SIDE, Looks, squares_of_one_ground
from core.runtime import what_she_learned
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import CHESS


@pytest.fixture
def kept_in(tmp_path, monkeypatch):
    monkeypatch.setattr(what_she_learned, "_KEPT_IN", tmp_path)
    return tmp_path


def _a_board_record(kinds: int = 11) -> dict:
    """Shaped as her board record is kept: looks by place, worth square by square, steps seen, and her rounds."""
    return {
        "app": "a board",
        "looks": {"kinds": [f"{n:02d}" + "A" * 1500 for n in range(kinds)], "cut": 0.03, "sides": [240.0, 85.0]},
        "rules": {"start": {f"0,{c}": [0, str(c % kinds)] for c in range(8)},
                  "seen": {str(k): {"0,1": {"offered": [1, 2, 3, 4, 5, 6, 7]}} for k in range(kinds)}},
        "worth": {"weights": {"squares": {str(k): [[float(r * 8 + c) for c in range(8)] for r in range(8)]
                                          for k in range(kinds)}},
                  "lengths": list(range(400)),
                  "trials": {"what lies beyond the horizon": [0.5] * 120},
                  "trying_looks": {"names": [f"look {n}" for n in range(13)], "scores": [n / 13 for n in range(13)]}},
    }


_AGES = (("worth", "lengths"), ("worth", "trials", "*"))


def test_a_record_that_names_what_ages_is_cut_only_there(kept_in, monkeypatch) -> None:
    record = _a_board_record()
    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", len(json.dumps(record)) - 1_500)
    assert what_she_learned.remember("a board", record, lists_that_age=_AGES)
    back = what_she_learned.recall("a board")
    assert back["looks"]["kinds"] == record["looks"]["kinds"], "a look lost its place, and its kind its name"
    assert back["worth"]["weights"] == record["worth"]["weights"]
    assert back["rules"] == record["rules"], "a set of steps seen was cut as if it were a history"
    assert back["worth"]["trying_looks"] == record["worth"]["trying_looks"], "scores parted from their names"
    assert len(back["worth"]["lengths"]) < 400 and back["worth"]["lengths"][-1] == 399, "the newest rounds kept"


def test_without_naming_them_the_same_record_loses_its_first_looks(kept_in, monkeypatch) -> None:
    """What it did on 5 December, kept to show the test above can tell: unnamed, every list is taken for a history, and
    over by more than her rounds hold, as that record was, her looks are cut next."""
    record = _a_board_record()
    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", len(json.dumps(record)) - 6_000)
    assert what_she_learned.remember("a board", record)
    back = what_she_learned.recall("a board")
    assert back["looks"]["kinds"] != record["looks"]["kinds"]


def test_too_big_with_only_names_left_its_biggest_part_is_kept_beside_whole(kept_in, monkeypatch) -> None:
    """Nothing that ages is left to cut: a part is kept whole beside the record and comes back with it; no list is cut
    into other names. Let go instead until 6 December 2026, when the part was her board's rules."""
    record = _a_board_record()
    record["worth"]["lengths"], record["worth"]["trials"] = [], {}
    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", len(json.dumps(record)) - 1_500)
    assert what_she_learned.remember("a board", record, lists_that_age=_AGES)
    back = what_she_learned.recall("a board")
    for part in ("looks", "rules", "worth"):
        assert back[part] == record[part], part


def test_the_board_keeps_names_the_lists_that_age_by_the_paths_it_writes() -> None:
    from core.skills import screen_pursuit_board_of_pieces as board

    record = _a_board_record()
    for pattern in board._LISTS_THAT_AGE:
        node = record
        for field in pattern:
            node = next(iter(node.values())) if field == "*" else node[field]
        assert isinstance(node, list), pattern


def _a_board_read() -> Looks:
    start = BoardApplication(CHESS, seed=3).draw()
    looks = Looks()
    looks.read(start, squares_of_one_ground(start))
    return looks


def test_looks_are_kept_packed_and_come_back_the_same() -> None:
    import base64

    looks = _a_board_read()
    kept = json.loads(json.dumps(looks.as_memory()))
    unpacked = [base64.b64encode(np.round(np.clip(k, 0.0, 1.0) * 255).astype(np.uint8).tobytes()).decode("ascii")
                for k in looks.kinds]
    assert sum(map(len, kept["kinds"])) < sum(map(len, unpacked)) / 2
    back = Looks.from_memory(kept)
    assert len(back.kinds) == len(looks.kinds)
    assert all(kind.shape == (2 * LOOK_SIDE, LOOK_SIDE) for kind in back.kinds)
    assert max(float(np.abs(a - b).max()) for a, b in zip(back.kinds, looks.kinds, strict=True)) <= 1 / 255 + 1e-6
    # Kept unpacked by an earlier sitting, they are read back the same.
    before = Looks.from_memory({**kept, "kinds": unpacked})
    assert all(np.array_equal(a, b) for a, b in zip(before.kinds, back.kinds, strict=True))


def test_a_packed_look_that_does_not_unpack_is_no_look() -> None:
    assert Looks.from_memory({"kinds": ["z:" + "QUFBQQ=="]}).kinds == []
