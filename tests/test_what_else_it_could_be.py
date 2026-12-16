"""What else a thing she made could be is read off the shape of what it is made of and off the other things she has made on the
same kit, one part changed at a time (core/making/what_else_it_could_be.py), and nothing of it knows a kit."""
from __future__ import annotations

import random

import pytest
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.making.kits import GameCourse
from core.making.what_else_it_could_be import KINDS_OF_CHANGE, Record, variants_of

PAWN = {"name": "pawn", "moves": [{"how": "step", "dirs": "forward", "to": "empty"}, {"how": "step", "dirs": "forward diagonal", "to": "rival"}]}
RACE = {"columns": 6, "rows": 6, "kinds": [PAWN], "start": [{"kind": "pawn", "side": "both", "rows": 2}],
        "ends": [{"when": "reach", "then": "wins"}, {"when": "no moves", "then": "loses"}]}
LINE = {"columns": 5, "rows": 5, "kinds": [{"name": "stone"}], "adds": [{"kind": "stone"}],
        "ends": [{"when": "line", "n": 4, "then": "wins"}, {"when": "full", "then": "draws"}]}


class Thing(BaseModel):
    name: str
    many: int = Field(1, ge=1, le=3)


class Made(BaseModel):
    """A shape no kit has, for a thing nobody made: what is read off it is read off any shape."""

    size: int = Field(ge=2, le=4)
    look: Literal["plain", "bright", "dark"] = "plain"
    open: bool = False
    things: list[Thing] = Field(min_length=1, max_length=2)
    rest: list[dict[str, Any]] = Field(default_factory=list)


def test_each_change_is_whole_as_its_shape_takes_it_and_changes_one_part():
    for c in variants_of(GameCourse, RACE, [LINE], most=40, chance=random.Random(1)):
        assert GameCourse.model_validate(c.course).model_dump(exclude_none=True) == c.course
        base = GameCourse.model_validate(RACE).model_dump(exclude_none=True)
        # Only what is at the place changed: put back what was there, and it is what she had.
        from core.making.what_else_it_could_be import _put

        assert _put(c.course, c.at, c.was) == base, c.said()
        assert c.far_from_hers >= 1


def test_a_number_is_moved_only_as_far_as_its_shape_allows():
    got = variants_of(Made, {"size": 4, "things": [{"name": "a", "many": 3}]}, most=50, chance=random.Random(2))
    moved = {(c.at, c.now) for c in got if c.kind == "a number moved"}
    assert (("size",), 3) in moved and (("size",), 5) not in moved
    assert (("things", 0, "many"), 2) in moved and (("things", 0, "many"), 4) not in moved
    turned = {(c.at, c.now) for c in got if c.kind == "a choice turned"}
    assert {(("look",), "bright"), (("look",), "dark"), (("open",), True)} <= turned
    # A list kept to at least one is never left empty.
    assert not any(c.kind == "one left out" and c.at == ("things",) for c in got)


def test_what_is_taken_in_comes_from_the_same_place_in_another_thing_she_made():
    got = variants_of(GameCourse, RACE, [LINE], most=200, chance=random.Random(3))
    taken = [c for c in got if c.kind == "one taken in"]
    assert any(c.at == ("ends",) and {"when": "line", "n": 4, "then": "wins"} in c.now for c in taken), [c.said() for c in taken]
    assert all(c.taken_from == 0 for c in taken)
    put = [c for c in got if c.kind == "a part put in its place"]
    assert any(c.at == ("ends", 0) and c.now in LINE["ends"] for c in put)
    # Nothing is taken from where it is not: an end is never put among the kinds.
    assert not any(c.at[0] == "kinds" and isinstance(c.now, dict) and "when" in c.now for c in [*taken, *put])


def test_plain_data_her_shape_says_nothing_of_is_changed_all_the_same():
    got = variants_of(GameCourse, LINE, most=100, chance=random.Random(4))
    assert any(c.at == ("ends", 0, "n") and c.now in (3, 5) for c in got), [c.said() for c in got]


def test_a_change_that_is_not_whole_is_not_offered():
    # The board engine's shape takes no game in which nothing is put down and nothing moves.
    still = {"columns": 3, "rows": 3, "kinds": [{"name": "stone"}], "adds": [{"kind": "stone"}], "ends": [{"when": "full", "then": "draws"}]}
    for c in variants_of(GameCourse, still, most=100, chance=random.Random(5)):
        assert c.course["adds"] or any(k.get("moves") for k in c.course["kinds"]), c.said()


def test_which_kinds_of_change_she_tries_first_follows_what_came_of_each():
    record = Record()
    for _ in range(20):
        record.came_of("a choice turned", True)
        for other in KINDS_OF_CHANGE:
            if other != "a choice turned":
                record.came_of(other, False)
    chance = random.Random(6)
    firsts = [record.drawn(KINDS_OF_CHANGE, chance)[0] for _ in range(200)]
    assert firsts.count("a choice turned") > 180
    even = Record()
    firsts = [even.drawn(KINDS_OF_CHANGE, chance)[0] for _ in range(500)]
    assert all(firsts.count(k) > 50 for k in KINDS_OF_CHANGE), "with nothing tried, each kind comes first about as often"


def test_the_same_seed_gives_the_same_changes():
    one = variants_of(GameCourse, RACE, [LINE], most=10, chance=random.Random(7))
    two = variants_of(GameCourse, RACE, [LINE], most=10, chance=random.Random(7))
    assert [c.course for c in one] == [c.course for c in two]


@pytest.mark.parametrize(("bounded", "measured"), [(False, True), (True, True), (False, False)])
def test_maker_prepares_and_records_trials_off_the_event_loop(monkeypatch, bounded, measured):
    import asyncio
    import threading
    from types import SimpleNamespace

    from core.making import kits, maker, what_else_it_could_be
    from core.making.trying import Result, Trial

    loop_thread = threading.get_ident()
    steps = []

    def off_loop(name):
        assert threading.get_ident() != loop_thread
        steps.append(name)

    def counted(_kind):
        off_loop("read")
        return 0, 0

    def variants(*_args, **_kwargs):
        off_loop("prepare")
        sizes = [2, 4] if bounded else [2]
        return [SimpleNamespace(course={"size": size}, kind="a number moved", said=lambda: "resize")
                for size in sizes]

    def record(_kind, *, kept):
        off_loop("record")
        assert kept

    async def trial(parts, _description, *, quiet):
        assert threading.get_ident() == loop_thread
        assert quiet
        if parts.functions == {"course": "4"}:
            try:
                await asyncio.Future()
            finally:
                steps.append("cancelled trial")
        assert parts.functions == {"course": "2"}
        steps.append("trial")
        return Trial(generic=[Result("fixture check", measured, measured=measured)])

    kit = SimpleNamespace(shaped=None, shape=Made, written=lambda course: {"course": str(course["size"])})
    ledger = SimpleNamespace(counted=counted, tried=record, keep=lambda: off_loop("persist"))
    progress = []
    program = SimpleNamespace(
        asked="change the scale", design=SimpleNamespace(course={"size": 3}, pieces=["kit"]),
        parts=SimpleNamespace(copy=lambda: SimpleNamespace(functions={})), tried=trial,
        work=SimpleNamespace(step=progress.append),
    )
    monkeypatch.setattr(maker, "kit_named", lambda _name: kit)
    monkeypatch.setattr(kits, "made_of_function", lambda *_args: "course")
    monkeypatch.setattr(maker, "get_kept", lambda: ledger)
    monkeypatch.setattr(what_else_it_could_be, "variants_of", variants)

    results = asyncio.run(maker._Maker.what_else_it_could_be(
        program, most=2 if bounded else 1, within_s=0.5 if bounded else None,
    ))

    assert len(results) == 1
    expected = ["prepare", "trial"]
    if measured:
        expected.append("record")
    if bounded:
        expected.append("cancelled trial")
    if measured:
        expected.append("persist")
    assert steps == ["read"] * len(KINDS_OF_CHANGE) + expected
    if bounded:
        assert progress == ["Preparing program variants", "Testing program variant 1 of 2",
                            "Testing program variant 2 of 2", "Variant trial reached its time limit"]
