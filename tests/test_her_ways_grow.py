"""What the world engine can do grows from her own work: a way of moving a game asks for that the engine was not built with is
made of what the engine can do, the way nearest in meaning to what the design says tried by the system in a page, and kept
where it holds, for every game after (core/making/her_ways.py). Her model writes none of it.

Bryan, 30 November 2026: "we need to generalize. not keep her to only certain apps. the point is the general ability."
"""
from __future__ import annotations

import pytest

from core.making import her_ways, maker
from core.making.design import Design, Picture, Rule
from core.making.kits import (
    CATCHING,
    KITS,
    WorldGame,
    WorldLook,
    WorldPlayer,
    WorldThing,
    world_shape,
)
from core.making.trying import page_of, try_page
from core.understanding.workbench import Work
from tests.test_making_programs import _in_a_browser

#: A way that puts a thing where no number is: what the page refuses.
_NOWHERE = "(s, o, k, dt) => { o.x = o.x / 0 * 0; }"


@pytest.fixture(autouse=True)
def _her_ways_of_this_test(tmp_path, monkeypatch):
    """The ways she keeps, in a file of this test's: every test begins by clearing the one under the shared state root
    (tests/conftest.py), so a test run beside this one clears what this one kept."""
    monkeypatch.setattr(her_ways, "_where", lambda: tmp_path / "her_ways.json")


def _leaves(moves: str = "something else", said: str = "zigzags as it falls") -> WorldGame:
    return WorldGame(world=WorldLook(length=0, ground="flat"), player=WorldPlayer(picture="hedgehog", moves="left and right", jump=0, speed=320),
                     things=[WorldThing(name="Leaves", picture="leaf", worth=10, comes="from above", every=0.8, count=4, moves=moves, moves_said=said)],
                     lives=0, time=45)


def _design() -> Design:
    return Design(name="Leaf Fall", kind="game", about="Catch the leaves as they zigzag down.", played=CATCHING, rules=[Rule(says="leaves zigzag down")],
                  pictures=[Picture(name="icon", kind="icon", shows="a leaf"), Picture(name="hedgehog", kind="thing", shows="a hedgehog")])


def _made(tmp_path, course: WorldGame, written: list[str]):
    asked = []

    async def ask(prompt, schema, n, **_how):
        return course if issubclass(schema, WorldGame) else None

    async def write(prompt, n, **_how):
        asked.append(prompt)
        if not written:
            raise AssertionError("her model is asked to write nothing more")
        return written.pop(0)

    async def run(browser):
        made = maker._Maker(_design().about, ask=ask, write=write, work=Work("w", "leaves"), folder=tmp_path, browser=browser)
        # The course is given as one read from what was asked would be (core/making/what_a_game_is_made_of.py): a motion of
        # its own words, which her ways are made for.
        kit = KITS[CATCHING]
        made.design = await made._begun_on(_design(), kit, await made._her_ways(kit.taken(course), _design()))
        await made.coded([r.says for r in made.design.rules])
        trial = await try_page(page_of(made.design, made.parts.code(), tests=""), tmp_path / "trial.html", browser)
        return made, trial

    made, trial = _in_a_browser(run)
    return made, trial, asked


def test_a_way_of_moving_the_engine_has_not_is_made_of_what_it_can_do_kept_and_offered_after(tmp_path):
    made, trial, asked = _made(tmp_path, _leaves(), [])
    assert asked == [], "her model writes no way of moving"
    assert [r.name for r in trial.generic if not r.ok] == []
    assert made.design.course["things"][0]["moves"] == "zigzags as it falls" and "ways" in made.parts.functions
    assert [w.name for w in her_ways.kept()] == ["zigzags as it falls"]
    assert her_ways.kept()[0].code == her_ways.ranked("zigzags as it falls")[0][1]
    shape = world_shape()
    assert "zigzags as it falls" in shape.model_json_schema()["$defs"]["WorldThing"]["properties"]["moves"]["enum"], \
        "every game after can be made with it, chosen by its name"
    # The next game that names it is made with the way as it was kept.
    again, trial, asked = _made(tmp_path / "again", _leaves(moves="", said="").model_copy(update={"things": [
        WorldThing(name="Leaves", picture="leaf", worth=10, comes="from above", every=0.8, count=4, moves="something else", moves_said="zigzags as it falls")]}), [])
    assert asked == [] and "ways" in again.parts.functions and [r.name for r in trial.generic if not r.ok] == []


def test_the_way_nearest_in_meaning_is_made_of_the_engine_s_parts():
    words, code = her_ways.ranked("zigzags as it falls")[0]
    assert "falls" in words and "zigzag" in words
    assert code.startswith("(s, o, k, dt) =>") and "rnd()" not in code
    assert len({c for _w, c in her_ways.ways_made()}) == len(her_ways.ways_made()), "each way of words is its own function"


def test_a_way_that_does_not_hold_is_not_kept_and_the_thing_moves_as_it_comes(tmp_path, monkeypatch):
    monkeypatch.setattr(her_ways, "ranked", lambda _said: [("goes nowhere", _NOWHERE)] * her_ways.TRIES)
    made, trial, asked = _made(tmp_path, _leaves(said="drifts nowhere"), [])
    assert asked == []
    assert her_ways.kept() == [] and made.design.course["things"][0]["moves"] == "" and "ways" not in made.parts.functions
    assert [r.name for r in trial.generic if not r.ok] == []


def test_a_way_stands_in_the_page_as_its_own_script_and_what_it_is_tried_on_goes_in_as_values():
    """A page runs only text its module declared (tests/test_her_page_owner.py), so her way is not written into the script that
    tries it: it stands in the page as the programs she writes do. One that does not read is said to have broken, with why;
    one that is no function is said to be none; one that sends a thing where no number is is refused; one that moves holds."""
    leaf = {"name": "Leaves", "count": 4, "comes": "from above"}

    async def run(browser):
        return [await her_ways.checked(code, "drifts", "from the side", browser, leaf)
                for code in ("(s, o, k, dt) => { o.x += 40 * dt;", "42", _NOWHERE, "(s, o, k, dt) => { o.x += 40 * dt; o.y += 60 * dt; }")]

    broke, none, nowhere, moves = _in_a_browser(run)
    assert broke.startswith("it broke as it ran: ") and len(broke) > len("it broke as it ran: ")
    assert none == "it is not a function"
    assert nowhere == "a thing it moves goes to where no number is (NaN or Infinity)"
    assert moves == ""
