"""A game seen from the side is built on the side kit: her model says what it is made of, and the kit makes it a whole game
(core/making/kits.py, core/making/pieces/kits.js).

Bryan, 30 November 2026, of Hillside holding all 31 of its checks: "we need much better capability. not just tests. but building
the actual capability to match the quality we want." Its hedgehog never moved in thirty seconds of the best play, its apples sat
where nothing could reach them, and its slope was drawn at another angle than the one the hedgehog stood on.
"""
from __future__ import annotations

import asyncio

from core.making import maker
from core.making.design import Design, Picture, Rule
from core.making.kits import (
    SIDE,
    SideCourse,
    SidePlayer,
    SideThing,
    side_controls,
    side_course,
    side_program,
)
from core.making.trying import page_of, try_page
from core.understanding.workbench import Work
from tests.test_making_programs import _in_a_browser

_COURSE = SideCourse(length=4000, player=SidePlayer(picture="hedgehog", size=60, jump=150),
                     things=[SideThing(name="Apples", picture="apple", size=32, every=240, at="air", worth=10),
                             SideThing(name="Puddles", picture="puddle", size=60, every=700, hurts=True)], lives=3)


def _hillside() -> Design:
    return Design(name="Hillside", kind="game", about="A hedgehog rolls downhill for apples.", pieces=[SIDE],
                  rules=[Rule(says="the hedgehog picks up apples"), Rule(says="puddles slow it down")], state={"hedgehog": {"x": 0}},
                  pictures=[Picture(name="icon", kind="icon", shows="a hedgehog"), Picture(name="hedgehog", kind="thing", shows="a hedgehog"),
                            Picture(name="hillside", kind="backdrop", shows="a hill, seen down a valley")])


def test_a_course_is_what_the_kit_takes_and_the_program_is_written_from_it():
    data = side_course(_COURSE)
    assert data["backdrop"] == {"sky": "day", "scenery": "hills"} and data["things"][0]["picture"] == "apple" and data["player"]["picture"] == "hedgehog"
    assert side_controls(data) == [{"input": "Space", "does": "jumps (ArrowUp too)"}, {"input": "ArrowLeft", "does": "brakes (ArrowDown too)"}]
    program = side_program(data)
    assert set(program) == {"initial", "course", "update", "draw", "score", "over", "hud"} and '"Apples"' in program["course"]


def test_a_design_on_the_side_kit_takes_its_course_and_begins_as_the_kit_makes_it(tmp_path):
    asked = []

    async def ask(prompt, schema, n, **_how):
        asked.append(prompt)
        return _COURSE if schema is SideCourse else None

    async def write(*_a, **_k):
        raise AssertionError("a game on the kit is written from its course, and her model writes none of it")

    async def run(browser):
        made = maker._Maker("a hedgehog rolls downhill for apples", ask=ask, write=write, work=Work("w", "hill"), folder=tmp_path, browser=browser)
        made.design = await made._on_the_side_kit(_hillside())
        await made.coded([r.says for r in made.design.rules])
        trial = await try_page(page_of(made.design, made.parts.code(), tests=""), tmp_path / "trial.html", browser)
        return made, trial

    made, trial = _in_a_browser(run)
    design = made.design
    assert design.course["length"] == 4000 and {"player", "things", "score", "cam"} <= set(design.state), "its state is the kit's"
    assert [c.input for c in design.controls] == ["Space", "ArrowLeft"]
    assert "hillside" not in [p.name for p in design.pictures], "what is behind it is the kit's own, and nothing is painted for it"
    assert {"apple", "puddle"} <= {p.name for p in design.pictures}, "what comes along the way is painted"
    assert "built on the side kit" in asked[0]
    failing = [(r.name, r.why[:160]) for r in trial.generic if not r.ok]
    assert failing == [], failing


def test_without_a_course_the_game_is_made_as_before(tmp_path):
    async def ask(prompt, schema, n, **_how):
        return None

    made = maker._Maker("x", ask=ask, write=None, work=Work("w", "x"), folder=tmp_path, browser=object())
    design = _hillside()
    assert asyncio.run(made._on_the_side_kit(design)) is design


def test_a_game_played_onward_along_land_is_put_on_the_kit_by_the_system_whatever_pieces_her_model_named(tmp_path, monkeypatch):
    """LIVE 30 November 2026 a fox's run was designed as "a side-scrolling runner" from scene, bodies and camera, and written by hand,
    for nothing chose the kit. How it is played is a closed choice in its design, and that one played onward along land is built on
    the side kit is the system's."""
    from core.making.design import Asked
    from core.making.kits import ONWARD

    fox = Design(name="Fox Run", kind="game", about="A fox runs through a forest for acorns.", played=ONWARD, pieces=["scene", "bodies"],
                 rules=[Rule(says="the fox jumps over logs"), Rule(says="the fox collects acorns")],
                 pictures=[Picture(name="icon", kind="icon", shows="a fox"), Picture(name="fox", kind="thing", shows="a fox")])
    above = fox.model_copy(update={"played": "about a space, seen from above", "name": "Fox Walk"})

    for design, on_it in ((fox, True), (above, False)):
        async def ask(prompt, shape, _room, design=design):
            return Asked(asks=["a fox game"]) if shape is Asked else design.model_copy(deep=True) if shape is Design else None

        put = []

        async def on_the_kit(self, d, put=put):
            put.append(d.name)
            return d.model_copy(update={"pieces": [SIDE], "course": {"length": 1}})

        async def nothing(self, _about):
            return ""

        monkeypatch.setattr(maker._Maker, "_on_the_side_kit", on_the_kit)
        monkeypatch.setattr(maker._Maker, "_what_her_sources_say", nothing)
        made = maker._Maker("a fox game", ask=ask, write=None, work=Work("w", "fox"), folder=tmp_path, browser=object())
        got = asyncio.run(made.designed())
        assert (put == [design.name]) is on_it and (got.pieces == [SIDE]) is on_it, (design.played, put, got.pieces)
