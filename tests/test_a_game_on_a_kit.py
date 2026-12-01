"""A game is built on the kit for how it is played: her model says what it is made of, and the kit makes it a whole game
(core/making/kits.py, core/making/pieces/kits.js).

Bryan, 30 November 2026, of Hillside holding all 31 of its checks: "we need much better capability. not just tests. but building
the actual capability to match the quality we want." Its hedgehog never moved in thirty seconds of the best play, its apples sat
where nothing could reach them, and its slope was drawn at another angle than the one the hedgehog stood on. Then, of what was
left to do: "honestly, 9 & 10 take priority": a kit for each way a game is played, and a design system for apps.
"""
from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel

from core.making import maker
from core.making.design import Design, Picture, Rule
from core.making.kits import (
    ABOUT,
    ABOVE,
    BETWEEN,
    BOARD,
    KITS,
    ON_A_BOARD,
    ONWARD,
    PLATFORMS,
    SIDE,
    AboveCourse,
    AbovePlayer,
    AboveScenery,
    AboveThing,
    BoardCourse,
    PlatformsCourse,
    PlatformsPlayer,
    PlatformsThing,
    SideCourse,
    SidePlayer,
    SideThing,
    kit_for,
    kit_program,
    side_controls,
    side_course,
)
from core.making.trying import page_of, try_page
from core.understanding.workbench import Work
from tests.test_making_programs import _in_a_browser

_COURSE = SideCourse(length=4000, player=SidePlayer(picture="hedgehog", size=60, jump=150),
                     things=[SideThing(name="Apples", picture="apple", size=32, every=240, at="air", worth=10),
                             SideThing(name="Puddles", picture="puddle", size=60, every=700, hurts=True)], lives=3)
_GARDEN = AboveCourse(width=2400, height=1600, floor="grass", scenery=AboveScenery(kind="tree", many=0.12),
                      player=AbovePlayer(picture="cat", size=52, speed=280),
                      things=[AboveThing(name="Fish", picture="fish", count=10, worth=10),
                              AboveThing(name="Dogs", picture="dog", size=56, count=3, hurts=True, moves="chases")], lives=3, time=90)
_LEDGES = PlatformsCourse(length=5000, climb=300, sky="dusk", scenery="forest", player=PlatformsPlayer(picture="frog", size=50),
                          things=[PlatformsThing(name="Flies", picture="fly", worth=10, every=1),
                                  PlatformsThing(name="Beetles", picture="beetle", size=40, hurts=True, moves="walks", every=3)], lives=3)


def _game(name: str, about: str, played: str, player: str) -> Design:
    return Design(name=name, kind="game", about=about, played=played, rules=[Rule(says=about)], state={player: {"x": 0}},
                  pictures=[Picture(name="icon", kind="icon", shows=f"a {player}"), Picture(name=player, kind="thing", shows=f"a {player}"),
                            Picture(name="far", kind="backdrop", shows="far off")])


_WHOLE = [
    (_game("Hillside", "A hedgehog rolls downhill for apples.", ONWARD, "hedgehog"), _COURSE, SIDE, ["Space", "ArrowLeft"], {"apple", "puddle"}),
    (_game("Garden Cat", "A cat takes fish in a garden while dogs chase it.", ABOUT, "cat"), _GARDEN, ABOVE,
     ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "pointer"], {"fish", "dog"}),
    (_game("Lily Hop", "A frog hops from ledge to ledge for flies, over beetles.", BETWEEN, "frog"), _LEDGES, PLATFORMS,
     ["ArrowRight", "ArrowLeft", "Space"], {"fly", "beetle"}),
    (_game("Pond Pairs", "Turn over cards of pond creatures to find the pairs.", ON_A_BOARD, "frog"),
     BoardCourse(game="pairs", columns=4, rows=3, faces=["frog", "duck", "fish", "lily", "snail", "newt"]), BOARD, ["pointer"], {"frog", "duck"}),
    (_game("Doubles", "Slide numbered tiles so equal ones join.", ON_A_BOARD, "tile"), BoardCourse(game="merge", columns=4, goal=256), BOARD,
     ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"], set()),
    (_game("Fruit Rows", "Swap fruit to line up three alike.", ON_A_BOARD, "fruit"),
     BoardCourse(game="three", columns=7, rows=7, faces=["apple", "pear", "plum", "lemon", "grape"]), BOARD, ["pointer"], {"apple", "lemon"}),
    (_game("Four Down", "Drop counters to get four in a row before the rival.", ON_A_BOARD, "counter"),
     BoardCourse(game="line", columns=7, rows=6, line=4, drop=True), BOARD, ["pointer"], set()),
]


def test_a_course_is_what_the_kit_takes_and_the_program_is_written_from_it():
    data = side_course(_COURSE)
    assert data["backdrop"] == {"sky": "day", "scenery": "hills"} and data["things"][0]["picture"] == "apple" and data["player"]["picture"] == "hedgehog"
    assert side_controls(data) == [{"input": "Space", "does": "jumps (ArrowUp too)"}, {"input": "ArrowLeft", "does": "brakes (ArrowDown too)"}]
    for kit in KITS.values():
        program = kit_program(kit.name, {"length": 1})
        assert set(program) == {"initial", "course", "update", "draw", "score", "over", "hud"} and f"{kit.name}.step(s, e, this)" in program["update"]


@pytest.mark.parametrize(("design", "course", "kit", "controls", "painted"), _WHOLE, ids=[d.name for d, *_ in _WHOLE])
def test_a_game_on_each_kit_is_whole_and_every_check_of_a_game_holds(tmp_path, design, course, kit, controls, painted):
    asked = []

    async def ask(prompt, schema, n, **_how):
        asked.append(prompt)
        return course if schema is type(course) else None

    async def write(*_a, **_k):
        raise AssertionError("a game on a kit is written from its course, and her model writes none of it")

    async def run(browser):
        made = maker._Maker(design.about, ask=ask, write=write, work=Work("w", design.name), folder=tmp_path, browser=browser)
        on = kit_for(design)
        assert on is not None and on.name == kit
        made.design = await made._on_a_kit(design, on)
        await made.coded([r.says for r in made.design.rules])
        trial = await try_page(page_of(made.design, made.parts.code(), tests=""), tmp_path / "trial.html", browser)
        return made, trial

    made, trial = _in_a_browser(run)
    got = made.design
    assert got.pieces == [kit] and got.course and "score" in got.state, "its state is the kit's"
    assert [c.input for c in got.controls] == controls
    assert "far" not in [p.name for p in got.pictures], "what is behind it is the kit's own, and nothing is painted for it"
    assert painted <= {p.name for p in got.pictures}, "what is in it is painted"
    assert f"built on the {kit} kit" in asked[0]
    failing = [(r.name, r.why[:200]) for r in trial.generic if not r.ok]
    assert failing == [], failing


def test_without_a_course_the_game_is_made_as_before(tmp_path):
    async def ask(prompt, schema, n, **_how):
        return None

    made = maker._Maker("x", ask=ask, write=None, work=Work("w", "x"), folder=tmp_path, browser=object())
    design = _WHOLE[0][0]
    assert asyncio.run(made._on_a_kit(design, KITS[ONWARD])) is design


@pytest.mark.parametrize(("played", "kit"), [(ONWARD, SIDE), (ABOUT, ABOVE), (BETWEEN, PLATFORMS), (ON_A_BOARD, BOARD), ("something else", None), ("", None)])
def test_how_a_game_is_played_puts_it_on_its_kit_by_the_system_whatever_pieces_her_model_named(tmp_path, monkeypatch, played, kit):
    """LIVE 30 November 2026 a fox's run was designed as "a side-scrolling runner" from scene, bodies and camera, and written by hand,
    for nothing chose the kit. How it is played is a closed choice in its design, and which kit a game played so is built on is
    the system's."""
    from core.making.design import Asked

    design = Design(name="Fox Run", kind="game", about="A fox runs through a forest for acorns.", played=played, pieces=["scene", "bodies"],
                    rules=[Rule(says="the fox jumps over logs"), Rule(says="the fox collects acorns")],
                    pictures=[Picture(name="icon", kind="icon", shows="a fox"), Picture(name="fox", kind="thing", shows="a fox")])

    async def ask(prompt, shape, _room):
        return Asked(asks=["a fox game"]) if shape is Asked else design.model_copy(deep=True) if shape is Design else None

    put = []

    async def on_the_kit(self, d, k):
        put.append(k.name)
        return d.model_copy(update={"pieces": [k.name], "course": {"length": 1}})

    async def nothing(self, _about):
        return ""

    monkeypatch.setattr(maker._Maker, "_on_a_kit", on_the_kit)
    monkeypatch.setattr(maker._Maker, "_what_her_sources_say", nothing)
    made = maker._Maker("a fox game", ask=ask, write=None, work=Work("w", "fox"), folder=tmp_path, browser=object())
    got = asyncio.run(made.designed())
    assert put == ([kit] if kit else []) and (got.pieces == [kit]) is bool(kit), (played, put, got.pieces)


def test_each_kit_takes_a_course_of_its_own_shape():
    assert all(issubclass(kit.shape, BaseModel) and kit.played and kit.name for kit in KITS.values())
    assert AboveCourse(player=AbovePlayer(picture="cat"), things=[AboveThing(name="Fish", worth=5)]).time == 60, \
        "a game seen from above that nothing would end lasts a minute"
