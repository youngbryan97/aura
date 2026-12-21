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
    BETWEEN,
    BOARD,
    CATCHING,
    FLYING,
    GAME,
    IN_TURNS,
    KITS,
    ON_A_BOARD,
    ONWARD,
    WORLD,
    AboveCourse,
    AbovePlayer,
    AboveScenery,
    AboveThing,
    BoardCourse,
    GameCourse,
    SideCourse,
    SidePlayer,
    SideThing,
    WorldGame,
    WorldLook,
    WorldPlayer,
    WorldThing,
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


def _game(name: str, about: str, played: str, player: str, pieces: tuple[str, ...] = ()) -> Design:
    return Design(name=name, kind="game", about=about, played=played, rules=[Rule(says=about)], state={player: {"x": 0}}, pieces=list(pieces),
                  pictures=[Picture(name="icon", kind="icon", shows=f"a {player}"), Picture(name=player, kind="thing", shows=f"a {player}"),
                            Picture(name="far", kind="backdrop", shows="far off")])


def _thing(name: str, picture: str, **how) -> WorldThing:
    return WorldThing(name=name, picture=picture, **how)


_JUMP = {"input": "Space", "does": "jumps (ArrowUp too)"}
_WORLDS = [
    ("Hillside", "A hedgehog rolls downhill for apples.", ONWARD, "hedgehog",
     WorldGame(world=WorldLook(length=4000, tilt=0.12), player=WorldPlayer(picture="hedgehog", size=60, moves="runs onward", jump=150),
               things=[_thing("Apples", "apple", worth=10, count=16, at="air"), _thing("Puddles", "puddle", harms=True, size=60, count=6)], lives=3),
     ["Space", "ArrowLeft"], {"apple", "puddle"}),
    ("Garden Cat", "A cat takes fish in a garden while dogs chase it.", ABOUT, "cat",
     WorldGame(seen="from above", world=WorldLook(width=2400, height=1600, stands=AboveScenery(kind="tree", many=0.12)),
               player=WorldPlayer(picture="cat", moves="any way", speed=280),
               things=[_thing("Fish", "fish", worth=10, count=10), _thing("Dogs", "dog", harms=True, moves="chases", size=56, count=3)], lives=3, time=90),
     ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "pointer"], {"fish", "dog"}),
    ("Lily Hop", "A frog hops from ledge to ledge for flies, over beetles.", BETWEEN, "frog",
     WorldGame(world=WorldLook(length=5000, ground="platforms", climb=300, sky="dusk", scenery="forest"), player=WorldPlayer(picture="frog", moves="runs and jumps", size=50),
               things=[_thing("Flies", "fly", worth=10, count=12), _thing("Beetles", "beetle", harms=True, moves="walks", beaten="by landing on it", size=40, count=4)], lives=3),
     ["ArrowRight", "ArrowLeft", "Space"], {"fly", "beetle"}),
    ("Star Catch", "Catch falling stars in a basket, and keep clear of the rocks.", CATCHING, "basket",
     WorldGame(world=WorldLook(length=0, ground="flat", sky="night"), player=WorldPlayer(picture="basket", moves="left and right", speed=320, jump=0),
               things=[_thing("Stars", "star", worth=10, comes="from above", every=0.9, count=4), _thing("Rocks", "rock", harms=True, comes="from above", every=1.6, count=3)],
               lives=3, time=60),
     ["ArrowLeft", "ArrowRight"], {"star", "rock"}),
    ("Bird Flight", "A bird flies onward for seeds and keeps clear of the hawks.", FLYING, "bird",
     WorldGame(world=WorldLook(length=6000, hills=30), player=WorldPlayer(picture="bird", moves="flies onward", jump=90, speed=240),
               things=[_thing("Seeds", "seed", worth=5, comes="from ahead", every=1.2, count=4), _thing("Hawks", "hawk", harms=True, comes="from ahead", every=2.2, count=2)], lives=3),
     ["Space"], {"seed", "hawk"}),
    ("Meteor Guard", "A ship shoots the meteors before they land.", CATCHING, "ship",
     WorldGame(world=WorldLook(length=0, ground="flat", sky="night", scenery="none"), player=WorldPlayer(picture="ship", moves="left and right", jump=0, shoots=True, speed=340),
               things=[_thing("Meteors", "meteor", harms=True, comes="from above", every=0.8, count=5, beaten="by a shot", worth=10)], lives=3, time=90),
     ["ArrowLeft", "ArrowRight", "Space"], {"meteor"}),
    ("Apple Basket", "Lead a basket under the falling apples.", CATCHING, "basket",
     WorldGame(world=WorldLook(length=0, ground="flat"), player=WorldPlayer(picture="basket", moves="follows the pointer", jump=0, speed=420),
               things=[_thing("Apples", "apple", worth=10, comes="from above", every=0.8, count=4)], lives=0, time=45),
     ["pointer"], {"apple"}),
]
_WHOLE = [
    *[(_game(n, a, played, who), course, WORLD, controls, painted) for n, a, played, who, course, controls, painted in _WORLDS],
    # The board kit's four games, kept for what was made on it: a program made on it is still built whole.
    (_game("Pond Pairs", "Turn over cards of pond creatures to find the pairs.", ON_A_BOARD, "frog", ("board",)),
     BoardCourse(game="pairs", columns=4, rows=3, faces=["frog", "duck", "fish", "lily", "snail", "newt"]), BOARD, ["pointer"], {"frog", "duck"}),
    (_game("Doubles", "Slide numbered tiles so equal ones join.", ON_A_BOARD, "tile", ("board",)), BoardCourse(game="merge", columns=4, goal=256), BOARD,
     ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"], set()),
    # A game of pieces on squares in turns, on the game piece of her engine: each only what it is made of.
    (_game("Corners", "Put counters down in turns; three in a row wins.", IN_TURNS, "counter"),
     GameCourse(columns=3, rows=3, kinds=[{"name": "piece"}], adds=[{"kind": "piece"}],
                ends=[{"when": "line", "n": 3, "then": "wins"}, {"when": "full", "then": "draws"}]), GAME, ["pointer"], set()),
    (_game("Four Down", "Drop counters to get four in a row before the rival.", IN_TURNS, "counter"),
     GameCourse(columns=7, rows=6, kinds=[{"name": "piece"}], adds=[{"kind": "piece", "drop": True}],
                ends=[{"when": "line", "n": 4, "then": "wins"}, {"when": "full", "then": "draws"}]), GAME, ["pointer"], set()),
    (_game("Crossings", "Men step diagonally forward and take by jumping; a man reaching the far side is crowned.", IN_TURNS, "man"),
     GameCourse(columns=8, rows=8, checkered=True, must_take=True,
                kinds=[{"name": "man", "moves": [{"how": "step", "dirs": "forward diagonal", "to": "empty"}, {"how": "hop", "dirs": "forward diagonal", "again": True}], "becomes": "king"},
                       {"name": "king", "moves": [{"how": "step", "dirs": "diagonal", "to": "empty"}, {"how": "hop", "dirs": "diagonal", "again": True}]}],
                start=[{"kind": "man", "side": "both", "rows": 3, "squares": "dark"}],
                ends=[{"when": "left", "n": 0, "then": "loses"}, {"when": "no moves", "then": "loses"}]), GAME, ["pointer"], {"man", "king"}),
    (_game("Last Peg", "Jump pegs over pegs until one is left.", IN_TURNS, "peg"),
     GameCourse(columns=5, rows=5, sides=1, kinds=[{"name": "peg", "moves": [{"how": "hop", "dirs": "orthogonal", "over": "any"}]}],
                start=[{"kind": "peg", "side": 0, "at": [[c, r] for r in range(5) for c in range(5) if (c, r) != (2, 2)]}],
                ends=[{"when": "left", "n": 1, "then": "wins"}, {"when": "no moves", "then": "loses"}]), GAME, ["pointer"], {"peg"}),
]


def test_a_course_is_what_the_kit_takes_and_the_program_is_written_from_it():
    data = side_course(_COURSE)
    assert data["backdrop"] == {"sky": "day", "scenery": "hills"} and data["things"][0]["picture"] == "apple" and data["player"]["picture"] == "hedgehog"
    assert side_controls(data) == [{"input": "Space", "does": "jumps (ArrowUp too)"}, {"input": "ArrowLeft", "does": "brakes (ArrowDown too)"}]
    for kit in KITS.values():
        program = kit_program(kit.name, {"length": 1})
        assert set(program) == {"initial", "course", "update", "draw", "score", "over", "hud", "conditions", "untold"} and f"{kit.name}.step(s, e, this)" in program["update"]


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
        # A game is read from what was asked (tests/test_what_a_game_is_made_of.py); its course is given here, to hold each
        # kit to every check of a game whatever it is given.
        made.design = await made._begun_on(design, on, on.taken(course))
        await made.coded([r.says for r in made.design.rules])
        trial = await try_page(page_of(made.design, made.parts.code(), tests=""), tmp_path / "trial.html", browser)
        return made, trial

    made, trial = _in_a_browser(run)
    got = made.design
    assert got.pieces == [kit] and got.course and "score" in got.state, "its state is the kit's"
    assert [c.input for c in got.controls] == controls
    assert "far" not in [p.name for p in got.pictures], "what is behind it is the kit's own, and nothing is painted for it"
    assert painted <= {p.name for p in got.pictures}, "what is in it is painted"
    assert asked == [], "her model fills in no game's course"
    failing = [(r.name, r.why[:200]) for r in trial.generic if not r.ok]
    assert failing == [], failing


def test_without_a_course_the_program_is_made_as_before(tmp_path):
    from core.making.kits import KEEPING

    async def ask(prompt, schema, n, **_how):
        return None

    made = maker._Maker("x", ask=ask, write=None, work=Work("w", "x"), folder=tmp_path, browser=object())
    app = Design(name="Plants", kind="app", about="x", used=KEEPING)
    assert asyncio.run(made._on_a_kit(app, KITS[KEEPING])) is app
    assert _COURSE.player.picture == "hedgehog"


def _designed_with(tmp_path, monkeypatch, read, played, begun=True, kind="game"):
    """A fox's run designed by a stand-in for her model as played ``played``, with her readers reading what was asked as
    ``read`` (an option, or None where they cannot be had); the kits it was put on, the maker, and what was designed."""
    from core.cognition import a_decision_asked_of_her_mind as mind
    from core.making import which_kit
    from core.making.design import Asked

    monkeypatch.setattr(mind, "_kept", lambda: {})
    monkeypatch.setattr(mind, "_publish", lambda *_how: None)
    told = []
    monkeypatch.setattr(mind, "came_of_it", lambda heard, option, good, **_how: told.append((option, good)))
    monkeypatch.setattr(which_kit, "came_of_it", mind.came_of_it)
    monkeypatch.setattr(which_kit, "read_as_wanted",
                        lambda _asked: None if read is None else {o: 0.9 if o == read else 0.1 / 8 for o in which_kit.OPTIONS})
    design = Design(name="Fox Run", kind=kind, about="A fox runs through a forest for acorns.", played=played, pieces=["scene", "bodies"],
                    rules=[Rule(says="the fox jumps over logs"), Rule(says="the fox collects acorns")],
                    pictures=[Picture(name="icon", kind="icon", shows="a fox"), Picture(name="fox", kind="thing", shows="a fox")])

    async def ask(prompt, shape, _room):
        return Asked(asks=["a fox game"]) if shape is Asked else design.model_copy(deep=True) if issubclass(shape, Design) else None

    put = []

    async def on_the_kit(self, d, k):
        put.append((k.name, d.kind))
        return d.model_copy(update={"pieces": [k.name], "course": {"length": 1}}) if begun else d

    async def nothing(self, _about):
        return ""

    monkeypatch.setattr(maker._Maker, "_on_a_kit", on_the_kit)
    monkeypatch.setattr(maker._Maker, "_what_her_sources_say", nothing)
    made = maker._Maker("a fox game", ask=ask, write=None, work=Work("w", "fox"), folder=tmp_path, browser=object())
    # What kind of program it is is settled here, as somebody settles it who is asked; which kit is what is tested.
    made.confirmed_kind = kind
    return put, made, asyncio.run(made.designed()), told


@pytest.mark.parametrize(("read", "played", "kit"), [(ONWARD, ONWARD, WORLD), (IN_TURNS, ONWARD, GAME), (CATCHING, "something else", WORLD),
                                                    ("on none of them, written by hand", ONWARD, None), (None, ONWARD, None), (None, "", None)])
def test_which_kit_it_is_built_on_is_her_minds_and_her_models_design_decides_nothing(tmp_path, monkeypatch, read, played, kit):
    """LIVE 30 November 2026 a fox's run was designed as "a side-scrolling runner" from scene, bodies and camera, and written by hand,
    for nothing chose the kit. Then her model's design chose it. Bryan, 5 December 2026: "F25 on any model decision". Which kit,
    or none, is asked of her whole mind: what her readers read of what was asked decides, and her model's design is heard and
    decides nothing, whatever kit it names. Where her readers cannot be had, nothing is chosen and it is made by hand."""
    put, made, got, _told = _designed_with(tmp_path, monkeypatch, read, played)
    assert [name for name, _kind in put] == ([kit] if kit else []) and (got.pieces == [kit]) is bool(kit), (read, played, put, got.pieces)
    heard = made._kit_heard
    model = [a for a in heard.answers if a.faculty == "her model's design"]
    assert model and not model[0].decides, "her model's design is heard, and has no part in what is chosen"


def test_a_kit_chosen_for_an_app_is_one_that_makes_apps(tmp_path, monkeypatch):
    """The kit chosen for an app is one that makes apps: a kit for keeping things, whatever her model says it is played as."""
    put, _made, got, _told = _designed_with(tmp_path, monkeypatch, "keeping things and what is so of each", ONWARD, kind="app")
    assert put == [("records", "app")] and got.kind == "app"


def test_what_came_of_the_kit_chosen_is_told_to_her_mind(tmp_path, monkeypatch):
    """A kit that could not begin what was read came to nothing, and that is told at once; the program is made by hand."""
    put, made, got, told = _designed_with(tmp_path, monkeypatch, ONWARD, ONWARD, begun=False)
    assert put == [("world", "game")] and not got.course and told == [(ONWARD, False)] and made._kit_heard is None


def test_each_kit_takes_a_course_of_its_own_shape():
    assert all(issubclass(kit.shape, BaseModel) and kit.played and kit.name for kit in KITS.values())
    assert AboveCourse(player=AbovePlayer(picture="cat"), things=[AboveThing(name="Fish", worth=5)]).time == 60, \
        "a game seen from above that nothing would end lasts a minute"


@pytest.mark.parametrize(("name", "about", "played", "who", "course", "controls", "painted"), _WORLDS, ids=[w[0] for w in _WORLDS])
def test_a_game_on_the_world_engine_is_checked_by_what_it_is_made_of_and_her_model_writes_none_of_it(
        tmp_path, name, about, played, who, course, controls, painted):
    """Bryan, 7 December 2026: "that's the speed i want ... for completed fully done and checked version". A game on the world
    engine is written whole by it and checked by her system from what it is made of, and every check holds."""
    async def ask(*_a, **_k):
        raise AssertionError("her model is asked nothing of a game on the world engine once it is made")

    async def write(*_a, **_k):
        raise AssertionError("her model writes none of a game on the world engine, and none of its tests")

    async def run(browser):
        made = maker._Maker(about, ask=ask, write=write, work=Work("w", name), folder=tmp_path, browser=browser)
        made.design = await made._begun_on(_game(name, about, played, who), KITS[played], KITS[played].taken(course))
        await made.built()
        return made

    made = _in_a_browser(run)
    assert made._a_kit_game() is not None and made.parts.tests and [r.says for r in made.design.rules] == made.has
    assert made.trial.rules and not made.trial.failing(), [(r.name, r.why[:200]) for r in made.trial.failing()]


def test_what_a_game_is_checked_by_tells_it_from_a_broken_engine(tmp_path, monkeypatch):
    """Where taking a thing adds nothing to the score, the check of what it is worth fails."""
    from core.making import trying

    name, about, played, who, course, _controls, _painted = _WORLDS[0]
    whole = trying.bundle
    monkeypatch.setattr(trying, "bundle", lambda pieces: whole(pieces).replace(
        "s.score += worth; s.got[o.name] = (s.got[o.name] || 0) + 1; play(\"chime\", 1 + 0.05 * Math.min(s.streak, 12));\n        particles.burst(s.sparks, o.x, o.y, { n: 12, speed: 130, life: 0.45, color: \"#ffe08a\", size: 3, gravity: s.seen",
        "s.got[o.name] = (s.got[o.name] || 0) + 1; play(\"chime\", 1 + 0.05 * Math.min(s.streak, 12));\n        particles.burst(s.sparks, o.x, o.y, { n: 12, speed: 130, life: 0.45, color: \"#ffe08a\", size: 3, gravity: s.seen", 1))

    async def run(browser):
        made = maker._Maker(about, ask=None, write=None, work=Work("w", name), folder=tmp_path, browser=browser)
        made.design = await made._begun_on(_game(name, about, played, who), KITS[played], KITS[played].taken(course))
        await made.built()
        return made

    made = _in_a_browser(run)
    assert "Taking one of the Apples adds 10 to the score, and it is counted" in {r.name for r in made.trial.failing()}


def test_what_is_beaten_by_landing_on_it_is_checked_so_and_a_landing_that_harms_fails(tmp_path, monkeypatch):
    """Where landing on a beetle takes a life and beats nothing, the check of landing on it fails."""
    from core.making import trying

    name, about, played, who, course, _controls, _painted = _WORLDS[2]
    whole = trying.bundle
    monkeypatch.setattr(trying, "bundle", lambda pieces: whole(pieces).replace(
        'k.beaten === "by landing on it" && s.seen === "side"', 'false && s.seen === "side"', 1))

    async def run(browser):
        made = maker._Maker(about, ask=None, write=None, work=Work("w", name), folder=tmp_path, browser=browser)
        made.design = await made._begun_on(_game(name, about, played, who), KITS[played], KITS[played].taken(course))
        await made.built()
        return made

    made = _in_a_browser(run)
    assert "One of the Beetles is beaten by landing on it, adds 10 to the score, and takes no life" in {
        r.name for r in made.trial.failing()}


def test_what_moves_of_itself_is_checked_to_move_so_and_a_chase_that_runs_away_fails(tmp_path, monkeypatch):
    """Where what chases runs from the player, the check of how it moves fails."""
    from core.making import trying

    name, about, played, who, course, _controls, _painted = _WORLDS[1]
    whole = trying.bundle
    monkeypatch.setattr(trying, "bundle", lambda pieces: whole(pieces).replace(
        "tx = (goal.x - o.x) / gd; ty = (goal.y - o.y) / gd;", "tx = (o.x - goal.x) / gd; ty = (o.y - goal.y) / gd;", 1))

    async def run(browser):
        made = maker._Maker(about, ask=None, write=None, work=Work("w", name), folder=tmp_path, browser=browser)
        made.design = await made._begun_on(_game(name, about, played, who), KITS[played], KITS[played].taken(course))
        await made.built()
        return made

    made = _in_a_browser(run)
    assert "One of the Dogs moves as it is made to: it chases" in {r.name for r in made.trial.failing()}


def test_a_game_the_world_engine_holds_is_made_with_no_design_of_her_models(tmp_path, monkeypatch):
    """Her mind chooses the world engine before anything is designed, her world reading makes the game, and her model is asked
    only what it is called. What it is is what was asked for."""
    from core.making import which_kind, which_kit
    from core.making.design import Called
    from core.making.what_it_is import what_it_is

    name, about, played, who, course, _controls, painted = _WORLDS[0]

    class _Heard:
        chosen = "game"

    async def kind_of(*_a, **_k):
        return _Heard()

    heard_with: list = []

    async def kit_of(asked, design, *, of=None):
        heard_with.append(design)
        return KITS[played], None

    async def on_the_world(self, design, kit):
        assert design.played == played, "it is played as her mind chose"
        return await self._begun_on(design, kit, kit.taken(course))

    monkeypatch.setattr(which_kind, "which_kind", kind_of)
    monkeypatch.setattr(which_kit, "which_kit", kit_of)
    monkeypatch.setattr(maker._Maker, "_on_the_world", on_the_world)
    asked_of_her_model: list = []

    async def ask(prompt, shape, _room):
        asked_of_her_model.append(shape)
        if shape is Called:
            return Called(name=name)
        raise AssertionError(f"her model is asked for {shape.__name__}")

    async def run(browser):
        made = maker._Maker(about, ask=ask, write=None, work=Work("w", name), folder=tmp_path, browser=browser)
        return made, await made.designed()

    made, design = _in_a_browser(run)
    assert heard_with == [None] and asked_of_her_model == [Called]
    assert design.about == what_it_is(about)
    assert design.kind == "game" and design.pieces == ["world"] and made._a_kit_game() is not None
    assert painted <= {p.name for p in design.pictures}, "what is in it is painted"


def _tried(tmp_path, name, about, played, who, course, kit=None):
    async def run(browser):
        made = maker._Maker(about, ask=None, write=None, work=Work("w", name), folder=tmp_path, browser=browser)
        made.design = await made._begun_on(_game(name, about, played, who), kit or KITS[played], (kit or KITS[played]).taken(course))
        await made.coded([r.says for r in made.design.rules])
        return await try_page(page_of(made.design, made.parts.code(), tests=""), tmp_path / "trial.html", browser)

    return _in_a_browser(run)


def test_a_game_whose_end_holds_as_it_begins_fails_as_it_begins_and_says_why(tmp_path):
    """LIVE 10 December 2026 a game of Halma began with the rival's pieces on the player's far row, its trial passed "it
    begins", and the rival won as the first move was made. An end that holds as it begins is now said where it begins."""
    course = GameCourse(columns=5, rows=5, kinds=[{"name": "man", "moves": [{"how": "step", "dirs": "all", "to": "empty"}]}],
                        start=[{"kind": "man", "side": 0, "at": [[0, 0]]}, {"kind": "man", "side": 1, "at": [[2, 4]]}],
                        ends=[{"when": "reach", "then": "wins"}])
    trial = _tried(tmp_path, "Crossing", "Walk a man to the far side first.", IN_TURNS, "man", course)
    begins = next(r for r in trial.generic if r.name == "it begins")
    assert not begins.ok and "the rival won: the far side reached" in begins.why, begins.why


def test_how_a_game_says_it_ends_is_held_to_the_same_way_on_a_board_and_in_a_world(tmp_path):
    """Each way a build says it ends is played for by one check of the frame, whatever it is built on: on the board engine
    and on the world engine, what came about and what was never seen are said."""
    board = GameCourse(columns=3, rows=3, kinds=[{"name": "piece"}], adds=[{"kind": "piece"}],
                       ends=[{"when": "line", "n": 3, "then": "wins"}, {"when": "full", "then": "draws"}])
    name, about, played, who, world, _controls, _painted = _WORLDS[3]
    for got in (_tried(tmp_path / "board", "Corners", "Three in a row wins.", IN_TURNS, "counter", board),
                _tried(tmp_path / "world", name, about, played, who, world)):
        said = next(r for r in got.generic if r.name == "each way it says it ends can come about")
        assert said.ok and "came about" in said.why, said.why


def test_what_a_course_says_that_cannot_be_is_said_where_it_begins(tmp_path):
    """Both sides told to begin on one square: the second was left off the board without a word. Now it is said."""
    course = GameCourse(columns=5, rows=5, kinds=[{"name": "man", "moves": [{"how": "step", "dirs": "all", "to": "empty"}]}],
                        start=[{"kind": "man", "side": 0, "at": [[2, 0]]}, {"kind": "man", "side": 1, "at": [[2, 4]]}],
                        ends=[{"when": "reach", "then": "wins"}])
    trial = _tried(tmp_path, "Crossing", "Walk a man to the far side first.", IN_TURNS, "man", course)
    begins = next(r for r in trial.generic if r.name == "it begins")
    assert not begins.ok and "the rival's man at column 3, row 1 could not be put there: a piece is there already" in begins.why, begins.why


def test_a_game_on_the_board_kit_is_played_by_her_own_player_as_it_is_tried(tmp_path):
    """What the page's rival finds of whether a game can be won, and whether playing well wins it, is found by her own board
    player where she can hold the game (core/making/played_by_her.py)."""
    course = GameCourse(columns=6, rows=6, kinds=[{"name": "pawn", "moves": [{"how": "step", "dirs": "forward", "to": "empty"},
                                                                             {"how": "step", "dirs": "forward diagonal", "to": "either"}]}],
                        start=[{"kind": "pawn", "side": "both", "rows": 2}],
                        ends=[{"when": "reach", "then": "wins"}, {"when": "no moves", "then": "loses"}])

    async def run(browser):
        made = maker._Maker("Race your pawns to the far side.", ask=None, write=None, work=Work("w", "Crossing"), folder=tmp_path, browser=browser)
        made.design = await made._begun_on(_game("Crossing", "Race your pawns to the far side.", IN_TURNS, "pawn"), KITS[IN_TURNS],
                                           KITS[IN_TURNS].taken(course))
        await made.coded([r.says for r in made.design.rules])
        return await made.tried(quiet=True)

    trial = _in_a_browser(run)
    played_well = [r for r in trial.generic if r.name == "how it is played changes how it goes"]
    assert len(played_well) == 1 and played_well[0].ok and "her own player came to" in played_well[0].why, played_well
    won = next(r for r in trial.generic if r.name == "it can be lost or won")
    assert won.ok and won.why.startswith("her own player played it"), won.why


def test_what_else_a_game_she_made_could_be_is_tried_as_the_game_is_and_leaves_it_as_it_was(tmp_path):
    """F26: what else a thing she made could be is what it is made of changed in one part (core/making/what_else_it_could_be.py),
    and each is tried as the thing itself is: on its page, and played by her own player. What came of each is kept by the kind
    of change, and what she made stays as it was."""
    import random

    from core.making.what_else_it_could_be import Record

    course = GameCourse(columns=6, rows=6, kinds=[{"name": "pawn", "moves": [{"how": "step", "dirs": "forward", "to": "empty"},
                                                                             {"how": "step", "dirs": "forward diagonal", "to": "rival"}]}],
                        start=[{"kind": "pawn", "side": "both", "rows": 2}],
                        ends=[{"when": "reach", "then": "wins"}, {"when": "no moves", "then": "loses"}])
    other = {"columns": 5, "rows": 5, "kinds": [{"name": "stone"}], "adds": [{"kind": "stone"}],
             "ends": [{"when": "line", "n": 4, "then": "wins"}, {"when": "full", "then": "draws"}]}
    record = Record()

    async def run(browser):
        made = maker._Maker("Race your pawns to the far side.", ask=None, write=None, work=Work("w", "Crossing"), folder=tmp_path, browser=browser)
        made.design = await made._begun_on(_game("Crossing", "Race your pawns to the far side.", IN_TURNS, "pawn"), KITS[IN_TURNS],
                                           KITS[IN_TURNS].taken(course))
        await made.coded([r.says for r in made.design.rules])
        await made.tried(quiet=True)
        before, code, played = made.design.course, made.parts.code(), set(made._played_already)
        tried = await made.what_else_it_could_be(most=3, others=[other], record=record, chance=random.Random(1))
        return made, before, code, played, tried

    made, before, code, played, tried = _in_a_browser(run)
    assert len(tried) == 3 and sum(record.tried.values()) == 3
    assert made.design.course == before and made.parts.code() == code
    assert all(change.course != before for change, _trial in tried)
    # Each that ran on its page was played by her own player as it was changed: a game played once is played once, so each
    # is a game she had not played.
    ran = [change for change, trial in tried if not trial.breaks()]
    assert len(set(made._played_already) - played) == len(ran), [c.said() for c, _t in tried]
    assert sum(record.held.values()) == sum(1 for _c, t in tried if all(r.ok for r in t.generic))


def test_what_else_a_kept_game_could_be_is_tried_from_its_folder_and_kept_beside_it(tmp_path, monkeypatch):
    """A program she kept is opened from its folder and what else it could be is tried there, beside the other programs she
    made on the same kit; every change tried is kept beside it (what_else.json), what came of each kind of change is kept
    with what has worked, and the program stays as it was. Her model is asked nothing."""
    import json

    from core.making.what_else_it_could_be import KEPT_AS, KINDS_OF_CHANGE
    from core.making.what_has_worked import Kept

    kept = Kept(tmp_path / "what_has_worked.json")
    monkeypatch.setattr(maker, "get_kept", lambda: kept)
    course = GameCourse(columns=6, rows=6, kinds=[{"name": "pawn", "moves": [{"how": "step", "dirs": "forward", "to": "empty"},
                                                                             {"how": "step", "dirs": "forward diagonal", "to": "rival"}]}],
                        start=[{"kind": "pawn", "side": "both", "rows": 2}],
                        ends=[{"when": "reach", "then": "wins"}, {"when": "no moves", "then": "loses"}])
    folder = tmp_path / "builds" / "crossing"
    folder.mkdir(parents=True)

    async def run(browser):
        made = maker._Maker("Race your pawns to the far side.", ask=None, write=None, work=Work("w", "Crossing"), folder=folder, browser=browser)
        made.design = await made._begun_on(_game("Crossing", "Race your pawns to the far side.", IN_TURNS, "pawn"), KITS[IN_TURNS],
                                           KITS[IN_TURNS].taken(course))
        await made.coded([r.says for r in made.design.rules])
        made.trial = await made.tried(quiet=True)
        await made.kept()
        before = json.loads((folder / "program.json").read_text("utf-8"))
        tried = await maker.what_else(folder, work=Work("w", "Crossing"), browser=browser, most=2)
        return before, tried

    before, tried = _in_a_browser(run)
    assert len(tried) == 2
    assert json.loads((folder / "program.json").read_text("utf-8"))["design"] == before["design"]
    rows = json.loads((folder / maker.WHAT_ELSE).read_text("utf-8"))["tried"]
    assert [row["said"] for row in rows] == [change.said() for change, _trial in tried]
    assert all(row["course"] != before["design"]["course"] for row in rows)
    counted = {kind: kept.counted(KEPT_AS.format(kind)) for kind in KINDS_OF_CHANGE}
    assert sum(t for t, _k in counted.values()) == 2 and (tmp_path / "what_has_worked.json").is_file()
    assert sum(k for _t, k in counted.values()) == sum(1 for row in rows if row["held"])


def test_a_change_taken_up_is_kept_as_the_game_where_it_holds_and_the_game_stays_as_it_was_where_not(tmp_path):
    """F26: a change she imagined, taken up, becomes what she made only where every check of a program on its kit holds of it."""
    import json

    course = GameCourse(columns=6, rows=6, kinds=[{"name": "pawn", "moves": [{"how": "step", "dirs": "forward", "to": "empty"},
                                                                             {"how": "step", "dirs": "forward diagonal", "to": "rival"}]}],
                        start=[{"kind": "pawn", "side": "both", "rows": 2}],
                        ends=[{"when": "reach", "then": "wins"}, {"when": "no moves", "then": "loses"}])
    folder = tmp_path / "builds" / "crossing"
    folder.mkdir(parents=True)
    taller = {**KITS[IN_TURNS].taken(course), "rows": 7}
    # Every square filled as it begins by pawns that only step onto an empty square: no piece can move, and no game is played.
    stuck = {**KITS[IN_TURNS].taken(course), "start": [{"kind": "pawn", "side": "both", "rows": 3}],
             "kinds": [{"name": "pawn", "moves": [{"how": "step", "dirs": "forward", "to": "empty"}]}], "ends": [{"when": "reach", "then": "wins"}]}

    async def run(browser):
        made = maker._Maker("Race your pawns to the far side.", ask=None, write=None, work=Work("w", "Crossing"), folder=folder, browser=browser)
        made.design = await made._begun_on(_game("Crossing", "Race your pawns to the far side.", IN_TURNS, "pawn"), KITS[IN_TURNS],
                                           KITS[IN_TURNS].taken(course))
        await made.coded([r.says for r in made.design.rules])
        made.trial = await made.tried(quiet=True)
        await made.kept()
        (folder / maker.WHAT_ELSE).write_text(json.dumps({"tried": [{"course": taller, "held": True}]}), encoding="utf-8")
        not_held = await maker.taken_up(folder, stuck, work=Work("w", "Crossing"), browser=browser)
        after_not = json.loads((folder / "program.json").read_text("utf-8"))["design"]["course"]
        held = await maker.taken_up(folder, taller, work=Work("w", "Crossing"), browser=browser)
        return not_held, after_not, held

    not_held, after_not, held = _in_a_browser(run)
    assert not all(r.ok for r in not_held.generic) and after_not["rows"] == 6, [(r.name, r.ok, r.why[:150]) for r in not_held.generic]
    assert all(r.ok for r in held.generic), [r.name for r in held.generic if not r.ok]
    assert json.loads((folder / "program.json").read_text("utf-8"))["design"]["course"]["rows"] == 7
    assert json.loads((folder / maker.WHAT_ELSE).read_text("utf-8"))["tried"][0]["taken_up"] > 0
