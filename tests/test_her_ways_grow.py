"""What the world engine can do grows from her own work: a way of moving a game asks for that the engine was not built with is
written by her model as one function under the engine's contract, tried by the system in a page, and kept where it holds, for
every game after (core/making/her_ways.py).

Bryan, 30 November 2026: "we need to generalize. not keep her to only certain apps. the point is the general ability."
"""
from __future__ import annotations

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

_ZIGZAG = "```js\n(s, o, k, dt) => { o.y += (k.speed || 120) * dt; o.x += Math.sin(s.t * 3 + o.phase) * 160 * dt; o.face = Math.cos(s.t * 3 + o.phase) > 0 ? 1 : -1; }\n```"
_NOWHERE = "```js\n(s, o, k, dt) => { o.x = o.x / 0 * 0; }\n```"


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
        made.design = await made._on_a_kit(_design(), KITS[CATCHING])
        await made.coded([r.says for r in made.design.rules])
        trial = await try_page(page_of(made.design, made.parts.code(), tests=""), tmp_path / "trial.html", browser)
        return made, trial

    made, trial = _in_a_browser(run)
    return made, trial, asked


def test_a_way_of_moving_the_engine_has_not_is_made_by_her_kept_and_offered_after(tmp_path):
    made, trial, asked = _made(tmp_path, _leaves(), [_ZIGZAG])
    assert [r.name for r in trial.generic if not r.ok] == []
    assert made.design.course["things"][0]["moves"] == "zigzags as it falls" and "ways" in made.parts.functions
    assert len(asked) == 1 and "(s, o, k, dt) =>" in asked[0] and "zigzags as it falls" in asked[0]
    assert [w.name for w in her_ways.kept()] == ["zigzags as it falls"]
    shape = world_shape()
    assert "zigzags as it falls" in shape.model_json_schema()["$defs"]["WorldThing"]["properties"]["moves"]["enum"], \
        "every game after can be made with it, chosen by its name"
    # The next game that names it is made with the way as it was kept: her model writes nothing for it.
    again, trial, asked = _made(tmp_path / "again", _leaves(moves="", said="").model_copy(update={"things": [
        WorldThing(name="Leaves", picture="leaf", worth=10, comes="from above", every=0.8, count=4, moves="something else", moves_said="zigzags as it falls")]}), [])
    assert asked == [] and "ways" in again.parts.functions and [r.name for r in trial.generic if not r.ok] == []


def test_a_way_that_does_not_hold_is_not_kept_and_the_thing_moves_as_it_comes(tmp_path):
    made, trial, asked = _made(tmp_path, _leaves(said="drifts nowhere"), [_NOWHERE, _NOWHERE])
    assert len(asked) == 2 and "did not hold" in asked[1] and "NaN" in asked[1], "the second try is told why the first did not hold"
    assert her_ways.kept() == [] and made.design.course["things"][0]["moves"] == "" and "ways" not in made.parts.functions
    assert [r.name for r in trial.generic if not r.ok] == []
