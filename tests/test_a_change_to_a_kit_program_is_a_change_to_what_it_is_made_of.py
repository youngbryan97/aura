"""A program on a kit whose data her model changed is what its data now says: the kit takes the change, a field called something
else is called so in every rule that read it, and the design follows it (core/making/kits.py ``made_of_as_changed``,
core/making/maker.py ``tried``).

LIVE 5 December 2026: her model, building in what she saw of a cycling log, renamed a ride's fields in the engine's data. The
design's example rides kept the old names, the app showed "undefined", and every check of an app that had held failed.
"""
from __future__ import annotations

import json

from core.making import maker
from core.making.design import Design, Picture, Rule
from core.making.kits import (
    ENGINE_APP,
    ON_ONE_ENGINE,
    EngineApp,
    engine_taken,
    made_of_as_changed,
    made_of_function,
)
from core.understanding.workbench import Work
from tests.test_making_programs import _in_a_browser

_RIDES = {
    "kinds": [{"name": "Ride", "many": "Rides", "fields": [{"name": "Cycling", "kind": "words"}, {"name": "How far i went", "kind": "number"},
                                                           {"name": "Date", "kind": "date"}]}],
    "figures": [{"label": "Longest", "how": "most", "of": "Rides", "field": "How far i went"}],
    "worked": [{"name": "This week", "sum": "sum(rides where within(date, 'this week'), how_far_i_went)", "kind": "number"},
               {"name": "Said", "sum": "'how_far_i_went is a word here'", "kind": "words"}],
}


def _written_with(data: dict, renamed: dict[str, str]) -> str:
    changed = json.loads(json.dumps(data))
    for f in changed["kinds"][0]["fields"]:
        f["name"] = renamed.get(f["name"], f["name"])
    return "made() {\n    return " + json.dumps(changed, indent=2) + ";\n  }"


def _renames_said(made) -> list[str]:
    return [row["words"] for row in made.work.seen()["happened"] if row.get("what") == "says" and "is called" in (row.get("words") or "")]


def test_a_field_called_something_else_is_called_so_in_every_rule_that_read_it():
    data = engine_taken(EngineApp(**_RIDES))
    assert made_of_function(ENGINE_APP, data) == "made"
    got = made_of_as_changed(ENGINE_APP, data, _written_with(data, {"Cycling": "Name", "How far i went": "Distance"}))
    assert got is not None
    now, names = got
    assert names == {"Cycling": "Name", "How far i went": "Distance"}
    assert [f["name"] for f in now["kinds"][0]["fields"]] == ["Name", "Distance", "Date"]
    assert now["worked"][0]["sum"] == "sum(rides where within(date, 'this week'), distance)"
    assert now["worked"][1]["sum"] == "'how_far_i_went is a word here'", "quoted words are words, and no name"
    assert now["figures"][0]["field"] == "Distance"


def test_what_says_what_it_was_or_cannot_be_read_is_no_change():
    data = engine_taken(EngineApp(**_RIDES))
    assert made_of_as_changed(ENGINE_APP, data, ENGINE_APP.written(data)["made"]) is None
    assert made_of_as_changed(ENGINE_APP, data, "made() { return { kinds: [] }; }") is None, "what is no JSON is not taken"


def test_a_changed_game_whose_kinds_have_no_name_for_many_is_taken_as_it_now_says():
    """A kind of piece is known by no name for many of it, and nothing of it is renamed. LIVE 11 December 2026 every changed
    game raised KeyError here, both kinds known by None."""
    from core.making.kits import IN_TURNS, KITS

    kit = KITS[IN_TURNS]
    data = kit.taken({"columns": 6, "rows": 6, "kinds": [{"name": "pawn", "moves": [{"how": "step", "dirs": "forward", "to": "empty"}]}],
                      "start": [{"kind": "pawn", "side": "both", "rows": 1}], "ends": [{"when": "reach", "then": "wins"}]})
    name = made_of_function(kit, data)
    got = made_of_as_changed(kit, data, kit.written({**data, "rows": 7})[name])
    assert got is not None and got[0]["rows"] == 7 and got[1] == {}


def test_a_program_whose_data_her_model_changed_is_whole_as_its_data_now_says(tmp_path):
    data = engine_taken(EngineApp(**_RIDES))
    design = Design(name="Cycling Log", kind="app", about="rides", used=ON_ONE_ENGINE, rules=[Rule(says="rides")], state={"things": []},
                    pictures=[Picture(name="icon", kind="icon", shows="a wheel")])

    async def ask(*_a, **_k):
        raise AssertionError("nothing here is asked of her model")

    async def run(browser):
        made = maker._Maker("rides", ask=ask, write=ask, work=Work("w", "rides"), folder=tmp_path, browser=browser)
        made.design = await made._begun_on(design, ENGINE_APP, data)
        await made.coded([r.says for r in made.design.rules])
        one_way = made.parts.copy()
        one_way.functions["made"] = _written_with(data, {"Cycling": "Name", "How far i went": "Distance"})
        await made.tried(one_way, quiet=True)
        said.append(len(_renames_said(made)))
        made.parts.functions["made"] = _written_with(data, {"Cycling": "Name", "How far i went": "Distance"})
        trial = await made.tried()
        return made, trial

    said: list[int] = []
    made, trial = _in_a_browser(run)
    assert said == [0] and len(_renames_said(made)) == 1, "a way of changing it that is tried is not said; the program as it stands is, once"
    got = made.design
    assert [f["name"] for f in got.course["kinds"][0]["fields"]] == ["Name", "Distance", "Date"]
    assert set(got.state["rides"][0]) >= {"name", "distance", "date"} and "how_far_i_went" not in got.state["rides"][0]
    failing = [(r.name, r.why[:240]) for r in trial.generic if not r.ok]
    assert failing == [], failing
