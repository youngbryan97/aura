"""An app built on one engine (core/making/pieces/engine.js, core/making/kits.py ``EngineApp``) is whole, and every check
of an app holds of it in a page: one of a settings page whose words answer what is set, one that answers a toggle turned
off, one that settles who owes whom, one that moves by itself, and a little computer stepped through its memory. Each is
written by hand as the engine takes it; nothing learns from them. What reads a request into it is not built yet, so
nothing chooses the engine: an app is built on it only where it is made of it.
"""
from __future__ import annotations

import pytest

from core.making import maker
from core.making.design import Design, Picture, Rule
from core.making.kits import ENGINE_APP, ON_ONE_ENGINE, EngineApp, engine_taken, kit_named
from core.making.trying import page_of, try_page
from core.understanding.workbench import Work
from tests.test_making_programs import _in_a_browser

_SETTINGS = {
    "values": [{"name": "Show your uncertainty to others", "kind": "yes or no", "start": False},
               {"name": "How much of your attention do you owe the room", "kind": "percent", "least": 0, "most": 100, "start": 50},
               {"name": "When you fail, the sound is", "kind": "choice", "choices": ["silence", "a low bell", "laughter"]}],
    "words": [{"if": "show_your_uncertainty_to_others", "says": "Others can see when you are not sure."},
              {"if": "how_much_of_your_attention_do_you_owe_the_room > 70", "says": "You give the room most of you."},
              {"says": "When you fail: {when_you_fail_the_sound_is}."}],
}
_LETTING_GO = {
    "values": [{"name": "Retry", "kind": "yes or no", "start": True, "shown_if": "off_at = ''"}, {"name": "Off at", "kind": "words", "shown": "kept"}],
    "when": [{"changed": "Retry", "if": "not retry and off_at = ''", "set": {"off_at": "now()"}}],
    "words": [{"if": "off_at <> ''", "says": "Retry. You turned this off at {off_at}."}],
}
_FLAT = {
    "kinds": [{"name": "Person", "many": "People", "fields": [{"name": "Name", "kind": "words"}]},
              {"name": "Payment", "many": "Payments", "fields": [{"name": "What", "kind": "words"}, {"name": "Paid by", "kind": "one Person"},
                                                                  {"name": "Amount", "kind": "money"}, {"name": "For", "kind": "many People"}]}],
    "worked": [{"name": "Balance", "of": "People", "kind": "money",
                "sum": "sum(payments where paid_by = it, amount) - sum(payments where has(for, it), amount / count(for))"},
               {"name": "Settle up", "sum": "join(each(settle(people, name, balance), from + ' pays ' + to + ' ' + money(amount)), '; ')"}],
}
_COIN = {
    "values": [{"name": "Up for", "kind": "number", "shown": "kept"}],
    "when": [{"every": True, "if": "up_for < 4", "set": {"up_for": "up_for + dt"}}, {"done": "Toss again", "set": {"up_for": "0"}}],
    "words": [{"if": "up_for < 3", "says": "It has not decided yet."}, {"if": "up_for >= 3", "says": "It lands, almost as an afterthought."}],
}
_COMPUTER = {
    "values": [{"name": "At", "kind": "whole number", "shown": "kept"}, {"name": "Acc", "kind": "number", "shown": "kept"},
               {"name": "Halted", "kind": "yes or no", "shown": "kept"}],
    "kinds": [{"name": "Cell", "many": "Cells", "fields": [{"name": "Address", "kind": "number"}, {"name": "Op", "kind": "choice", "choices": ["LOAD", "ADD", "STORE", "HALT", "DATA"]},
                                                         {"name": "Arg", "kind": "number"}, {"name": "Value", "kind": "number"}]}],
    "worked": [{"name": "Here", "of": "Cells", "kind": "yes or no", "sum": "address = at", "tone": "good"},
               {"name": "Cell", "sum": "first(cells where address = at)", "shown": False}],
    "when": [{"done": "Step", "if": "not halted and cell.op = 'STORE'", "in": "Cells", "where": "address = cell.arg", "set": {"value": "acc"}},
             {"done": "Step", "if": "not halted", "set": {"acc": "if(cell.op = 'LOAD', first(cells where address = cell.arg).value, if(cell.op = 'ADD', acc + first(cells where address = cell.arg).value, acc))",
                                                          "halted": "cell.op = 'HALT'", "at": "if(cell.op = 'HALT', at, at + 1)"}},
             {"done": "Reset", "set": {"at": "0", "acc": "0", "halted": "false"}}],
    "words": [{"says": "At {at}. The accumulator holds {acc}."}],
}
_APPS = [("Personal Settings", _SETTINGS, ["Show your uncertainty to others", "How much of your attention do you owe the room", "When you fail, the sound is"]),
         ("Letting Go", _LETTING_GO, ["Retry"]),
         ("Flat Share", _FLAT, ["Add person", "Add payment"]),
         ("A Coin In The Air", _COIN, ["Toss again"]),
         ("Little Computer", _COMPUTER, ["Add cell", "Step", "Reset"])]


@pytest.mark.parametrize(("name", "made", "controls"), _APPS, ids=[a[0] for a in _APPS])
def test_an_app_on_one_engine_is_whole_and_every_check_of_an_app_holds(tmp_path, name, made, controls):
    design = Design(name=name, kind="app", about=name, used=ON_ONE_ENGINE, rules=[Rule(says=name)], state={"things": []},
                    pictures=[Picture(name="icon", kind="icon", shows="a mark")])

    async def ask(*_a, **_k):
        raise AssertionError("an app on the engine is written from what it is made of, and her model is asked none of it")

    async def run(browser):
        made_by = maker._Maker(name, ask=ask, write=ask, work=Work("w", name), folder=tmp_path, browser=browser)
        made_by.design = await made_by._begun_on(design, ENGINE_APP, engine_taken(EngineApp(**made)))
        await made_by.coded([r.says for r in made_by.design.rules])
        trial = await try_page(page_of(made_by.design, made_by.parts.code(), tests=""), tmp_path / "trial.html", browser)
        return made_by, trial

    made_by, trial = _in_a_browser(run)
    got = made_by.design
    assert got.pieces == ["engine"] and got.used == ON_ONE_ENGINE and got.course
    assert [c.input for c in got.controls] == controls
    failing = [(r.name, r.why[:240]) for r in trial.generic if not r.ok]
    assert failing == [], failing


def test_a_rule_that_reads_what_the_app_has_nowhere_is_left_out():
    data = engine_taken(EngineApp(values=[{"name": "Bill", "kind": "money"}],
                                  worked=[{"name": "Each", "sum": "bill / people"}, {"name": "Tip", "sum": "bill * 0.1"}, {"name": "Taxed", "sum": "tax(bill)"}],
                                  words=[{"says": "Each pays {bill / guests}."}, {"says": "The bill is {money(bill)}."}, {"says": "{Tip} on top."}]))
    assert [w["name"] for w in data["worked"]] == ["Tip"], "a rule reading what is nowhere, or calling what the engine cannot do, is left out"
    assert [w["says"] for w in data["words"]] == ["The bill is {money(bill)}.", "{Tip} on top."]
    assert kit_named("engine") is ENGINE_APP
