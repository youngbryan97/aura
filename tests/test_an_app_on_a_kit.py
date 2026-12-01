"""An app that keeps things is built on the records kit: her model says what is kept, and the kit makes it a whole app
(core/making/kits.py, core/making/pieces/kits.js).

Bryan, 30 November 2026, of what was left to build: "honestly, 9 & 10 take priority": a design system for apps beside the kits
for games. A dinner planner of 29 November opened on Save and Copy Plan with no way to put a guest or a dish in it; each app
her model wrote by hand from ui parts was only as whole as that one writing.
"""
from __future__ import annotations

import asyncio

import pytest

from core.making import maker
from core.making.design import Design, Picture, Rule
from core.making.kits import (
    KEEPING,
    KITS,
    RECORDS,
    RecordAgain,
    RecordField,
    RecordFigure,
    RecordKind,
    RecordPractise,
    Records,
    examples_of,
    kit_for,
    records_taken,
)
from core.making.trying import page_of, try_page
from core.understanding.workbench import Work
from tests.test_making_programs import _in_a_browser

_PLANTS = Records(kinds=[RecordKind(name="Plant", many="Plants", icon="leaf", fields=[
    RecordField(name="Name", kind="words", needed=True), RecordField(name="Kind", kind="choice", choices=["Fern", "Cactus", "Herb"]),
    RecordField(name="Last watered", kind="date"), RecordField(name="Notes", kind="long words")],
    again=RecordAgain(field="Last watered", every=7, says="Watered"))],
    figures=[RecordFigure(label="Plants", how="how many", of="Plants"), RecordFigure(label="Due now", how="due", of="Plants")])
_FILMS = Records(kinds=[RecordKind(name="Film", many="Films", icon="play", fields=[
    RecordField(name="Title", kind="words", needed=True), RecordField(name="Year", kind="number"),
    RecordField(name="Genre", kind="choice", choices=["Drama", "Comedy", "Horror"]), RecordField(name="Rating", kind="stars"),
    RecordField(name="Watched", kind="yes or no")], done="Watched")],
    figures=[RecordFigure(label="Films", how="how many", of="Films"), RecordFigure(label="Watched", how="how many done", of="Films")])
_RUNS = Records(kinds=[RecordKind(name="Run", many="Runs", icon="chart", fields=[
    RecordField(name="Where", kind="words", needed=True), RecordField(name="Day", kind="date", needed=True),
    RecordField(name="Distance", kind="number", unit="km", needed=True), RecordField(name="Time", kind="number", unit="min")])],
    figures=[RecordFigure(label="Total distance", how="total", of="Runs", field="Distance"),
             RecordFigure(label="Longest", how="most", of="Runs", field="Distance"), RecordFigure(label="Last run", how="latest", of="Runs", field="Day")])
_DINNER = Records(kinds=[
    RecordKind(name="Guest", many="Guests", icon="users", fields=[RecordField(name="Name", kind="words", needed=True), RecordField(name="Allergies", kind="words")]),
    RecordKind(name="Dish", many="Dishes", icon="food", fields=[RecordField(name="Name", kind="words", needed=True),
                                                               RecordField(name="Course", kind="choice", choices=["Starter", "Main", "Pudding"]),
                                                               RecordField(name="Ingredients", kind="long words")])],
    figures=[RecordFigure(label="Guests", how="how many", of="Guests"), RecordFigure(label="Dishes", how="how many", of="Dishes")])

_WORDS = Records(kinds=[RecordKind(name="Word", many="Words", icon="book", fields=[
    RecordField(name="Spanish", kind="words", needed=True), RecordField(name="English", kind="words", needed=True),
    RecordField(name="Topic", kind="choice", choices=["Food", "Home", "Travel"])], practise=RecordPractise(ask="Spanish", answer="English"))],
    figures=[RecordFigure(label="Words", how="how many", of="Words")])

_APPS = [("Plant Care", "Keeps my plants and when each was watered.", _PLANTS, ["Add plant"]),
         ("Spanish Words", "Spanish words I am learning, practised as they come due.", _WORDS, ["Add word"]),
         ("Watchlist", "Films to see and whether each was seen.", _FILMS, ["Add film"]),
         ("Run Log", "Each run, how far and how long.", _RUNS, ["Add run"]),
         ("Dinner Party", "The guests, their allergies and the dishes.", _DINNER, ["Add guest", "Add dish"])]


def _app(name: str, about: str) -> Design:
    return Design(name=name, kind="app", about=about, used=KEEPING, rules=[Rule(says=about)], state={"things": []},
                  pictures=[Picture(name="icon", kind="icon", shows="a notebook")])


@pytest.mark.parametrize(("name", "about", "kept", "controls"), _APPS, ids=[a[0] for a in _APPS])
def test_an_app_that_keeps_things_is_whole_on_the_kit_and_every_check_of_an_app_holds(tmp_path, name, about, kept, controls):
    asked = []

    async def ask(prompt, schema, n, **_how):
        asked.append(prompt)
        return kept if schema is Records else None

    async def write(*_a, **_k):
        raise AssertionError("an app on the kit is written from what it keeps, and her model writes none of it")

    design = _app(name, about)

    async def run(browser):
        made = maker._Maker(about, ask=ask, write=write, work=Work("w", name), folder=tmp_path, browser=browser)
        kit = kit_for(design)
        assert kit is not None and kit.name == RECORDS
        made.design = await made._on_a_kit(design, kit)
        await made.coded([r.says for r in made.design.rules])
        trial = await try_page(page_of(made.design, made.parts.code(), tests=""), tmp_path / "trial.html", browser)
        return made, trial

    made, trial = _in_a_browser(run)
    got = made.design
    assert got.pieces == [RECORDS] and got.used == KEEPING and got.course["kinds"]
    assert [c.input for c in got.controls] == controls
    for k in kept.kinds:
        many = k.many.lower()
        assert got.state[many] and got.state[many][0]["id"] == 1, "its design has one of each thing it keeps, as an example"
    assert "built on the records kit" in asked[0]
    failing = [(r.name, r.why[:240]) for r in trial.generic if not r.ok]
    assert failing == [], failing


def test_what_is_kept_is_taken_as_the_kit_can_keep_it():
    kept = Records(kinds=[RecordKind(name="Book", many="Books", fields=[RecordField(name="Title", kind="words"), RecordField(name="Read", kind="words")],
                                     done="Read", again=RecordAgain(field="Title"))],
                   figures=[RecordFigure(label="Pages", how="total", of="Books", field="Pages"), RecordFigure(label="Books", how="how many", of="Books"),
                            RecordFigure(label="Albums", how="how many", of="Albums")])
    data = records_taken(kept)
    assert data["kinds"][0]["done"] == "" and data["kinds"][0]["again"] is None, "done is a yes or no field, and again is on a day"
    wrong = Records(kinds=[RecordKind(name="Word", many="Words", fields=[RecordField(name="Spanish", kind="words")],
                                      practise=RecordPractise(ask="Spanish", answer="English"))])
    assert records_taken(wrong)["kinds"][0]["practise"] is None, "what is practised is asked and answered by fields it has"
    assert [f["label"] for f in data["figures"]] == ["Books"], "a figure of a field or a kind it does not have is left out"
    assert examples_of(KITS[KEEPING], data) == {"books": [{"id": 1, "title": "Book one", "read": "Book one"}]}


def test_an_app_used_some_other_way_is_made_as_before(tmp_path):
    design = _app("Tip", "Works out a tip.").model_copy(update={"used": "something else"})
    assert kit_for(design) is None
    assert kit_for(design.model_copy(update={"kind": "game", "used": KEEPING})) is None, "a kit for apps is never a game's"

    async def ask(prompt, schema, n, **_how):
        return None

    made = maker._Maker("x", ask=ask, write=None, work=Work("w", "x"), folder=tmp_path, browser=object())
    on = _app("Plant Care", "Keeps my plants.")
    assert asyncio.run(made._on_a_kit(on, KITS[KEEPING])) is on
