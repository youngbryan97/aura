"""An app that keeps things is built on the records kit: her readers read what is kept (core/making/what_an_app_keeps.py),
and the kit makes it a whole app (core/making/kits.py, core/making/pieces/kits.js). Her model is not asked what it keeps.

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
    RECKON,
    RECORDS,
    WORKING,
    Found,
    Given,
    GivenChoice,
    RecordAgain,
    RecordField,
    RecordFigure,
    RecordKind,
    RecordPractise,
    Records,
    Sums,
    examples_of,
    kit_for,
    records_taken,
    sums_taken,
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

_FLAT = Records(kinds=[
    RecordKind(name="Payment", many="Payments", icon="money", fields=[RecordField(name="What", kind="words", needed=True), RecordField(name="Paid by", kind="one Person"),
                                                                       RecordField(name="Amount", kind="money"), RecordField(name="For", kind="many People")]),
    RecordKind(name="Person", many="People", icon="users", fields=[RecordField(name="Name", kind="words", needed=True)])])
_PANTRY = Records(kinds=[RecordKind(name="Recipe", many="Recipes", icon="food", fields=[
    RecordField(name="Name", kind="words", needed=True), RecordField(name="Ingredients", kind="many words")])])

_APPS = [("Plant Care", "Keeps my plants and when each was watered.", _PLANTS, ["Add plant"]),
         ("Spanish Words", "Spanish words I am learning, practised as they come due.", _WORDS, ["Add word"]),
         ("Watchlist", "Films to see and whether each was seen.", _FILMS, ["Add film"]),
         ("Run Log", "Each run, how far and how long.", _RUNS, ["Add run"]),
         ("Dinner Party", "The guests, their allergies and the dishes.", _DINNER, ["Add guest", "Add dish"]),
         ("Flat Share", "Who paid for what, and who it was for.", _FLAT, ["Add payment", "Add person"]),
         ("Recipes", "Each recipe and what is in it.", _PANTRY, ["Add recipe"])]


class _Read:
    """What her readers read an app keeps, stood in for: how well they read is measured apart, on requests written for it."""

    def __init__(self, kept):
        self.kept = kept

    def records(self):
        return self.kept

    def said(self):
        return "Read from what was asked."


def _app(name: str, about: str) -> Design:
    return Design(name=name, kind="app", about=about, used=KEEPING, rules=[Rule(says=about)], state={"things": []},
                  pictures=[Picture(name="icon", kind="icon", shows="a notebook")])


@pytest.mark.parametrize(("name", "about", "kept", "controls"), _APPS, ids=[a[0] for a in _APPS])
def test_an_app_that_keeps_things_is_whole_on_the_kit_and_every_check_of_an_app_holds(tmp_path, monkeypatch, name, about, kept, controls):
    from core.making import what_an_app_keeps, what_an_app_works_out

    monkeypatch.setattr(what_an_app_keeps, "read", lambda asked: _Read(kept))
    # Nothing is read as worked out of it, so it stays on the records kit (tests/test_what_an_app_works_out.py has the rest).
    monkeypatch.setattr(what_an_app_works_out, "read", lambda asked, kinds: [])

    async def ask(prompt, schema, n, **_how):
        raise AssertionError("what an app keeps is read by her readers, and her model is not asked it")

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
    linked = Records(kinds=[RecordKind(name="Dish", many="Dishes", fields=[RecordField(name="Name", kind="words"), RecordField(name="In it", kind="many words"),
                                                                           RecordField(name="Cook", kind="one Chef")])])
    assert [f["name"] for f in records_taken(linked)["kinds"][0]["fields"]] == ["Name", "In it"], \
        "a list of words is kept, and a field that points at a kind not kept is left out"


def test_what_is_done_again_may_be_due_by_each_ones_own_number():
    """A plant keeper whose plants each need watering at a pace of their own: what is done again is due by the number field
    that holds each one's days, and an again whose days name no number field it has is left out."""
    fields = [RecordField(name="Name", kind="words"), RecordField(name="How often it needs watering", kind="number"),
              RecordField(name="Day I last watered it", kind="date"), RecordField(name="Pot", kind="words")]
    own = Records(kinds=[RecordKind(name="Plant", many="Plants", fields=fields,
                                    again=RecordAgain(field="Day I last watered it", every="How often it needs watering", says="Watered"))])
    assert records_taken(own)["kinds"][0]["again"] == {"field": "Day I last watered it", "every": "How often it needs watering", "says": "Watered",
                                                      "days_each": 1}
    for every in ("Pot", "How often", 0):
        wrong = own.model_copy(deep=True)
        wrong.kinds[0].again.every = every
        assert records_taken(wrong)["kinds"][0]["again"] is None, every
    # A pace in hours is less than a day, which a day field cannot hold.
    hours = own.model_copy(deep=True)
    hours.kinds[0].again.days_each = 1 / 24
    assert records_taken(hours)["kinds"][0]["again"] is None


def test_an_app_used_some_other_way_is_made_as_before(tmp_path, monkeypatch):
    from core.making import what_an_app_keeps

    monkeypatch.setattr(what_an_app_keeps, "read", lambda asked: None)
    design = _app("Tip", "Works out a tip.").model_copy(update={"used": "something else"})
    assert kit_for(design) is None
    assert kit_for(design.model_copy(update={"kind": "game", "used": KEEPING})) is None, "a kit for apps is never a game's"

    async def ask(prompt, schema, n, **_how):
        return None

    made = maker._Maker("x", ask=ask, write=None, work=Work("w", "x"), folder=tmp_path, browser=object())
    on = _app("Plant Care", "Keeps my plants.")
    assert asyncio.run(made._on_a_kit(on, KITS[KEEPING])) is on


_TIP = Sums(given=[Given(name="Bill", kind="money", start=60, least=0), Given(name="Tip", kind="percent", start=15, least=0, most=100),
                   Given(name="People", kind="whole number", start=2, least=1)],
            found=[Found(name="Each pays", sum="bill * (1 + tip / 100) / people", kind="money"), Found(name="Tip in all", sum="bill * tip / 100", kind="money")])
_LENGTHS = Sums(given=[Given(name="Length", kind="number", start=1),
                       Given(name="From", kind="choice", choices=[GivenChoice(name="metres", value=1), GivenChoice(name="feet", value=0.3048), GivenChoice(name="miles", value=1609.344)]),
                       Given(name="To", kind="choice", choices=[GivenChoice(name="feet", value=0.3048), GivenChoice(name="metres", value=1), GivenChoice(name="miles", value=1609.344)])],
                found=[Found(name="Length", sum="length * from / to", kind="number")])
_LOAN = Sums(given=[Given(name="Amount", kind="money", start=20000, least=0), Given(name="Rate", kind="percent", start=6, least=0.01, most=40),
                    Given(name="Years", kind="whole number", start=5, least=1, most=40)],
             found=[Found(name="Each month", sum="amount * (rate / 1200) / (1 - (1 + rate / 1200) ^ (-years * 12))", kind="money"),
                    Found(name="Paid in all", sum="12 * years * amount * (rate / 1200) / (1 - (1 + rate / 1200) ^ (-years * 12))", kind="money")])

_WORKED = [("Tip Split", "What each pays of a bill with the tip.", _TIP), ("Lengths", "A length in other units.", _LENGTHS),
           ("Loan", "What a loan costs each month.", _LOAN)]


@pytest.mark.parametrize(("name", "about", "sums"), _WORKED, ids=[w[0] for w in _WORKED])
def test_an_app_that_works_something_out_is_whole_on_the_kit_and_every_check_of_an_app_holds(tmp_path, monkeypatch, name, about, sums):
    _looked_up(monkeypatch, sums)

    async def ask(prompt, schema, n, **_how):
        assert schema is not Sums, "what an app works out is looked up (core/making/sums_looked_up.py), never her model's"

    async def write(*_a, **_k):
        raise AssertionError("an app on the kit is written from what it works out, and her model writes none of it")

    design = _app(name, about).model_copy(update={"used": WORKING})

    async def run(browser):
        made = maker._Maker(about, ask=ask, write=write, work=Work("w", name), folder=tmp_path, browser=browser)
        kit = kit_for(design)
        assert kit is not None and kit.name == RECKON
        made.design = await made._on_a_kit(design, kit)
        await made.coded([r.says for r in made.design.rules])
        trial = await try_page(page_of(made.design, made.parts.code(), tests=""), tmp_path / "trial.html", browser)
        return made, trial

    made, trial = _in_a_browser(run)
    assert made.design.pieces == [RECKON] and made.design.used == WORKING and "values" in made.design.state
    failing = [(r.name, r.why[:240]) for r in trial.generic if not r.ok]
    assert failing == [], failing
    said = " ".join(row.get("words", "") for row in made.work.seen()["happened"])
    assert all(f"{f.name} is proved to be worked out for every value that may be put in" in said for f in sums.found), said


def _looked_up(monkeypatch, sums):
    """What the app works out, as the lookup reads it from pages that bear it out, stood in for."""
    from core.making import sums_looked_up

    async def sums_of(asked):
        return sums_looked_up.Reading(sums=sums_taken(sums), said=["It works out what was asked (borne out by 2 sites)"])

    monkeypatch.setattr(sums_looked_up, "sums_of", sums_of)


def test_where_nothing_can_be_worked_out_past_an_edge_of_what_may_be_put_in_the_edge_is_moved_and_said(tmp_path, monkeypatch):
    """Bryan, 4 December 2026: accept any value in a set as true without verifying each, and refute what can be proved so routes
    that cannot be die by themselves. Every value of each result is worked out at once (core/making/pieces/numbers.js ranges);
    where a result cannot be worked out for any bill or tip, people are moved past it from where they begin."""
    no_edge = _TIP.model_copy(update={"given": [*_TIP.given[:2], Given(name="People", kind="whole number", start=2)]})
    _looked_up(monkeypatch, no_edge)

    async def ask(prompt, schema, n, **_how):
        assert schema is not Sums, "what an app works out is looked up, never her model's"

    async def run(browser):
        made = maker._Maker("tip", ask=ask, write=None, work=Work("w", "tip"), folder=tmp_path, browser=browser)
        return made, await made._on_a_kit(_app("Tip Split", "What each pays.").model_copy(update={"used": WORKING}), KITS[WORKING])

    made, design = _in_a_browser(run)
    assert [g["least"] for g in design.course["given"]] == [0, 0, 1], "people below 1 are refuted for every bill and tip, and nothing else moves"
    said = " ".join(row.get("words", "") for row in made.work.seen()["happened"])
    assert "People is now at least 1, for past it each pays cannot be worked out for anything else put in" in said, said


def test_a_sum_that_names_what_is_not_put_in_is_left_out():
    got = sums_taken(Sums(given=[Given(name="Bill", kind="money")], found=[Found(name="Half", sum="bill / 2"), Found(name="Each", sum="bill / people"),
                                                                           Found(name="Rounded", sum="round(bill, 0)")]))
    assert [f["name"] for f in got["found"]] == ["Half", "Rounded"]


@pytest.mark.parametrize(("name", "about", "kept", "controls"), _APPS, ids=[a[0] for a in _APPS])
def test_an_app_that_keeps_things_is_checked_by_what_it_keeps_and_her_model_writes_none_of_it(tmp_path, monkeypatch, name, about, kept, controls):
    """Bryan, 7 December 2026: "that's the speed i want ... for completed fully done and checked version". An app on the kit is
    written whole by the kit and checked by her system from what it keeps, and every check holds."""
    from core.making import what_an_app_keeps, what_an_app_works_out

    monkeypatch.setattr(what_an_app_keeps, "read", lambda asked: _Read(kept))
    monkeypatch.setattr(what_an_app_works_out, "read", lambda asked, kinds: [])

    async def ask(*_a, **_k):
        raise AssertionError("her model is asked nothing of an app on a kit once it is designed")

    async def write(*_a, **_k):
        raise AssertionError("her model writes none of an app on a kit, and none of its tests")

    async def run(browser):
        made = maker._Maker(about, ask=ask, write=write, work=Work("w", name), folder=tmp_path, browser=browser)
        made.design = await made._on_a_kit(_app(name, about), kit_for(_app(name, about)))
        await made.built()
        return made

    made = _in_a_browser(run)
    assert made.parts.tests and [r.says for r in made.design.rules] == made.has
    assert made.trial.rules and not made.trial.failing(), [(r.name, r.why) for r in made.trial.failing()]
    assert (tmp_path / "program.json").exists()


def test_what_an_app_is_checked_by_tells_it_from_a_broken_kit(tmp_path, monkeypatch):
    """Each of three breaks made in the records kit fails a check of the plant app: doing it again does nothing, removing
    does nothing, and what was changed is not kept."""
    from core.making import trying, what_an_app_keeps, what_an_app_works_out
    from core.making.what_an_app_is_checked_by import checks_of

    monkeypatch.setattr(what_an_app_keeps, "read", lambda asked: _Read(_PLANTS))
    monkeypatch.setattr(what_an_app_works_out, "read", lambda asked, kinds: [])
    whole = trying.bundle
    breaks = {"A plant is said to be late by when it was last watered, and watered today it is not": ('if (name === "again") {', 'if (name === "again") { return; '),
              "A plant can be removed": ('if (name === "remove") {', 'if (name === "remove") { return; '),
              "A plant can be changed": ("if (r) Object.assign(r, values);", "")}

    async def run(browser):
        made = maker._Maker("plants", ask=None, write=None, work=Work("w", "Plants"), folder=tmp_path, browser=browser)
        design = await made._on_a_kit(_app("Plant Care", "plants"), kit_for(_app("Plant Care", "plants")))
        checks = checks_of(design.course, "2026-12-07")
        design.rules = [Rule(says=says) for says, _ in checks]
        tests = "\n\n".join(test for _, test in checks)
        failed = {}
        for rule, (was, now) in breaks.items():
            assert was in whole(design.pieces)
            monkeypatch.setattr(trying, "bundle", lambda pieces, was=was, now=now: whole(pieces).replace(was, now, 1))
            trial = await try_page(page_of(design, maker.assembled(maker.kit_named(design.pieces[0]).written(design.course)), tests=tests),
                                   tmp_path / "trial.html", browser)
            failed[rule] = {r.name for r in trial.failing()}
        return failed

    for rule, failing in _in_a_browser(run).items():
        assert rule in failing, (rule, failing)


def _her_mind_chooses(monkeypatch, kind: str, kit: str | None) -> list:
    """Her mind, standing in, chooses ``kind`` and then the kit named ``kit`` (none, by hand); each design it was asked with."""
    from core.making import which_kind, which_kit

    class _Heard:
        chosen = kind

    async def kind_of(*_a, **_k):
        return _Heard()

    heard_with: list = []

    async def kit_of(asked, design, *, of=None):
        heard_with.append(design)
        return (maker.kit_named(kit) if kit else None), None

    monkeypatch.setattr(which_kind, "which_kind", kind_of)
    monkeypatch.setattr(which_kit, "which_kit", kit_of)
    return heard_with


def test_an_app_her_kit_holds_is_designed_with_no_design_of_her_models(tmp_path, monkeypatch):
    """Her mind chooses the kit before anything is designed, her readers read what it keeps, and her model is asked only what
    it is called. What it is is what was asked for. Its look is made by her system and is none she has given another program."""
    from core.making import what_an_app_keeps, what_an_app_works_out
    from core.making.design import Called, Look

    monkeypatch.setattr(what_an_app_keeps, "read", lambda asked: _Read(_PLANTS))
    monkeypatch.setattr(what_an_app_works_out, "read", lambda asked, kinds: [])
    heard_with = _her_mind_chooses(monkeypatch, "app", "records")
    asked_of_her_model: list = []

    async def ask(prompt, shape, _room):
        asked_of_her_model.append(shape)
        if shape is Called:
            return Called(name="Plant Care")
        raise AssertionError(f"her model is asked for {shape.__name__}")

    from core.making import pictures

    readied: list = []

    async def ready(paints):
        readied.append(paints)

    monkeypatch.setattr(pictures, "ready", ready)

    async def paints(*_args):
        return None

    async def run(browser):
        made = maker._Maker("an app for my plants and when each was watered", ask=ask, write=None, work=Work("w", "plants"),
                            folder=tmp_path, browser=browser)
        made.paints = paints
        design = await made.designed()
        await made.readying
        return made, design

    made, design = _in_a_browser(run)
    assert readied == [paints], "her painter is made ready while an app is designed, ahead of its icon"
    assert heard_with == [None], "her mind is asked which kit before anything is designed, and hears no design"
    assert asked_of_her_model == [Called]
    assert design is made.design and design.name == "Plant Care" and design.pieces == ["records"]
    assert design.about == "An app for your plants and when each was watered."
    assert design.course["kinds"][0]["name"] == "Plant" and made._a_kit_app() is not None
    assert design.look.ground and design.look != Look(), "a look of its own"
    assert made._kit_chosen is None, "what her mind chose is not carried on once it is built on"


def test_where_her_mind_builds_it_on_no_kit_her_model_designs_it_and_her_mind_hears_that_design(tmp_path, monkeypatch):
    from core.making import maker as making
    from core.making.design import Asked, Called

    heard_with = _her_mind_chooses(monkeypatch, "app", None)
    asked_of_her_model: list = []

    async def ask(prompt, shape, _room):
        asked_of_her_model.append(shape)
        if shape is Asked:
            return Asked(asks=["an app for my plants"])
        if isinstance(shape, type) and issubclass(shape, Design):
            return shape(name="Plants", kind="app", about="Plants.", rules=[Rule(says="plants are kept")], state={"plants": []})
        return None

    async def nothing(self, *_a, **_k):
        return ""

    monkeypatch.setattr(making._Maker, "_what_her_sources_say", nothing)
    made = making._Maker("an app for my plants", ask=ask, write=None, work=Work("w", "plants"), folder=tmp_path, browser=object())
    design = asyncio.run(made.designed())
    assert heard_with[0] is None and len(heard_with) == 2 and isinstance(heard_with[1], Design), \
        "asked before it was designed, and again with her model's design, which it hears and which decides nothing"
    assert Called not in asked_of_her_model and design.name == "Plants" and not design.course


def test_undo_steps_back_through_what_is_kept_and_never_through_where_one_is_looking(tmp_path, monkeypatch):
    """LIVE 7 December 2026 in her film app: a person was removed and the Films tab opened, and Undo only went back to the
    other tab. Opening a form and moving between tabs are no changes, and a change undone leaves the tab where it is."""
    from core.making import what_an_app_keeps, what_an_app_works_out

    monkeypatch.setattr(what_an_app_keeps, "read", lambda asked: _Read(_DINNER))
    monkeypatch.setattr(what_an_app_works_out, "read", lambda asked, kinds: [])

    async def run(browser):
        made = maker._Maker("dinner", ask=None, write=None, work=Work("w", "Dinner"), folder=tmp_path, browser=browser)
        about = "The guests, their allergies and the dishes."
        design = await made._on_a_kit(_app("Dinner Party", about), kit_for(_app("Dinner Party", about)))
        page = await browser.new_page()
        try:
            await page.set_content(page_of(design, maker.assembled(maker.kit_named(design.pieces[0]).written(design.course))))
            undo = page.locator("header .tool:has-text('Undo')")
            seen = {"at first": await undo.is_disabled()}
            await page.click("main button:has-text('Add guest')")
            seen["a form opened"] = await undo.is_disabled()
            await page.fill("input[placeholder='What the guest is called']", "Ana")
            await page.keyboard.press("Enter")
            await page.click("[role=tab]:has-text('Dishes')")
            await undo.click()
            seen["tab after undo"] = await page.locator("[role=tab][aria-selected=true]").inner_text()
            seen["undone"] = await undo.is_disabled()
            await page.click("[role=tab]:has-text('Guests')")
            seen["guests"] = await page.locator("main").inner_text()
            return seen
        finally:
            await page.close()

    seen = _in_a_browser(run)
    assert seen["at first"] and seen["a form opened"], seen
    assert "Dishes" in seen["tab after undo"] and seen["undone"], seen
    assert "No guests yet" in seen["guests"] and "Ana" not in seen["guests"], seen
