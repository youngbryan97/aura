"""What an app asked for works out of what it keeps is read by her own reader as the engine's rules, and her model fills in
none of it (core/making/what_an_app_works_out.py). Where anything is, the app is built on the engine.

Her entailment reader is stood in for here, so that what is done with what it reads is what is tested. How well it reads
is measured on requests written down before the reader was: see the module's own account.
"""
from __future__ import annotations

import pytest

from core.language.english_grammar import prewarm_english_grammar
from core.making import maker
from core.making import what_an_app_works_out as works_out
from core.making.design import Design, Picture, Rule
from core.making.kits import (
    KEEPING,
    ON_ONE_ENGINE,
    RECORDS,
    RecordField,
    RecordKind,
    Records,
    engine_taken,
    kit_for,
)
from core.making.trying import page_of, try_page
from core.understanding.workbench import Work
from tests.test_making_programs import _in_a_browser

_RUNS = Records(kinds=[RecordKind(name="Run", many="Runs", fields=[
    RecordField(name="Where", kind="words", needed=True), RecordField(name="Day", kind="date"),
    RecordField(name="Distance", kind="number", unit="km"), RecordField(name="Time", kind="number", unit="min")])])
_FLAT = Records(kinds=[
    RecordKind(name="Payment", many="Payments", fields=[RecordField(name="What", kind="words", needed=True), RecordField(name="Paid by", kind="one Person"),
                                                        RecordField(name="Amount", kind="money"), RecordField(name="For", kind="many People")]),
    RecordKind(name="Person", many="People", fields=[RecordField(name="Name", kind="words", needed=True)])])
_DINNER = Records(kinds=[
    RecordKind(name="Guest", many="Guests", fields=[RecordField(name="Name", kind="words", needed=True), RecordField(name="Cannot eat", kind="many words")]),
    RecordKind(name="Dish", many="Dishes", fields=[RecordField(name="Name", kind="words", needed=True), RecordField(name="In it", kind="many words")])])
_SALES = Records(kinds=[RecordKind(name="Sale", many="Sales", fields=[RecordField(name="What", kind="words", needed=True), RecordField(name="Amount", kind="money")])])


@pytest.fixture(scope="module", autouse=True)
def _grammar():
    prewarm_english_grammar()


@pytest.fixture
def bears(monkeypatch):
    """Her entailment reader bears out a sentence where any of ``out`` is in it, and nothing else; None where it cannot read."""
    from core.epistemics import what_her_record_refutes

    out: list[str] = []
    asked: list[str] = []

    def how_far(premise, hypotheses):
        asked.append(premise)
        if out == [None]:
            return None
        return [0.9 if any(o in h for o in out) else -0.4 for h in hypotheses]

    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", how_far)
    return out, asked


@pytest.mark.parametrize(("kept", "forms"), [
    (_RUNS, ["COUNT(Run)", "TOTAL(Run, Distance)", "AVG(Run, Time)", "MOST(Run, Distance)", "SPANS(Run, Distance, this week, last week)",
             "RATIO(Run, Time, Distance)", "AGE(Run, Day)", "DUE(Run, Day, Time)"]),
    (_FLAT, ["COUNT(Payment)", "PER(Payment, Amount, Paid by)", "SETTLE(Payment, Paid by, Amount, For)", "COUNTPER(Payment, Paid by)",
             "PER(Payment, Amount, For)", "COUNTPER(Payment, For)"]),
    (_DINNER, ["COUNT(Guest)", "CLASH(Guest, Cannot eat, Dish, In it)"]),
], ids=["runs", "flat share", "dinner"])
def test_every_working_is_of_the_kinds_read_and_the_engine_takes_every_rule_of_it(kept, forms):
    found = works_out.workings(works_out.as_read(kept))
    assert set(forms) <= {w.form for w in found}
    for w in found:
        data = engine_taken(works_out.engine_app(kept, [w]))
        assert [x["name"] for x in data["worked"]] == [x["name"] for x in w.worked], (w.form, w.worked)


def test_what_points_at_a_thing_is_what_names_it_or_what_lists_it():
    found = {w.form: w for w in works_out.workings(works_out.as_read(_FLAT))}
    assert found["PER(Payment, Amount, Paid by)"].worked[0]["sum"] == "sum(payments where paid_by = it, amount)"
    assert found["PER(Payment, Amount, For)"].worked[0]["sum"] == "sum(payments where has(for, it), amount)"
    assert found["COUNTPER(Payment, For)"].worked[0] == {"name": "How many payments", "of": "People", "sum": "count(payments where has(for, it))", "kind": "number"}
    assert "SETTLE(Payment, For, Amount, For)" not in found, "who pays is one, and those who share are many"


def test_a_field_is_said_as_the_thing_it_holds_by_its_first_closed_word():
    assert works_out.nominal("How much") == "how much"
    assert works_out.nominal("Cannot eat") == "what they cannot eat"
    assert works_out.nominal("In it") == "what is in it"
    assert works_out.nominal("Distance") == "the distance"


def test_what_is_worked_out_is_what_her_reader_bears_out_and_nothing_where_none_is(bears):
    out, asked = bears
    request = "An app for my running: each run, how far, and how far this week beside last week."
    out.append("set beside the same last week")
    got = works_out.read(request, works_out.as_read(_RUNS))
    assert [w.form for w in got] == ["SPANS(Run, Distance, this week, last week)", "SPANS(Run, Time, this week, last week)"]
    assert asked == [request], "what was asked is read whole, once"
    out[:] = []
    assert works_out.read(request, works_out.as_read(_RUNS)) == []
    out[:] = [None]
    assert works_out.read(request, works_out.as_read(_RUNS)) is None


def test_a_working_that_needs_a_day_gives_the_thing_one():
    spans = next(w for w in works_out.workings(works_out.as_read(_SALES)) if w.form == "SPAN(Sale, Amount, this month)")
    app = works_out.engine_app(_SALES, [spans])
    assert [(f.name, f.kind) for f in app.kinds[0].fields][-1] == ("Date", "date")
    assert [f.name for f in _SALES.kinds[0].fields] == ["What", "Amount"], "what was read is left as it was"
    assert engine_taken(app)["worked"][0]["sum"] == "sum(sales where within(date, 'this month'), amount)"


def test_a_working_already_worked_out_of_the_same_is_left_out():
    found = {w.form: w for w in works_out.workings(works_out.as_read(_RUNS))}
    twice = [found["TOTAL(Run, Distance)"], found["TOTAL(Run, Distance)"], found["COUNT(Run)"]]
    assert [w.name for w in works_out.engine_app(_RUNS, twice).worked] == ["Total distance", "How many runs"]


class _Read:
    def __init__(self, kept):
        self.kept = kept

    def records(self):
        return self.kept

    def said(self):
        return "Read from what was asked."


@pytest.mark.parametrize(("name", "kept", "forms", "controls"), [
    ("Run Log", _RUNS, ["SPANS(Run, Distance, this week, last week)", "MOST(Run, Distance)"], ["Add run"]),
    ("Flat Share", _FLAT, ["SETTLE(Payment, Paid by, Amount, For)", "COUNTPER(Payment, For)"], ["Add payment", "Add person"]),
], ids=["runs", "flat share"])
def test_an_app_that_works_something_out_of_what_it_keeps_is_whole_on_the_engine(tmp_path, monkeypatch, name, kept, forms, controls):
    from core.making import what_an_app_keeps

    found = {w.form: w for w in works_out.workings(works_out.as_read(kept))}
    monkeypatch.setattr(what_an_app_keeps, "read", lambda asked: _Read(kept))
    monkeypatch.setattr(works_out, "read", lambda asked, kinds: [found[f] for f in forms])

    async def ask(*_a, **_k):
        raise AssertionError("what an app keeps and works out is read by her readers, and her model is asked none of it")

    design = Design(name=name, kind="app", about=name, used=KEEPING, rules=[Rule(says=name)], state={"things": []},
                    pictures=[Picture(name="icon", kind="icon", shows="a notebook")])

    async def run(browser):
        made = maker._Maker(name, ask=ask, write=ask, work=Work("w", name), folder=tmp_path, browser=browser)
        kit = kit_for(design)
        assert kit is not None and kit.name == RECORDS
        made.design = await made._on_a_kit(design, kit)
        await made.coded([r.says for r in made.design.rules])
        trial = await try_page(page_of(made.design, made.parts.code(), tests=""), tmp_path / "trial.html", browser)
        return made, trial

    made, trial = _in_a_browser(run)
    got = made.design
    assert got.pieces == ["engine"] and got.used == ON_ONE_ENGINE
    assert [c.input for c in got.controls] == controls
    assert {w["name"] for f in forms for w in found[f].worked} <= {w["name"] for w in got.course["worked"]}
    failing = [(r.name, r.why[:240]) for r in trial.generic if not r.ok]
    assert failing == [], failing


def test_generated_ratio_names_can_hold_two_complete_field_names():
    long_fields = [RecordField(name=word * 40, kind="number") for word in ("W", "H")]
    kept = Records(kinds=[RecordKind(name="Measurement", many="Measurements", fields=long_fields)])
    ratio = next(w for w in works_out.workings(works_out.as_read(kept)) if w.form.startswith("RATIO("))
    app = works_out.engine_app(kept, [ratio])
    assert len(app.worked[0].name) == 85
    assert engine_taken(app)["worked"][0]["sum"] == f"{'w' * 40} / {'h' * 40}"


def test_workings_with_the_same_name_are_distinct_by_record_kind():
    found = works_out.workings(works_out.as_read(_DINNER))
    pair = [w for w in found if w.form.startswith("CLASH(")]
    assert len(pair) == 2
    app = engine_taken(works_out.engine_app(_DINNER, pair[:1]))
    repaired = works_out.with_working(app, pair[1])
    assert repaired is not None and {w["of"] for w in repaired["worked"]} == {"Dishes", "Guests"}
    assert works_out.with_working(repaired, pair[1]) is None


def test_clash_qualifies_the_outer_field_even_when_both_kinds_call_it_the_same():
    kinds = [{"name": name, "many": many, "fields": [{"name": "Tags", "kind": "many words"}]}
             for name, many in (("Guest", "Guests"), ("Dish", "Dishes"))]
    clash = next(w for w in works_out.workings(kinds) if w.form == "CLASH(Guest, Tags, Dish, Tags)")
    assert clash.worked[0]["sum"] == "names(guests where shares(tags, it.tags))"


@pytest.mark.asyncio
async def test_revision_uses_the_new_kit_data_in_the_first_trial():
    """An app that keeps things, designed again, is written whole by its kit from what it keeps now, and nothing is added to
    what it was: what her model had changed in it before goes with what it was (core/making/what_an_app_is_checked_by.py)."""
    from core.making.kits import ENGINE_APP
    from core.making.maker import Parts

    old = engine_taken(works_out.engine_app(_RUNS, []))
    new = engine_taken(works_out.engine_app(_RUNS, works_out.workings(works_out.as_read(_RUNS))[:1]))

    class Revision:
        asked = "Count the runs"
        design = Design(kind="app", name="Runs", about="A running log", pieces=[ENGINE_APP.name], course=old)
        parts = Parts(ENGINE_APP.written(old), "", "// retained test")
        parts.functions["view"] = "view(s, ui) { return engine.view(s, ui, this); /* kept */ }"
        built_from = None
        _a_kit_app = maker._Maker._a_kit_app
        _a_kit_game = maker._Maker._a_kit_game
        _on_a_kit_of_its_own = maker._Maker._on_a_kit_of_its_own

        async def designed(self, previous):
            self.design = previous.model_copy(update={"course": new})

        def tests_of_another_shape(self, _previous):
            return []

        async def added_where_it_is_not(self, _rules, _asked):
            raise AssertionError("an app that keeps things is written whole by its kit, and nothing is added to what it was")

        async def kept(self):
            pass

        async def built(self):
            self.built_from = self.design.course

    revision = Revision()
    await maker.maker_again(revision)()
    assert revision.built_from == new
