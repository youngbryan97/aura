"""An app that keeps things is tried on the engine with each thing the engine can work out of what it keeps, and with nothing
added, before her model is asked to mend it; the one its tests show least wrong is kept, where the words of the rule whose test
it makes hold bear it out (core/making/maker.py ``_worked_out_by_its_kit``, core/making/what_an_app_works_out.py
``with_working``, ``borne_by``).

LIVE 5 December 2026 a reading log asked for "how many pages I've read this month" was built on the records kit, which
nothing it was made of could hold that in, and her model's mends wrote the kit's view and figures over by hand.
"""
from __future__ import annotations

import datetime

from core.making import maker
from core.making import what_an_app_works_out as works_out
from core.making.design import Design, Rule
from core.making.kits import ENGINE, KEEPING, KITS, ON_ONE_ENGINE, RECORDS, RecordField, RecordKind, Records, records_taken
from core.understanding.workbench import Work
from tests.test_making_programs import _in_a_browser

_BOOKS = Records(kinds=[RecordKind(name="Book", many="Books", fields=[
    RecordField(name="Title", kind="words"), RecordField(name="Pages", kind="number"), RecordField(name="Finished", kind="date")])])


def _kinds(data: dict) -> list[dict]:
    return [{"name": k["name"], "many": k["many"], "fields": [{"name": f["name"], "kind": f["kind"]} for f in k["fields"]]} for k in data["kinds"]]


def test_what_is_kept_on_the_records_kit_is_kept_on_the_engine_with_what_it_works_out():
    data = records_taken(_BOOKS)
    month = next(w for w in works_out.workings(_kinds(data)) if w.form == "SPAN(Book, Pages, this month)")
    got = works_out.with_working(data, month)
    assert got is not None
    assert [f["name"] for f in got["kinds"][0]["fields"]] == ["Title", "Pages", "Finished"]
    assert [w["sum"] for w in got["worked"]] == ["sum(books where within(finished, 'this month'), pages)"]
    assert works_out.with_working(got, month) is None, "what it works out already is no change"
    plain = works_out.with_working(data, None)
    assert plain is not None and plain["kinds"] == got["kinds"] and plain["worked"] == []


def test_how_far_each_rule_bears_each_working_out_is_read_of_the_rule(monkeypatch):
    from core.epistemics import what_her_record_refutes

    candidates = works_out.workings(_kinds(records_taken(_BOOKS)))
    seen: list[str] = []

    def reader(premise, said):
        seen.append(premise)
        return [0.9 if " this month" in s else -0.5 for s in said]

    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", reader)
    got = works_out.borne_by({"How many pages were read this month is shown": candidates[:9]})
    assert seen == ["How many pages were read this month is shown"]
    assert got[("How many pages were read this month is shown", "the total of the pages over the books this month")] == 0.9
    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", lambda _premise, _said: None)
    assert works_out.borne_by({"a rule": candidates[:2]}) is None


def _this_month(_premise, said):
    return [0.9 if " this month" in s and "last month" not in s else -0.5 for s in said]


def _test_of(expected: str, *, books: list[tuple[str, int, str]]) -> str:
    rows = ", ".join(f'{{ id: {n + 1}, title: "{t}", pages: {p}, finished: "{d}" }}' for n, (t, p, d) in enumerate(books))
    return (f'test("How many pages were read this month is shown", t => {{\n  t.s = Object.assign({{}}, t.s, {{ books: [{rows}], next: {len(books) + 1} }});\n'
            f'  t.expect({expected}, "the pages read this month are shown");\n}});')


def _made_with(tmp_path, monkeypatch, test: str, reader=lambda _premise, _said: None):
    from core.epistemics import what_her_record_refutes

    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", reader)
    design = Design(name="Reading Log", kind="app", about="books read", used=KEEPING, rules=[Rule(says="How many pages were read this month is shown")],
                    state={"things": []})

    async def ask(*_a, **_k):
        raise AssertionError("nothing here is asked of her model")

    async def run(browser):
        made = maker._Maker("books, and how many pages I've read this month", ask=ask, write=ask, work=Work("w", "books"), folder=tmp_path,
                            browser=browser)
        made.design = await made._begun_on(design, KITS[KEEPING], records_taken(_BOOKS))
        await made.coded([r.says for r in made.design.rules])
        made.parts.tests = test
        made.trial = await made.tried(quiet=True)
        failing_before = [r.name for r in made.trial.failing()]
        kept = await made._worked_out_by_its_kit(made.trial.failing())
        return made, failing_before, kept

    return _in_a_browser(run)


def _books_this_month() -> str:
    today = datetime.date.today()
    long_ago = (today - datetime.timedelta(days=45)).isoformat()
    return _test_of('t.sees("150") && !t.sees("350")', books=[("One", 100, today.isoformat()), ("Two", 50, today.isoformat()), ("Three", 200, long_ago)])


def test_what_the_engine_works_out_of_what_it_keeps_is_kept_where_its_tests_hold_with_it_and_its_rule_says_it(tmp_path, monkeypatch):
    """Two books read today are read this week and this month as well: the test holds of any of them, and the rule bears out one."""
    made, failing_before, kept = _made_with(tmp_path, monkeypatch, _books_this_month(), _this_month)
    assert "How many pages were read this month is shown" in failing_before
    assert kept is True
    assert made.design.pieces == [ENGINE] and made.design.used == ON_ONE_ENGINE
    assert [w["sum"] for w in made.design.course["worked"]] == ["sum(books where within(finished, 'this month'), pages)"]
    assert [r.name for r in made.trial.rules if not r.ok] == []
    assert any(c.input == "Add book" for c in made.design.controls)
    said = [row["words"] for row in made.work.seen()["happened"] if row.get("what") == "says"]
    assert any(w.startswith("It works out the total of the pages over the books this month as well, on the engine") for w in said), said


def test_what_makes_a_test_hold_and_no_rule_it_holds_says_is_not_kept(tmp_path, monkeypatch):
    """A test that looks for a number holds of anything that shows it."""
    made, _failing, kept = _made_with(tmp_path, monkeypatch, _books_this_month(), lambda _premise, said: [-0.5] * len(said))
    assert kept is False
    assert made.design.pieces == [RECORDS] and made.design.used == KEEPING
    said = [row["words"] for row in made.work.seen()["happened"] if row.get("what") == "says"]
    assert any("of what no rule it held says" in w for w in said), said


def test_what_its_test_holds_with_is_not_kept_where_its_rule_bears_out_something_else_more(tmp_path, monkeypatch):
    """Replayed on her cycling log, the total of all rides held a test of last week's that reckoned its rides wrongly, and her
    reader bore last week out of the rule more."""
    def reader(_premise, said):
        return [0.95 if "over all the books" in s else 0.9 if " this month" in s and "last month" not in s else -0.5 for s in said]

    made, _failing, kept = _made_with(tmp_path, monkeypatch, _books_this_month(), reader)
    assert kept is False
    assert made.design.pieces == [RECORDS]


def test_where_her_reader_cannot_read_what_its_rules_say_nothing_worked_out_is_kept(tmp_path, monkeypatch):
    made, _failing, kept = _made_with(tmp_path, monkeypatch, _books_this_month())
    assert kept is False
    said = [row["words"] for row in made.work.seen()["happened"] if row.get("what") == "says"]
    assert any("her reader could not read whether its rules say it" in w for w in said), said


def test_where_nothing_it_can_work_out_holds_the_program_stays_on_its_kit(tmp_path, monkeypatch):
    test = _test_of('t.sees("words nothing here shows")', books=[("One", 100, datetime.date.today().isoformat())])
    made, _failing, kept = _made_with(tmp_path, monkeypatch, test)
    assert kept is False
    assert made.design.pieces == [RECORDS] and made.design.used == KEEPING
    assert "kept" in made.parts.functions and "made" not in made.parts.functions
