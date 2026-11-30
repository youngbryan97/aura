"""She learns from every mend, kept or not: how each way of mending goes against each sort of failure and for how long, what
was tried and made things worse, and which questions to her sources went into mends that were kept.

Bryan, 29 November 2026: "The mends kept and not kept ... are a great chance to learn what works, what doesnt, what to look for,
what to not look for ... how to improve future mends and searches ... Better questions about how to fix, what to fix, why
something fails". MEASURED that day over her kept works: a search kept 21% of what it tried in 20 seconds, small edits 8% in 71,
and her model's mends 11% in 85.
"""
from __future__ import annotations

import asyncio

import pytest

from core.making import maker, what_has_worked
from core.making.design import Control, Design, Rule
from core.making.trying import Result, Trial
from core.understanding.workbench import Work


@pytest.fixture
def kept(tmp_path, monkeypatch):
    record = what_has_worked.Kept(tmp_path / "what_has_worked.json")
    monkeypatch.setattr(maker, "get_kept", lambda: record)
    return record


@pytest.fixture
def near(monkeypatch):
    """Her encoder, as words shared: enough to tell one failure from another here."""
    import core.cognition.evidence_relevance as relevance

    def vectors(texts):
        words = sorted({w for t in texts for w in str(t).lower().split()})
        return [[float(w in str(t).lower().split()) for w in words] for t in texts]

    monkeypatch.setattr(relevance, "vectors_if_ready", vectors)


def test_the_way_that_keeps_most_for_its_time_is_tried_first(kept):
    for _ in range(9):
        kept.attempted(kind="game", way="small edits", against="a rule of its own", kept=False, seconds=70)
    kept.attempted(kind="game", way="small edits", against="a rule of its own", kept=True, seconds=70)
    for _ in range(4):
        kept.attempted(kind="game", way="searched", against="a rule of its own", kept=True, seconds=20)
    assert kept.first_ways("game", "a rule of its own", ["small edits", "her own", "searched"]) == ["searched", "her own", "small edits"]
    # Another sort of failure has a record of its own: nothing is known of it yet, and the order is as given.
    assert kept.first_ways("game", "it is drawn", ["small edits", "searched"]) == ["small edits", "searched"]
    assert kept.how_each_way_has_gone("game")["searched|a rule of its own"] == (4, 4, 80.0)


def test_what_was_tried_and_not_kept_is_told_to_the_mending_of_failures_like_it(kept, near):
    kept.attempted(kind="game", way="written by her model", against="a rule of its own", kept=False, seconds=80,
                   why="apples are collected when the hedgehog touches them", says="moved the hedgehog down each tick", broke=["it is drawn"])
    kept.attempted(kind="game", way="written by her model", against="a rule of its own", kept=False, seconds=80,
                   why="the lamp goes out at night", says="dimmed the lamp")
    kept.attempted(kind="game", way="written by her model", against="a rule of its own", kept=False, seconds=80,
                   why="a boat that reaches the rocks sinks", says="sank every boat")
    kept.attempted(kind="game", way="written by her model", against="a rule of its own", kept=True, seconds=80,
                   why="apples are collected when touched", says="kept, so not told as gone wrong")
    like = kept.went_wrong_like("game", "apples are not collected when the hedgehog touches them")
    assert like == ["apples are collected when the hedgehog touches them: moved the hedgehog down each tick (it broke it is drawn)"]


def test_the_questions_that_helped_are_found_for_failures_like_them(kept, near):
    kept.asked(kind="app", why="a clash of two dinners is not shown", question="How do calendars show two things at once?", source="web", helped=True)
    kept.asked(kind="app", why="a clash of two dinners is not shown", question="What is a dinner?", source="library", helped=False)
    kept.asked(kind="app", why="the total of a bill is wrong", question="How is a bill split?", source="her model", helped=True)
    kept.asked(kind="app", why="a run is not saved in its week", question="When does a week begin?", source="web", helped=True)
    assert kept.questions_like("app", "a clash of two meetings is not shown") == ["How do calendars show two things at once?"]
    assert kept.sources("app") == {"web": (2, 2), "library": (1, 0), "her model": (1, 1)}


def _maker(tmp_path) -> maker._Maker:
    async def nothing(*_a, **_k):
        return None

    made = maker._Maker("roll", ask=nothing, write=nothing, work=Work("w", "roll"), folder=tmp_path, browser=None)
    made.design = Design(name="Roll", kind="game", about="Roll.", rules=[Rule(says="a puddle ends it")], state={"x": 0},
                         controls=[Control(input="ArrowLeft", does="left")])
    made.trial = Trial(rules=[Result("a puddle ends it", False, "it went on")])
    return made


def test_the_cheap_ways_are_tried_in_the_order_that_keeps_most_and_each_try_is_kept_with_how_it_went(tmp_path, kept, monkeypatch):
    for _ in range(3):
        kept.attempted(kind="game", way="her own", against="a rule of its own", kept=True, seconds=10)
    made = _maker(tmp_path)
    order = []

    def a_way(name, keeps, tries=True):
        async def way(_failing):
            order.append(name)
            if tries:
                made._guessed_at.add(name)
            return keeps
        return way

    monkeypatch.setattr(made, "_her_own_mend", a_way("her own", False))
    monkeypatch.setattr(made, "_a_searched_mend", a_way("searched", False, tries=False))
    monkeypatch.setattr(made, "_small_edits", a_way("small edits", True))
    assert asyncio.run(made._the_ways_that_keep_most_first(made.trial.failing())) is True
    assert order == ["her own", "searched", "small edits"]
    gone = kept.how_each_way_has_gone("game")
    # A way that tried nothing is no try of it.
    assert gone["her own|a rule of its own"][:2] == (4, 3) and "searched|a rule of its own" not in gone and gone["small edits|a rule of its own"][:2] == (1, 1)


def test_a_mend_written_with_what_her_sources_said_keeps_each_question_with_whether_it_was_kept(tmp_path, kept):
    from core.making.consulting import Consulted, Said

    made = _maker(tmp_path)
    made._consulted_by["a puddle ends it"] = Consulted(["How do runners end?"], [Said("How do runners end?", "web", "a page", "On contact."),
                                                                               Said("", "her model", "asked", "End it on contact.")])
    asyncio.run(made._sources_came_to(made.trial.rules[0], kept=True))
    assert kept.sources("game") == {"web": (1, 1), "her model": (1, 1)}


#: A game whose puddle is touched a long way off: its contact is measured from the wrong place, and only that is wrong.
_ROLL = '''({
  initial() { return { x: 480, y: 500, puddles: [], t: 0, lost: false }; },
  update(s, e) { if (e.type !== "tick" || s.lost) return; s.t += e.dt; this.roll(s, e); for (const p of s.puddles) if (this.touches(s, p)) s.lost = true; },
  roll(s, e) { s.x += ((e.held.ArrowRight ? 1 : 0) - (e.held.ArrowLeft ? 1 : 0)) * 300 * e.dt; },
  touches(s, p) { return Math.hypot(s.x - p.x, s.y - p.y) < s.y; },
  score(s) { return Math.floor(s.t); },
  over(s) { return s.lost && { won: false, say: "Splash." }; },
  draw(s, g) { g.clear("#333"); g.circle(s.x, s.y, 20, "#a85"); },
})'''

_ROLL_TESTS = """
test("time passes", t => { t.tick(1); t.expect(t.s.t > 0.9, "time passes"); });
test("it rolls right", t => { t.hold("ArrowRight", 1); t.expect(t.s.x > 700, "it rolls"); });
test("a puddle far off is not touched", t => { t.s = { puddles: [{ x: 200, y: 200 }] }; t.tick(0.1); t.expect(!t.s.lost, "not touched"); });
"""


def test_each_test_says_which_functions_it_ran_and_the_fault_is_found_where_the_failing_ones_ran(tmp_path):
    from core.making.trying import page_of, try_page

    api = pytest.importorskip("playwright.async_api")

    async def run():
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no Chromium here: {exc}")
            try:
                design = Design(name="Roll", kind="game", about="Roll.", rules=[Rule(says="time passes")], state={"x": 0},
                                controls=[Control(input="ArrowLeft", does="left"), Control(input="ArrowRight", does="right")])
                return await try_page(page_of(design, _ROLL, tests=_ROLL_TESTS), tmp_path / "trial.html", browser)
            finally:
                await browser.close()

    trial = asyncio.run(run())
    ran = {r.name: set(r.ran) for r in trial.rules}
    assert {"update", "roll", "touches"} <= ran["a puddle far off is not touched"] and "touches" not in ran["time passes"]
    assert [r.name for r in trial.rules if not r.ok] == ["a puddle far off is not touched"]
    # And what the test read of the state at its end, as a test runner shows the values in an assertion that failed.
    assert next(r.why for r in trial.rules if not r.ok).endswith("at its end, what the test reads: lost true")
    assert maker.where_the_fault_is(trial)[0][0] == "touches"
    assert "Where the fault likeliest is" in maker._where_it_is_told(trial) and "touches (1.00)" in maker._where_it_is_told(trial)


def test_how_well_a_program_is_written_is_measured_where_it_is_hard_to_read_or_change():
    from core.making.how_well_written import how_well_written, what_to_write_better

    tangled = {"initial": "initial() { return { x: 480, speed: 300 }; }",
               "update": "update(s, e) {\n  const h = s.hero;\n  if (e.held.ArrowLeft) { if (s.x > 40) { s.x -= 300 * e.dt; } }\n"
                         "  if (e.held.ArrowRight) { if (s.x < 920) { s.x += 300 * e.dt; } }\n  s.speed = Math.min(s.speed + 15 * e.dt, 900);\n}",
               "draw": "draw(s, g) { g.circle(s.x, 500, 22, '#a85'); }"}
    got = how_well_written(tangled)
    # The numbers of how it goes are counted, and not where things are drawn or how it begins; a name given is not work done twice.
    assert (got.longest_is, got.unnamed, got.repeated, got.deepest) == ("update", 6, 0, 3)
    plain = {**tangled, "BEFORE_SPEED": "const SPEED = 300",
             "update": "update(s, e) {\n  const way = (e.held.ArrowRight ? 1 : 0) - (e.held.ArrowLeft ? 1 : 0);\n  s.x = this.within(s.x + way * SPEED * e.dt);\n}"}
    assert not how_well_written(tangled).better_than(how_well_written(tangled))
    told = what_to_write_better(tangled)
    assert "Numbers with no name in how it goes: 300 in update" in told and "its longest function, update" in told


@pytest.mark.parametrize("better", [True, False])
def test_what_holds_every_check_is_written_better_and_kept_only_where_it_is(tmp_path, kept, monkeypatch, better):
    made = _maker(tmp_path)
    made.parts = maker.Parts({"initial": "initial() { return { x: 0 }; }", "update": "update(s, e) { if (e.held.ArrowLeft) { if (s.x > 40) { s.x -= 300 * e.dt; } } }"})
    made.trial = Trial(rules=[Result("it moves", True)])
    rewritten = ("update(s, e) { if (e.held.ArrowLeft) s.x = Math.max(EDGE, s.x - SPEED * e.dt); }" if better else
                 "update(s, e) { if (e.held.ArrowLeft) { if (s.x > 40) { if (s.x > 41) { s.x -= 300 * e.dt; } } } }")

    async def write(prompt, n, **_how):
        assert "Every check of it holds" in prompt
        return f"Named its numbers.\n```js\nconst EDGE = 40;\nconst SPEED = 300;\n({{ {rewritten} }})\n```"

    async def tried(parts=None, what="", *, quiet=False):
        return Trial(rules=[Result("it moves", True)])

    async def kept_it():
        return tmp_path / "index.html"

    made.write = write
    monkeypatch.setattr(made, "tried", tried)
    monkeypatch.setattr(made, "kept", kept_it)
    asyncio.run(made.written_better())
    assert (made.parts.functions["update"] == rewritten) is better
    assert kept.how_each_way_has_gone("game")["written better|how well it is written"][:2] == (1, int(better))
    # Once for each way it is written; and what is written again as it is, is no try.
    asyncio.run(made.written_better())
    assert kept.how_each_way_has_gone("game")["written better|how well it is written"][0] == 1


def test_how_each_way_went_is_written_down_as_it_goes(tmp_path, kept):
    """Live, 29 November 2026: what was learned of each way of mending was held and never written, for only a kept mend wrote it."""
    made = _maker(tmp_path)
    asyncio.run(made._attempted("searched", made.trial.failing(), kept=False, began=0.0))
    again = what_has_worked.Kept(tmp_path / "what_has_worked.json")
    assert again.how_each_way_has_gone("game")["searched|a rule of its own"][:2] == (1, 0)


@pytest.mark.parametrize("the_tests_read_it_so", [False, True])
def test_where_tests_and_the_program_read_the_design_two_ways_one_reading_settles_all_of_them(tmp_path, kept, the_tests_read_it_so):
    """LIVE 29 November 2026 Fence Dash's tests put the squirrel's top on the fence and its program its middle. Settled a rule at a
    time, the readings said its y was its bottom edge for one rule and its middle for the next."""
    made = _maker(tmp_path)
    made.parts = maker.Parts({"update": "update(s, e) { s.y = s.fence - 16; }"}, "",
                             'test("a puddle ends it", t => { t.tick(1); t.expect(t.s.y === t.s.fence - 32, "on the fence"); });\n\n'
                             'test("a puddle ends it, tested again", t => { t.tick(2); t.expect(t.s.y === t.s.fence - 32, "still on the fence"); });')
    failing = [Result("a puddle ends it", False, "on the fence; at its end, what the test reads: y 284, fence 300", ran=("initial", "update")),
               Result("a puddle ends it, tested again", False, "still on the fence", ran=("initial", "update"))]
    for r in failing:
        made._tried_for[r.name] = ["snapped the top to the fence (not kept)", "moved y up by its height (not kept)"]
    asked, wrote = [], []

    async def ask(prompt, schema, n, *, given=""):
        asked.append(prompt)
        return maker.Settled(reading="a thing's y is where its middle is", tests_that_read_it_so=[the_tests_read_it_so, the_tests_read_it_so],
                             the_program_reads_it_so=not the_tests_read_it_so)

    async def write(prompt, n, *, given="", **_how):
        wrote.append(prompt)
        assert "The design means: a thing's y is where its middle is" in prompt
        return '```js\ntest("x", t => { t.tick(1); t.expect(t.s.y === t.s.fence - 16, "on the fence"); });\n```'

    made.ask, made.write = ask, write
    assert asyncio.run(made._readings_settled(failing)) is True
    # One reading for both, asked once, with both tests, the code they ran, and what was tried.
    assert len(asked) == 1 and "Test 1" in asked[0] and "Test 2" in asked[0] and "s.y = s.fence - 16" in asked[0] and "moved y up by its height" in asked[0]
    assert made.design.means["read so: a puddle ends it"] == "a thing's y is where its middle is"
    if the_tests_read_it_so:
        assert made._diagnosed["a puddle ends it"] == "The design means: a thing's y is where its middle is" and not wrote
    else:
        assert len(wrote) == 2 and "fence - 32" not in made.parts.tests
    # Settled once.
    assert asyncio.run(made._readings_settled(failing)) is False


def test_whoever_writes_an_app_is_told_the_labels_its_tests_find_its_controls_by(tmp_path):
    """MEASURED 29 November 2026: eleven of the Spanish trainer's failing tests looked for "Add Word Input" or "Word Input"."""
    from core.making.trying import labels_worked

    tests = 'test("a word is added", t => { t.type("Word Input", "casa = house"); t.click("Add Word"); t.expect(t.sees("casa")); });'
    assert labels_worked(tests) == ["Word Input", "Add Word"]
    made = _maker(tmp_path)
    made.design = made.design.model_copy(update={"kind": "app", "rules": [Rule(says="a word is added")]})
    made.parts.tests = tests
    told = made._its_tests(["a word is added"])
    assert "They find its controls by these labels" in told and "Word Input, Add Word" in told
    made.design = made.design.model_copy(update={"kind": "game"})
    assert "They find its controls" not in made._its_tests(["a word is added"])


def test_a_step_that_finds_her_model_away_waits_where_it_is_and_the_work_is_not_given_up(tmp_path, monkeypatch):
    """Bryan, 29 November 2026: "Why are projects and tasks canceled when her model runs out when it's not even the one doing a
    lot of this work?" One ask that found her model away gave up the whole try, and the request began again from nothing."""
    from core.rebuilding.her_model import HerModelIsAwayError
    from core.understanding import carrying_out

    monkeypatch.setattr(carrying_out, "AWAY_S", 0.0)
    answers = [HerModelIsAwayError("an empty answer"), HerModelIsAwayError("an empty answer"), "the design"]

    async def write(prompt, n, **_how):
        got = answers.pop(0)
        if isinstance(got, Exception):
            raise got
        return got

    made = maker._Maker("roll", ask=write, write=write, work=Work("w", "roll"), folder=tmp_path, browser=None)
    assert asyncio.run(made.write("design it", 100)) == "the design" and answers == []
    # Away for longer than carrying a request out waits, it is given up, as before.
    monkeypatch.setattr(carrying_out, "AWAY_TRIES", 2)
    answers[:] = [HerModelIsAwayError("an empty answer")] * 3
    with pytest.raises(HerModelIsAwayError):
        asyncio.run(made.write("design it", 100))


def test_a_program_kept_as_it_was_designed_is_built_from_its_design_when_gone_on_with(tmp_path, monkeypatch):
    made = _maker(tmp_path)
    made.parts = maker.Parts()
    built = []

    async def built_it():
        built.append(True)

    monkeypatch.setattr(made, "built", built_it)
    asyncio.run(made.gone_on_with())
    assert built == [True]


def test_a_page_tried_once_is_tried_once(tmp_path, monkeypatch):
    """Bryan, 29 November 2026: "How can we computationally get same output for less thermal". A round of mending tried the same
    page as it began, again after keeping it, and again putting back its best, a browser each time."""
    made = _maker(tmp_path)
    made.parts = maker.Parts({"update": "update(s, e) { s.x = 1; }"})
    calls = []

    async def try_page(html, where, browser):
        calls.append(html)
        return Trial(rules=[Result("a puddle ends it", "s.x = 2" in html)])

    monkeypatch.setattr(maker, "try_page", try_page)
    first = asyncio.run(made.tried(quiet=True))
    again = asyncio.run(made.tried(quiet=True))
    assert len(calls) == 1 and [r.ok for r in first.rules] == [r.ok for r in again.rules] == [False]
    # What is done to one trial is not done to the one kept.
    again.rules.append(Result("another", True))
    assert len(asyncio.run(made.tried(quiet=True)).rules) == 1
    changed = maker.Parts({"update": "update(s, e) { s.x = 2; }"})
    assert asyncio.run(made.tried(changed, quiet=True)).rules[0].ok and len(calls) == 2


def test_settings_written_among_the_parts_of_an_app_are_no_part_of_what_is_shown(tmp_path):
    """LIVE 29 November 2026 a watchlist's every film card showed "[object Object]": `ui.card(row, { opacity: 0.5 })` and
    `ui.list(rows)` of cards made already; and its Sort, read under "do" where a chooser sends "input", did nothing."""
    from core.making.trying import page_of, try_page

    api = pytest.importorskip("playwright.async_api")
    code = """({
  initial() { return { films: [], sort: "added", tab: "To watch" }; },
  update(s, e) { if (e.type === "do" && e.name === "sort") s.sort = e.value; if (e.type === "input" && e.name === "tab") s.tab = e.value; },
  view(s, ui) { return ui.column(ui.title("Films"), ui.card(ui.text("Alien", { weight: "bold" }), { opacity: 0.5 }), ui.row(ui.note("none yet"), { gap: 4 }),
    ui.list([ui.card(ui.text("Heat")), ui.card(ui.text("Ran"))]), ui.list([{ title: "Brazil", year: 1985 }]),
    ui.select("Sort", "sort", s.sort, [["added", "Date added"], ["title", "Title"]]), ui.tabs(["To watch", "Watched"], s.tab, "tab")); },
})"""

    async def run():
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no Chromium here: {exc}")
            try:
                design = Design(name="Films", kind="app", about="Films.", rules=[Rule(says="films are kept")], state={"films": []})
                return await try_page(page_of(design, code, tests=""), tmp_path / "trial.html", browser)
            finally:
                await browser.close()

    trial = asyncio.run(run())
    shown = next(r for r in trial.generic if r.name == "it is shown")
    assert shown.ok, shown.why
    # A list of parts made already, and of records with nothing to show each by; and a chooser read under "do", tabs under "input".
    used = next(r for r in trial.generic if r.name == "every control does something")
    assert used.ok, used.why


def test_a_change_found_by_searching_is_read_once(tmp_path):
    asked = []

    async def ask(prompt, schema, n, *, given=""):
        asked.append(prompt)
        return maker.Sensible(does_what_it_is_for=False, why="it inverts the empty state")

    made = _maker(tmp_path)
    made.ask = ask
    made.parts = maker.Parts({"view": "view(s, ui) { return s.rows.length === 0 ? ui.empty('x') : ui.list(s.rows); }"})
    found = maker.Parts({"view": made.parts.functions["view"].replace("=== 0", "!== 0")})
    for _ in range(3):
        assert asyncio.run(made._makes_sense(found, mend="changed `=== 0` to `!== 0`")) is False
    assert len(asked) == 1


def test_a_button_that_is_only_a_mark_is_told_to_say_what_it_does(tmp_path):
    """LIVE 29 November 2026 a watchlist's five stars were five buttons called "☆", and its tests asked for "Stars"."""
    from core.making.trying import page_of, try_page

    api = pytest.importorskip("playwright.async_api")

    def app(star: str) -> str:
        return """({
  initial() { return { rating: 0 }; },
  update(s, e) { if (e.type === "do" && e.name === "rate") s.rating = e.value; },
  view(s, ui) { return ui.column(ui.title("Rate"), ui.row(...[1, 2, 3].map((n) => ui.button(%s, "rate", n)))); },
})""" % star

    async def run(code):
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no Chromium here: {exc}")
            try:
                design = Design(name="Rate", kind="app", about="Rate.", rules=[Rule(says="a rating is kept")], state={"rating": 0})
                return await try_page(page_of(design, code, tests=""), tmp_path / "trial.html", browser)
            finally:
                await browser.close()

    bare = next(r for r in asyncio.run(run(app('n <= s.rating ? "\\u2605" : "\\u2606"'))).generic if r.name == "each button says what it does in words")
    assert not bare.ok and "\u2606" in bare.why
    said = next(r for r in asyncio.run(run(app('"Rate " + n'))).generic if r.name == "each button says what it does in words")
    assert said.ok
