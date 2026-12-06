"""Her games are played as a person would play them and seen as they are played; what they draw is what was painted for
them; and going on with a program does not go round again.

LIVE 29 November 2026, Bryan, of a hedgehog game of hers: "she needs to actually physically see and test them". Its apples
were taken the moment they came into view, a puddle that was never painted was a red square, its painted hill was never
drawn, its score was drawn twice, and two days of going on with it wrote a test each time and tried the same mend each time.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from core.making import design as how
from core.making import maker
from core.making.design import Design, Picture, Rule
from core.making.trying import Result, Trial, page_of, try_page
from core.understanding.workbench import Work


def _in_a_browser(act):
    api = pytest.importorskip("playwright.async_api")

    async def run():
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no Chromium here: {exc}")
            try:
                return await act(browser)
            finally:
                await browser.close()

    return asyncio.run(run())


def _game(**over) -> Design:
    said = {"name": "Roll", "kind": "game", "about": "Roll down and miss the puddles.",
            "rules": [Rule(says="a puddle touched ends it", of="miss the puddles")],
            "state": {"x": 480, "puddles": [{"x": 480, "y": 0}], "t": 0, "lost": False},
            "controls": [how.Control(input="ArrowLeft", does="go left"), how.Control(input="ArrowRight", does="go right")]}
    return Design(**{**said, **over})


#: A puddle comes down the middle every two seconds; steering away from it is all there is to do.
DODGE = '''({
  initial() { return { x: 480, puddles: [], t: 0, next: 0.5, lost: false }; },
  update(s, e) {
    if (e.type !== "tick" || s.lost) return;
    s.t += e.dt; s.next -= e.dt;
    s.x = Math.max(40, Math.min(920, s.x + ((e.held.ArrowRight ? 1 : 0) - (e.held.ArrowLeft ? 1 : 0)) * 300 * e.dt));
    if (s.next <= 0) { s.puddles.push({ x: 480, y: -20 }); s.next = 2; }
    for (const p of s.puddles) { p.y += 260 * e.dt; if (Math.abs(p.y - 500) < 24 && Math.abs(p.x - s.x) < 60) s.lost = true; }
    s.puddles = s.puddles.filter((p) => p.y < 640);
  },
  score(s) { return Math.floor(s.t); },
  over(s) { return s.lost && { won: false, say: "Splash." }; },
  hud(s) { return [{ label: "Time", value: Math.floor(s.t) }]; },
  draw(s, g) { g.clear("#3a5a40"); g.rect(120, 0, 720, 600, "#8d6e63"); for (const p of s.puddles) g.ellipse(p.x, p.y, 50, 18, "#2b6cb0"); g.circle(s.x, 500, 22, "#6b4f2a"); },
})'''


def _failing(design: Design, code: str, tmp_path, painted: list[str] | None = None) -> dict[str, str]:
    trial = _in_a_browser(lambda browser: try_page(page_of(design, code, tests="", painted=painted), tmp_path / "trial.html", browser))
    return {r.name: r.why for r in trial.failing()}


def test_a_game_where_steering_matters_is_seen_to(tmp_path):
    assert _failing(_game(), DODGE, tmp_path) == {}


def test_a_game_where_nothing_the_player_does_matters_is_told(tmp_path):
    # The puddle comes down wherever the hedgehog is, so steering changes nothing of how any run ends.
    code = DODGE.replace("s.puddles.push({ x: 480, y: -20 })", "s.puddles.push({ x: s.x, y: -20 })").replace(
        "p.y += 260 * e.dt;", "p.y += 260 * e.dt; p.x = s.x;")
    why = _failing(_game(), code, tmp_path)["how it is played changes how it goes"]
    assert "nothing the player does comes to more than leaving it alone" in why and "left alone, it was lost" in why


def test_what_the_bar_above_shows_is_not_drawn_again(tmp_path):
    code = DODGE.replace('g.circle(s.x, 500, 22, "#6b4f2a"); }', 'g.circle(s.x, 500, 22, "#6b4f2a"); g.text("Time: " + Math.floor(s.t), 20, 20); }')
    why = _failing(_game(), code, tmp_path)["what is shown above it is not drawn again in it"]
    assert "“Time” (drawn as “time: " in why


def test_what_is_drawn_is_what_was_painted_and_what_was_painted_is_drawn(tmp_path):
    design = _game(pictures=[Picture(name="hill", kind="backdrop", shows="a hill"), Picture(name="puddle", kind="thing", shows="a puddle")])
    drawn = DODGE.replace('g.clear("#3a5a40");', 'g.backdrop("hill", { scroll: s.t * 260, vertical: true });').replace(
        'g.ellipse(p.x, p.y, 50, 18, "#2b6cb0");', 'g.picture("puddle", p.x, p.y, { size: 100 });')
    # The puddle could not be painted: what draws it is told, and so is the hill painted for it that nothing draws.
    failing = _failing(design, drawn, tmp_path, painted=["hill"])
    assert "the picture “puddle”, and there is no picture of that name" in failing["what it draws was painted for it"]
    assert "what was painted for it is drawn" not in failing
    unused = _failing(design, DODGE, tmp_path, painted=["hill", "puddle"])
    assert "“hill”, “puddle” were painted for it, and nothing draws them" in unused["what was painted for it is drawn"]
    assert not {"what it draws was painted for it", "what was painted for it is drawn"} & set(_failing(design, drawn, tmp_path, painted=["hill", "puddle"]))
    # Where nothing paints for it, what it draws is held to nothing.
    assert not {"what it draws was painted for it", "what was painted for it is drawn"} & set(_failing(design, drawn, tmp_path, painted=None))


def test_what_is_behind_everything_follows_on_from_itself_and_is_never_turned_over(tmp_path):
    """A backdrop is laid one copy after another as it scrolls. LIVE 5 December 2026 every other copy was turned over so that
    the copies met, and each tree at a meeting showed twice, as in a mirror, in a fox game of hers. Now each copy follows on
    from the last, cut where its far edge and its near one differ least. Painted redder from its left to its right, a copy
    turned over grows less red for as wide as it is; one that follows on, only where it is cut."""
    import base64
    import io

    from PIL import Image

    painted = Image.new("RGB", (320, 120))
    painted.putdata([(round(255 * x / 319), 40, 60) for _y in range(120) for x in range(320)])
    held = io.BytesIO()
    painted.save(held, format="PNG")
    design = _game(pictures=[Picture(name="far", kind="backdrop", shows="far off")])
    code = DODGE.replace('g.clear("#3a5a40");', 'g.backdrop("far", { scroll: 0 });')

    async def act(browser):
        page = await browser.new_page()
        await page.set_content(page_of(design, code, pictures={"far": "data:image/png;base64," + base64.b64encode(held.getvalue()).decode()},
                                       before="window.__still = true;"), wait_until="load")
        await page.wait_for_timeout(400)
        row = await page.evaluate("""() => { const c = document.querySelector('canvas'), x = c.getContext('2d');
          const d = x.getImageData(0, Math.floor(c.height / 3), c.width, 1).data; return Array.from({ length: c.width }, (_, i) => d[4 * i]); }""")
        await page.close()
        return row

    row = _in_a_browser(act)
    falls, longest, run = 0, 0, 0
    for a, b in zip(row, row[1:]):
        run = run + 1 if b < a else 0
        falls += b < a
        longest = max(longest, run)
    assert len(row) > 300 and max(row) - min(row) > 200
    assert longest < len(row) / 8 and falls < len(row) / 4


def test_a_game_is_looked_at_as_it_is_played_and_not_only_as_it_opens(tmp_path):
    from core.making.her_view import looked_at

    shots = _in_a_browser(lambda browser: looked_at(_game(), DODGE, "", browser))
    captions = [shot.caption for shot in shots]
    assert captions[0] == "as it opens" and len(captions) >= 3
    assert all(caption.startswith("as it is played, ") for caption in captions[1:])
    assert any("seconds into play" in caption for caption in captions)


def test_a_moment_of_play_is_opened_where_it_is_and_held_still(tmp_path):
    async def act(browser):
        page = await browser.new_page()
        state = {"x": 200, "puddles": [{"x": 480, "y": 300}], "t": 7.0, "next": 1, "lost": False}
        await page.set_content(page_of(_game(), DODGE, before=f"window.__playFrom = {json.dumps(state)}; window.__still = true;"), wait_until="load")
        await page.wait_for_timeout(300)
        seen = await page.evaluate("() => ({ panel: !!document.querySelector('.over'), bar: getComputedStyle(document.querySelector('.hud')).visibility, time: document.querySelector('.hud strong').textContent })")
        await page.close()
        opened = await browser.new_page()
        await opened.set_content(page_of(_game(), DODGE), wait_until="load")
        await opened.wait_for_timeout(200)
        before = await opened.evaluate("() => getComputedStyle(document.querySelector('.hud')).visibility")
        await opened.close()
        return seen, before

    seen, before = _in_a_browser(act)
    # In play from where it was, nothing over it, and the clock held where it was; and before play the bar above it is not had.
    assert seen == {"panel": False, "bar": "visible", "time": "7"} and before == "hidden"


class _Model:
    def __init__(self) -> None:
        self.asked: list[str] = []

    async def ask(self, prompt, schema, n, *, given=""):
        self.asked.append(prompt)
        return None

    async def write(self, prompt, n, *, warmth=0.2, given=""):
        self.asked.append(prompt)
        return ""


def _maker(tmp_path, model: _Model) -> maker._Maker:
    made = maker._Maker("roll", ask=model.ask, write=model.write, work=Work("w", "roll"), folder=tmp_path, browser=None)
    made.design = _game()
    made.parts = maker.Parts({"update": "update(s, e) { }"}, "", 'test("a puddle touched ends it", t => {});\n\ntest("a puddle touched ends it, tested again", t => {});')
    return made


def test_a_rule_is_tested_again_once_however_often_it_is_gone_on_with(tmp_path):
    model = _Model()
    made = _maker(tmp_path, model)
    failing = [Result("a puddle touched ends it", False, "it went on")]
    made.trial = Trial(rules=list(failing))
    assert asyncio.run(made._tested_again(failing)) is False and model.asked == []


def test_going_on_from_where_going_on_changed_nothing_is_as_far_as_it_goes(tmp_path, monkeypatch):
    model = _Model()
    made = _maker(tmp_path, model)
    rewrites: list[str] = []

    async def tried(*_a, **_k):
        return Trial(rules=[Result("a puddle touched ends it", False, "it went on"), Result("it rolls", True)])

    async def written_whole_again():
        rewrites.append(made.parts.code())
        return False

    monkeypatch.setattr(made, "tried", tried)
    monkeypatch.setattr(made, "_written_whole_again", written_whole_again)
    code, engine = maker._sha(made.parts.code()), maker.engine()
    made.came_from = {"code": code, "failing": ["a puddle touched ends it"], "again": 0, "engine": engine}
    assert asyncio.run(made._as_far_as_it_goes()) is False and not made.at_its_end
    made.came_from = {"code": code, "failing": ["it rolls"], "again": 1, "engine": "another"}
    assert asyncio.run(made._as_far_as_it_goes()) is False, "left by another engine and failing otherwise now, it is gone on with"
    made.came_from = {"code": code, "failing": ["a puddle touched ends it"], "again": 1, "engine": engine}
    assert asyncio.run(made._as_far_as_it_goes()) is True and made.at_its_end and len(rewrites) == 1
    said = " ".join(row.get("words", "") for row in made.work.seen()["happened"])
    assert "as far as I can take it as it is made: 1 of its 2 checks hold" in said
    # Written whole again from just there once already: not again.
    made.came_from = {"code": code, "failing": ["a puddle touched ends it"], "again": 2, "rewritten": code, "engine": engine}
    assert asyncio.run(made._as_far_as_it_goes()) is True and len(rewrites) == 1
    # Left so by another engine, and failing just as it did: tried as it was left, and left. LIVE 5 December 2026 every change to
    # the engine reopened every program left as far as it goes, Hedgehog Hill 35 times in ten days, holding not one check more.
    made.at_its_end, made.came_from = False, {"code": code, "failing": ["a puddle touched ends it"], "again": 2, "rewritten": code, "engine": "another"}
    asked = list(model.asked)
    assert asyncio.run(made._as_far_as_it_goes()) is True and made.at_its_end and len(rewrites) == 1
    assert model.asked == asked, "her model was asked nothing"
    # What fails having changed (a new check, say) is not where it was left: it is gone on with.
    made.came_from = {"code": code, "failing": ["something else"], "again": 3, "engine": engine}
    assert asyncio.run(made._as_far_as_it_goes()) is False


def test_what_mending_found_and_tried_is_kept_with_the_program(tmp_path):
    made = _maker(tmp_path, _Model())
    made.trial = Trial(rules=[Result("a puddle touched ends it", False, "it went on")])
    made._diagnosed = {"a puddle touched ends it": "the puddle is tested against the hedgehog's height"}
    made._tried_for = {"a puddle touched ends it": [f"mend {n}" for n in range(5)]}
    asyncio.run(made.kept())
    diagnosed, tried, stood = maker._mending_of(tmp_path)
    assert diagnosed == made._diagnosed and tried == {"a puddle touched ends it": ["mend 2", "mend 3", "mend 4"]}
    assert stood == {"code": maker._sha(made.parts.code()), "failing": ["a puddle touched ends it"], "again": 0, "rewritten": "", "engine": maker.engine(),
                     "exhausted_search": ""}
    # Kept again as it was, from where it was left: once more that changed nothing; twice, and it is at its end.
    made.came_from = stood
    asyncio.run(made.kept())
    assert maker._mending_of(tmp_path)[2]["again"] == 1 and not maker.at_its_end(tmp_path)
    made.came_from = maker._mending_of(tmp_path)[2]
    asyncio.run(made.kept())
    assert maker.at_its_end(tmp_path)


def test_a_function_written_as_left_as_it_was_leaves_it_as_it_was():
    from core.making.code_parts import patched

    parts = {"initial": "initial() { return { a: 1 }; }", "update": "update(s, e) { s.a++; }", "draw": "draw(s, g) { g.clear('#000'); }"}
    out, changed = patched(parts, "({\n  initial() { ... },\n\n  update(s, e) { s.a += 2; },\n  draw(s, g) { /* as it was */ },\n})")
    assert changed == ["update"] and out["initial"] == parts["initial"] and out["draw"] == parts["draw"]
    assert out["update"] == "update(s, e) { s.a += 2; }"


def test_a_working_that_parts_from_the_other_way_is_found_by_the_function_it_calls(tmp_path):
    made = _maker(tmp_path, _Model())
    made.parts = maker.Parts({"update": "update(s, e) { }", "touches": "touches(a, b) { return true; }"}, "",
                             'test("the hedgehog takes what it touches, worked out another way", t => { const got = t.call("touches", {}, {}); t.expect(got); });')
    made.trial = Trial(rules=[Result("the hedgehog takes what it touches, worked out another way", False, "it gives true")])
    parted = made._workings_that_part()
    assert [(a.function, a.claims) for a in parted] == [("touches", "the hedgehog takes what it touches")]
    made.trial = Trial(rules=[Result("the hedgehog takes what it touches, worked out another way", True)])
    assert made._workings_that_part() == []


@pytest.mark.parametrize("still", [False, True])
def test_where_nothing_the_player_does_matters_the_design_is_gone_back_to(tmp_path, monkeypatch, still):
    made = _maker(tmp_path, _Model())
    first = made.design
    made.trial = Trial(generic=[Result(maker.PLAY_MATTERS, False, "left alone, it was won after 9.0 seconds")], rules=[Result("a puddle touched ends it", True)])
    seen: dict[str, object] = {}

    async def designed(before=None, played=""):
        seen["played"] = played
        made.design = before.model_copy(update={"rules": [*before.rules, Rule(says="the hedgehog can be steered round a puddle")],
                                                "controls": [*before.controls, how.Control(input="ArrowUp", does="jump")]})
        return made.design

    async def tested(rules):
        seen["tested"] = rules

    async def added_where_it_is_not(rules, words=""):
        made.trial = Trial(generic=[Result(maker.PLAY_MATTERS, not still, "")], rules=[Result("a puddle touched ends it", True)])

    monkeypatch.setattr(made, "designed", designed)
    monkeypatch.setattr(made, "tested", tested)
    monkeypatch.setattr(made, "added_where_it_is_not", added_where_it_is_not)
    asyncio.run(made.something_to_play_for())
    assert "left alone, it was won" in seen["played"] and seen["tested"] == ["the hedgehog can be steered round a puddle"]
    # Kept where the player now has something to play for; put back where they still have not.
    assert (made.design is first) is still
    # Once: going back to it again is not what is done next.
    seen.clear()
    asyncio.run(made.something_to_play_for())
    assert seen == {}


def test_a_change_found_by_searching_that_takes_out_of_one_list_at_anothers_places_fails_a_check_of_its_code(tmp_path):
    """LIVE 29 November 2026 a search kept "changed `s.sparks` to `s.apples`": each apple went when a spark of its burst went out,
    and three more of its tests held. It is refused now by what its code says as written, and not by her model's reading of it:
    Bryan, 30 November 2026, the model is never "the authority or deciding factor"."""
    made = _maker(tmp_path, _Model())
    made.parts = maker.Parts({"update": "update(s, e) { for (let i = s.sparks.length - 1; i >= 0; i--) if (s.sparks[i].life <= 0) s.sparks.splice(i, 1); }"})
    found = maker.Parts({"update": made.parts.functions["update"].replace("s.sparks.splice", "s.apples.splice")})
    assert made._read_as_written(made.parts.code()).ok
    refused = made._read_as_written(found.code())
    assert not refused.ok and refused.name == maker.AS_WRITTEN and "takes out of `s.apples`" in refused.why


def test_what_a_test_asks_of_the_trial_as_a_function_it_has_as_a_value_is_read_as_the_value(tmp_path):
    tests = ('test("a puddle touched ends it", t => { t.s = { puddles: [{ x: 480, y: 500 }] }; t.tick(0.1); '
             't.expect(t.over() && !t.won() && t.score() === 0, "it ends"); });')
    trial = _in_a_browser(lambda browser: try_page(page_of(_game(), DODGE, tests=tests), tmp_path / "trial.html", browser))
    assert [(r.name, r.ok, r.why) for r in trial.rules] == [("a puddle touched ends it", True, "")]


def test_a_mend_that_gains_nothing_whole_is_tried_a_place_at_a_time(tmp_path, monkeypatch):
    """MEASURED 29 November 2026: 182 of 205 mends her model wrote were not kept, and 138 of those left more failing, most often
    by rewriting a whole function to change a few lines of it."""
    made = _maker(tmp_path, _Model())
    made.parts = maker.Parts({"update": "update(s, e) {\n  s.t += e.dt;\n  s.lost = false;\n  s.x = 0;\n}"})
    mend = maker.Parts({"update": "update(s, e) {\n  s.t += e.dt;\n  s.lost = s.hit;\n  s.x = 0;\n  s.t = NaN;\n}"})

    async def tried(parts=None, what="", *, quiet=False):
        code = (parts or made.parts).functions["update"]
        return Trial(rules=[Result("a puddle touched ends it", "s.lost = s.hit" in code), Result("time goes on", "NaN" not in code)])

    monkeypatch.setattr(made, "tried", tried)
    made.trial = asyncio.run(tried())
    got = asyncio.run(made._the_best_of(mend, made._wrong(made.trial)))
    assert got is not None
    parts, trial = got
    assert parts.functions["update"] == "update(s, e) {\n  s.t += e.dt;\n  s.lost = s.hit;\n  s.x = 0;\n}" and trial.failing() == []


def test_where_the_best_change_a_search_found_only_fits_its_tests_a_check_it_breaks_refuses_it(tmp_path, monkeypatch):
    """What fits its tests and not what the program is for is told by a check that fails with it, and never by her model's word."""
    from core.making.many_ways import Way
    from core.making.searching import Found, Mend

    made = _maker(tmp_path, _Model())
    made.parts = maker.Parts({"update": "update(s, e) { s.lost = false; s.t += e.dt; }"})
    ways = {"fits": "update(s, e) { s.lost = false || s.t > 0; s.t += e.dt; s.rolls = 1; }", "right": "update(s, e) { s.lost = s.hit; s.t += e.dt; }"}

    async def search(*_a, **_k):
        return Found(mends=[Mend(Way(n, 0, "swap", 0, 0, "", 0, name), ("a puddle touched ends it",)) for n, name in enumerate(ways)], tried=2)

    async def tried(parts=None, what="", *, quiet=False):
        code = (parts or made.parts).functions["update"]
        # Lost as soon as any time has passed: it is over before it can be played.
        return Trial(generic=[Result("it is not over before it can be played", "s.t > 0" not in code)],
                     rules=[Result("a puddle touched ends it", "s.lost = s.hit" in code or "||" in code), Result("time goes on", True),
                            Result("the hedgehog rolls", "s.rolls" in code)])

    from core.making import what_has_worked

    monkeypatch.setattr(maker, "get_kept", lambda: what_has_worked.Kept(tmp_path / "kept" / "what_has_worked.json"))
    monkeypatch.setattr(maker, "search", search)
    monkeypatch.setattr(maker, "made_with", lambda code, way: "({ " + ways[way.says] + " })")
    monkeypatch.setattr(maker, "is_believed", lambda m, f: True)
    monkeypatch.setattr(made, "tried", tried)
    made.trial = asyncio.run(tried())
    assert asyncio.run(made._a_searched_mend(made.trial.failing())) is True
    assert made.parts.functions["update"] == ways["right"]


def test_a_game_that_draws_its_own_title_is_told_the_window_has_its_start(tmp_path):
    """LIVE 29 November 2026 Fence Dash drew "FENCE DASH" and waited for Space under the window's own start panel."""
    code = DODGE.replace('g.circle(s.x, 500, 22, "#6b4f2a"); }', 'g.circle(s.x, 500, 22, "#6b4f2a"); if (s.t < 1) g.text("ROLL", 480, 200, { align: "center" }); }')
    why = _failing(_game(), code, tmp_path)["what is shown above it is not drawn again in it"]
    assert "“its name” (drawn as “roll”)" in why and "The window has its start, pause and end panels" in why
