"""Programs she makes: the pieces hold, code comes apart and goes together, a program is tried, and what fails is mended."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from core.making import design as how
from core.making import maker, pieces, searching
from core.making.code_parts import (
    BEFORE,
    assembled,
    each_test_in,
    parts_in,
    patched,
    python_patched,
)
from core.making.design import (
    Asked,
    Control,
    Design,
    Rule,
    in_proportion,
    left_out,
    with_every_ask,
)
from core.making.tools import Case, Cases, languages, try_tool
from core.making.trying import Result, as_object, page_of, site_of, try_page
from core.understanding.workbench import PutDown, Work, get_workbench, this_work, working_on

_CHANCE_JS = ("let seed=1;const rnd=()=>{seed=(seed*16807)%2147483647;return seed/2147483647},between=(a,b)=>a+rnd()*(b-a),"
              "int=(a,b)=>Math.floor(a+rnd()*(b-a+1)),pick=l=>l[Math.floor(rnd()*l.length)],shuffle=l=>{const o=l.slice();"
              "for(let i=o.length-1;i>0;i--){const j=Math.floor(rnd()*(i+1));[o[i],o[j]]=[o[j],o[i]]}return o},W=960,H=600,play=()=>{};")


#: What something draws, drawn with the frame's own pen: how much of the view is left bare, how many colours, and where.
_PAINTED_JS = ("const pen_ = (() => { " + (Path(maker.__file__).parent / "frame.js").read_text() + "\nreturn Frame.pen; })();"
               "const painted = (draw, t = 1) => { const c = document.createElement('canvas'); c.width = W; c.height = H;"
               "const x = c.getContext('2d', { willReadFrequently: true }); x.save(); draw(pen_(x, t)); x.restore(); const d = x.getImageData(0, 0, W, H).data;"
               "let bare = 0, sum = 0; const seen = new Set(); for (let i = 0; i < d.length; i += 4) { if (d[i + 3] === 0) bare++; "
               "if (i % 28 === 0) seen.add((d[i] >> 2) * 4096 + (d[i + 1] >> 2) * 64 + (d[i + 2] >> 2)); sum = (sum * 31 + d[i] + d[i + 1] + d[i + 2]) % 1e9; }"
               "return { bare: bare / (W * H), colours: seen.size, sum, at: (a, b) => [...d.slice((Math.round(b) * W + Math.round(a)) * 4, (Math.round(b) * W + Math.round(a)) * 4 + 4)] }; };")


@pytest.fixture(autouse=True)
def what_has_worked_here(tmp_path, monkeypatch):
    """What a test's programs taught stays in the test."""
    from core.making import what_has_worked

    kept = what_has_worked.Kept(tmp_path / "kept" / "what_has_worked.json")
    monkeypatch.setattr(maker, "get_kept", lambda: kept)
    return kept


def _in_a_browser(act):
    """What ``act(browser)`` gives, in a Chromium of its own."""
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


def _values(expressions: list[str]) -> list:
    async def act(browser):
        page = await browser.new_page()
        return [await page.evaluate(expression) for expression in expressions]

    return _in_a_browser(act)


# ── the pieces ───────────────────────────────────────────────────────

def test_every_piece_says_what_it_is_for_how_it_is_called_and_is_checked():
    held = pieces.pieces()
    assert len(held) >= 60
    for name, piece in held.items():
        assert piece.for_what and piece.calls and piece.code and piece.checks, name
        assert all(need in held for need in piece.needs), name
        assert f"const {name} =" in piece.code, name


def test_every_check_of_every_piece_holds():
    checks = [(name, check) for name, piece in pieces.pieces().items() for check in piece.checks]
    held = _values([f"() => {{ {_CHANCE_JS}{_PAINTED_JS}{pieces.bundle([name])}\n return ({check}); }}" for name, check in checks])
    assert [c for c, ok in zip(checks, held, strict=True) if ok is not True] == []


def test_reused_lit_figure_preserves_fresh_pixels_after_moving():
    same = _values([f"""() => {{
      {_CHANCE_JS}
      {_PAINTED_JS}
      {pieces.bundle(["figures", "light"])}
      const canvas = document.createElement("canvas");
      canvas.width = 180;
      canvas.height = 160;
      const ctx = canvas.getContext("2d", {{ willReadFrequently: true }});
      const g = pen_(ctx, 0);
      for (const lightName of ["day", "night"]) {{
        const lighting = light.of(lightName);
        for (const options of [{{ size: 38, t: 0 }}, {{ size: 42, t: 0 }}, {{ size: 38, t: 0.25 }}]) {{
          g.litPicture("bird", 45, 40, options, lighting);
          ctx.clearRect(0, 0, 180, 160);
          g.litPicture("bird", 80.25, 60.5, options, lighting);
          const reused = ctx.getImageData(0, 0, 180, 160).data;
          ctx.clearRect(0, 0, 180, 160);
          g.lit(80.25, 60.5, options.size, d => d.picture("bird", 0, 0, options), lighting);
          const fresh = ctx.getImageData(0, 0, 180, 160).data;
          if (!reused.some(value => value !== 0) || reused.some((value, at) => value !== fresh[at])) return false;
        }}
      }}
      return true;
    }}"""])
    assert same == [True]


def test_the_pieces_for_tools_hold():
    held = pieces.pieces("python")
    assert len(held) >= 14
    for name, piece in held.items():
        assert piece.for_what and piece.calls and piece.code and piece.checks, name
        space: dict = {}
        exec(compile(pieces.bundle([name], "python"), name, "exec"), space)  # noqa: S102 - the repository's own pieces
        for check in piece.checks:
            assert eval(check, space) is True, f"{name}: {check}"  # noqa: S102, S307 - the repository's own checks


def test_a_tool_has_the_pieces_it_calls_on_above_it(tmp_path):
    made = maker._Maker("x", ask=None, write=None, work=Work("w", "x"), folder=tmp_path, browser=None)
    made.design = _design(kind="tool", language="python", controls=[], state={})
    made._written("Here.\n```python\nimport sys\nprint(table([['a', 1]]))\n```", "it")
    whole = made.whole(made.parts)
    assert whole.index("def table(") < whole.index("import sys") and "def bars(" not in whole
    assert pieces.used_in("def table(x):\n    return x\ntable(1)", "python") == [], "its own function of that name is its own"


def test_a_piece_brings_what_it_stands_on_and_is_found_where_it_is_called():
    assert pieces.with_needs(["path", "mazes"]) == ["grid", "path", "mazes"]
    assert pieces.used_in("const d = vec.dist(a, b); this.grid.x; s.timers.y") == ["vec"]


# ── code in its parts ────────────────────────────────────────────────

CODE = '''const SPEED = 4;
function near(a, b) { return Math.hypot(a.x - b.x, a.y - b.y) < 10; } // a, b
({
  // how it begins, with a comma
  initial() { return { x: 1, list: [1, 2], say: `a ${[1, 2].map((n) => { return n; }).join(",")} b` }; },
  update(s, e) { if (/[,}]/.test("x")) return s; const q = "a, {b}"; s.x += SPEED; return s; },
  score: (s) => s.x / 2,
});'''


def test_code_comes_apart_by_its_functions_and_goes_together_again():
    parts = parts_in(CODE)
    assert list(parts) == [BEFORE + "SPEED", BEFORE + "near", "initial", "update", "score"]
    assert parts_in(assembled(parts)) == parts


def test_a_change_takes_the_place_of_what_it_names_and_leaves_the_rest():
    parts = parts_in(CODE)
    new, changed = patched(parts, "({ update(s, e) { s.x = 9; }, more(s) { return 1; } })")
    assert changed == ["update", "more"] and "s.x = 9" in new["update"]
    assert new["initial"] == parts["initial"] and new[BEFORE + "near"] == parts[BEFORE + "near"]


@pytest.mark.parametrize("code", [
    "const game = { initial() { return {}; }, update(s, e) {} };\nexport default game;",
    "function initial() { return { a: 1 }; }\nfunction update(s, e) { s.a++; }",
    "export default { initial() { return {}; }, update(s, e) {} }",
])
def test_code_is_taken_however_it_was_written(code):
    assert {"initial", "update"} <= set(parts_in(code))


def test_a_line_quoted_from_a_function_is_no_part_of_the_program():
    said = "const lid = s.kite.letters.pop();\nconst FAR = 40;\nconst near = (s) => s.x < FAR;\n({ update(s, e) { const L = s.letters[0]; } })"
    assert list(parts_in(said)) == [BEFORE + "FAR", BEFORE + "near", "update"]
    assert parts_in("const L = s.letters.find(l => l.id === lid);") == {}


def test_an_object_is_had_from_whatever_gives_one():
    ways = ["({ a() { return 1; } })", "{ a() { return 1; } }", "const p = { a() { return 1; } };",
            "const K = 1; ({ a() { return K; } })", "function update() { return 1; }", "const p = (() => { return { a() { return 1; } }; })();"]
    assert _values([f"() => {{ const o = {as_object(code)}; return (o.a || o.update)(); }}" for code in ways]) == [1] * len(ways)


def test_a_test_that_was_cut_off_is_left_out_and_takes_no_other_with_it(tmp_path):
    cut = TESTS + '\ntest("cut off", t => { t.tick(1); if (t.s.lamp'
    before, found = each_test_in("const K = 1;\n" + cut)
    assert before.strip() == "const K = 1;" and [name for name, _text in found] == ["a moth that is caught is saved", "it ends when the lamp is out", "hollow"]
    trial = _tried(page_of(_design(pieces=["vec"]), GOOD, tests=cut + "); ) }"), tmp_path)
    assert trial.failing() == []


TOOL = """import sys

LIMIT = 3


def shout(word):
    return word.upper()


# says it
def main():
    print(shout(sys.argv[1])[:LIMIT])


if __name__ == "__main__":
    main()
"""


def test_a_tool_is_changed_by_the_functions_that_change():
    new, changed = python_patched(TOOL, "import json\n\ndef shout(word):\n    return soft(word) + '!'\n\n\ndef soft(word):\n    return word.lower()\n")
    assert set(changed) == {"import import json", "shout", "soft"}
    space: dict = {"__name__": "x"}
    exec(compile(new, "t", "exec"), space)  # noqa: S102 - the test's own text
    assert space["shout"]("AB") == "ab!" and space["LIMIT"] == 3 and new.rstrip().endswith("main()") and "# says it" in new
    assert python_patched(TOOL, TOOL.replace("upper", "lower"))[1] == ["it"], "a whole file is taken whole"
    assert python_patched(TOOL, "from __future__ import annotations\n\ndef shout(word):\n    return word\n")[0].startswith("from __future__")
    assert python_patched(TOOL, "def broken(:")[0] == "def broken(:"


# ── the design ───────────────────────────────────────────────────────

def _design(**over) -> Design:
    said = {"name": "Moth Lamp", "kind": "game", "about": "Keep the moths from the lamp.",
            "rules": [Rule(says="a moth that is caught is saved", of="catch the moths"), Rule(says="it ends when the lamp is out")],
            "state": {"x": 0, "moths": [{"x": 1, "y": 1}], "saved": 0, "lamp": 3},
            "controls": [how.Control(input="pointer", does="move the hand")]}
    return Design(**{**said, **over})


def test_everything_asked_for_is_a_rule_in_their_own_words_where_no_rule_is_of_it():
    design = with_every_ask(_design(), ["catch the moths", "in the rain"])
    assert [rule.says for rule in design.rules] == ["a moth that is caught is saved", "it ends when the lamp is out", "in the rain"]


def test_a_design_that_is_not_whole_says_so():
    assert left_out(_design()) == []
    assert left_out(_design(controls=[], state={})) == ["it has no controls", "it has no state"]


def test_a_small_request_is_not_given_forty_rules():
    rules = [*(Rule(says=f"theirs {n}", of="catch the moths") for n in range(18)), *(Rule(says=f"expected {n}") for n in range(18))]
    kept = in_proportion(_design(rules=rules), ["I want to catch the moths"])
    assert len(kept) == 2 * how.A_FEW and kept[0].says == "theirs 0"


# ── trying one ───────────────────────────────────────────────────────

GOOD = '''({
  initial() { return { x: W / 2, y: H / 2, moths: [], next: 0.5, saved: 0, lamp: 3, t: 0 }; },
  update(s, e) {
    if (e.type === "pointer") { s.x = e.x; s.y = e.y; }
    if (e.type === "tick") {
      s.t += e.dt; s.next -= e.dt;
      if (s.next <= 0) { s.next = 1; const a = rnd() * 6.28; s.moths.push({ x: W / 2 + Math.cos(a) * 400, y: H / 2 + Math.sin(a) * 280 }); }
      for (const m of s.moths) {
        const d = Math.hypot(W / 2 - m.x, H / 2 - m.y) || 1; m.x += ((W / 2 - m.x) / d) * 70 * e.dt; m.y += ((H / 2 - m.y) / d) * 70 * e.dt;
        if (d < 24) { m.gone = true; s.lamp--; } else if (vec.dist(s, m) < 34) { m.gone = true; s.saved++; }
      }
      s.moths = s.moths.filter((m) => !m.gone);
    }
  },
  score(s) { return s.saved; },
  over(s) { return s.lamp <= 0 && { won: false, say: "The lamp went out." }; },
  hud(s) { return [{ label: "Lamp", value: s.lamp }]; },
  draw(s, g) { g.sky("#11142a", "#1d1233"); g.circle(W / 2, H / 2, 30, "#ffd977"); for (const m of s.moths) g.circle(m.x, m.y, 9, "#cfc7ff"); g.circle(s.x, s.y, 30, null, { stroke: "#9fe8ff" }); },
})'''
TESTS = '''test("a moth that is caught is saved", t => { t.s.moths = [{ x: 500, y: 100 }]; t.s.next = 9; t.point(500, 100, 0.1); t.expect(t.score === 1, "score " + t.score); });
test("it ends when the lamp is out", t => { t.s.lamp = 1; t.s.next = 9; t.s.x = 0; t.s.moths = [{ x: W / 2 + 26, y: H / 2 }]; t.tick(1); t.expect(t.over, "still going"); });
test("hollow", t => t.expect(t.s.lamp === 3));'''


def _tried(html: str, tmp_path: Path):
    return _in_a_browser(lambda browser: try_page(html, tmp_path / "trial.html", browser))


def test_a_program_that_works_is_seen_to(tmp_path):
    trial = _tried(page_of(_design(pieces=["vec"]), GOOD.replace("vec.dist", "this.vec.dist").replace("rnd() * 6.28", "this.between(0, 6.28)"), tests=TESTS), tmp_path)
    assert [r.name for r in trial.failing()] == []
    assert any("scored" in r.why for r in trial.generic) and trial.hollow == ["hollow"]


@pytest.mark.parametrize(("change", "named"), [
    (("s.saved++", "s.saved += 0"), "it can be scored in"),
    (("s.lamp--", "s.lamp += 0"), "it can be lost or won"),
    (("if (e.type === \"pointer\") { s.x = e.x; s.y = e.y; }", ""), "Mouse does something (move the hand)"),
    (("rnd() * 6.28", "Math.random() * 6.28"), "it is the same twice from the same beginning"),
    (("s.t += e.dt;", "s.t += undefined;"), "it runs without breaking, whatever is pressed"),
    (("g.sky(\"#11142a\", \"#1d1233\");", "nothing.there();"), "it is drawn"),
    (("lamp: 3, t: 0", "t: 0"), "its state is as it was designed"),
    (("draw(s, g) { g.sky(", "draw(s, g) { const until = performance.now() + 20; while (performance.now() < until); g.sky("),
     "it is quick enough"),
])
def test_a_program_with_something_wrong_is_told_what(tmp_path, change, named):
    assert change[0] in GOOD
    trial = _tried(page_of(_design(pieces=["vec"]), GOOD.replace(*change), tests=TESTS), tmp_path)
    assert named in [r.name for r in trial.failing()], [(r.name, r.why) for r in trial.failing()]


def test_its_tests_are_tried_on_the_day_they_were_written_to(tmp_path):
    """LIVE 5 December 2026 a run tracker's tests said "today is 2026-11-23" and were tried on whatever day it was: what held the
    week it was written failed the week after."""
    design = _design(pieces=["vec", "dates"])
    design.tried_on = "2026-11-23"
    tests = ('test("today", t => { t.expect(dates.today() === "2026-11-23", dates.today()); t.expect(new Date().getDay() === 1, String(new Date())); });'
             'test("apart", t => { const a = Date.now(), b = Date.now(); t.expect(b > a && typeof Date() === "string" && new Date(2020, 0, 2).getFullYear() === 2020, "apart"); });')
    got = {r.name: (r.ok, r.why) for r in _tried(page_of(design, GOOD, tests=tests), tmp_path).rules}
    assert got == {"today": (True, got["today"][1]), "apart": (True, got["apart"][1])}, got
    assert "Monday 23 November 2026" in design.said()
    design.tried_on = ""
    assert not _tried(page_of(design, GOOD, tests=tests), tmp_path).rules[0].ok, "on any other day it is not the day it was written to"


def test_a_test_written_to_the_designs_example_and_not_to_where_it_begins_is_the_tests_fault(tmp_path):
    """The design's state is an example some way in. LIVE 5 December 2026 a hedgehog game's test asked for the 500 of the
    example where the game begins at 450."""
    tests = ('test("the hand begins at the side", t => { t.s.next = 9; t.tick(0.1); t.expect(t.s.x === 0, "x " + t.s.x); });'
             'test("the hand begins far off", t => { t.s.next = 9; t.tick(0.1); t.expect(t.s.x === 7, "x " + t.s.x); });')
    got = {r.name: r for r in _tried(page_of(_design(pieces=["vec"]), GOOD, tests=tests), tmp_path).rules}
    example, neither = got["the hand begins at the side"], got["the hand begins far off"]
    assert not example.ok and example.the_test and "written to the example" in example.why
    assert not neither.ok and not neither.the_test, "what fails from the example too says nothing of it"


def test_a_test_that_sets_a_state_sets_it_over_one_that_has_begun(tmp_path):
    tests = 'test("set", t => { t.s = { moths: [{ x: 500, y: 100 }], next: 9 }; t.point(500, 100, 0.1); t.expect(t.s.lamp === 3 && t.score === 1); });'
    assert _tried(page_of(_design(pieces=["vec"]), GOOD, tests=tests), tmp_path).rules[0].ok


def test_tests_are_read_in_either_manner(tmp_path):
    tests = ('test("a", t => { t.tick(0.1); expect(t.s.lamp).toBe(3); expect(0).toBe(0); expect([1]).toEqual([1]); t.expect(true); });'
             'test("b", t => { expect(t.s.lamp).toBeGreaterThan(5); });test("c", t => { expect(t.s.lamp === 9, "nine"); });'
             'test("d", t => { expect(2).not.toBe(2); });')
    got = {r.name: (r.ok, r.why) for r in _tried(page_of(_design(pieces=["vec"]), GOOD, tests=tests), tmp_path).rules}
    assert got["a"][0] and not got["b"][0] and "more than 5" in got["b"][1] and "nine" in got["c"][1] and not got["d"][0]


def test_a_test_that_asks_for_what_there_is_not_is_told_from_a_program_that_fails_it(tmp_path):
    tests = 'test("a", t => { t.nothing(); });test("b", t => { t.s.moths = null; t.tick(1); });test("c", t => { t.initial(); t.update({ type: "pointer", x: 3, y: 4 }); t.expect(t.s.x === 3); });'
    got = {r.name: r for r in _tried(page_of(_design(pieces=["vec"]), GOOD, tests=tests), tmp_path).rules}
    assert got["a"].the_test and not got["b"].the_test and got["b"].broke and got["c"].ok


def test_what_broke_is_told_by_the_functions_it_broke_in(tmp_path):
    code = GOOD.replace("({\n  initial", "({\n  glow(m) { return m.lamps.bright; },\n  initial", 1).replace("s.t += e.dt;", "s.t += e.dt; this.glow(s);")
    failing = {r.name: r for r in _tried(page_of(_design(pieces=["vec"]), code, tests=TESTS), tmp_path).failing()}
    assert "in glow, called by update" in failing["it runs without breaking, whatever is pressed"].why


def test_a_piece_asked_for_what_it_has_not_is_told_with_what_it_has(tmp_path):
    failing = {r.name: r for r in _tried(page_of(_design(pieces=["vec"]), GOOD.replace("vec.dist(s, m)", "vec.apart(s, m)"), tests=TESTS), tmp_path).failing()}
    assert "vec.apart is not a function; vec has " in failing["it runs without breaking, whatever is pressed"].why and "dist" in failing["it runs without breaking, whatever is pressed"].why


def test_code_written_in_more_than_one_block_is_all_taken(tmp_path):
    made = maker._Maker("x", ask=None, write=None, work=Work("w", "x"), folder=tmp_path, browser=None)
    made.design = _design()
    assert made._written("One.\n```js\n({ initial() { return {}; } })\n```\nTwo.\n```js\n({ update(s, e) {} })\n```", "x") == ["initial", "update"]


def test_what_is_drawn_can_be_tested(tmp_path):
    tests = ('test("a", t => { t.s.moths = [{ x: 9, y: 9 }]; expect(t.draw().filter(c => c.what === "circle").length).toBe(3); });'
             'test("b", t => { expect(t.draw().some(c => c.what === "wedge")).toBe(true); });')
    assert [r.ok for r in _tried(page_of(_design(pieces=["vec"]), GOOD, tests=tests), tmp_path).rules if r.name == "b"] == [False]


def test_a_key_for_what_the_window_does_is_no_control_of_the_program(tmp_path):
    design = _design(controls=[how.Control(input="pointer", does="move the hand"), how.Control(input="Enter", does="start again")])
    trial = _tried(page_of(design.model_copy(update={"pieces": ["vec"]}), GOOD, tests=""), tmp_path)
    made = maker._Maker("x", ask=None, write=None, work=Work("w", "x"), folder=tmp_path, browser=None)
    made.design = design
    assert asyncio.run(made._dead_controls_go(trial.failing())) == ["start again"]
    assert [c.input for c in design.controls] == ["pointer"]


@pytest.mark.asyncio
async def test_window_control_comparison_leaves_the_event_loop_and_rejects_an_old_design(tmp_path, monkeypatch):
    import threading

    entered, release = threading.Event(), threading.Event()
    loop_thread = threading.get_ident()
    original = _design(controls=[Control(input="Enter", does="begin"), Control(input="pointer", does="aim")])
    replacement = _design(controls=[Control(input="Enter", does="new action")])
    made = maker._Maker("x", ask=None, write=None, work=Work("w", "x"), folder=tmp_path, browser=None)
    made.design = original

    def compare(actions, rules):
        assert threading.get_ident() != loop_thread
        assert actions == ["begin"]
        entered.set()
        assert release.wait(5)
        return [True]

    monkeypatch.setattr(maker, "_the_windows_own", compare)
    task = asyncio.create_task(made._dead_controls_go([Result("dead input (begin)", False, "pressing it changes nothing")]))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        made.design = replacement
    finally:
        release.set()
    assert await task == []
    assert [control.does for control in original.controls] == ["begin", "aim"]
    assert [control.does for control in replacement.controls] == ["new action"]


#: A game of two steps: what is carried from one side counts only at the other, and only there.
TWO_STEPS = '''({
  initial() { return { me: { x: 480, y: 300, has: 0 }, stones: [{ x: 60, y: 60 }], home: { x: 900, y: 540 }, brought: 0, left: 90 }; },
  update(s, e) {
    if (e.type === "key" && e.key === "Space" && e.down) this.put(s);
    if (e.type !== "tick") return;
    s.left -= e.dt; const v = 240 * e.dt;
    s.me.x = Math.max(0, Math.min(W, s.me.x + ((e.held.ArrowRight ? 1 : 0) - (e.held.ArrowLeft ? 1 : 0)) * v));
    s.me.y = Math.max(0, Math.min(H, s.me.y + ((e.held.ArrowDown ? 1 : 0) - (e.held.ArrowUp ? 1 : 0)) * v));
    for (const p of s.stones) if (Math.hypot(p.x - s.me.x, p.y - s.me.y) < 40 && !s.me.has) { s.me.has = 1; p.x = between(0, W); p.y = between(0, 120); play("pick"); }
  },
  put(s) { if (s.me.has && Math.hypot(s.home.x - s.me.x, s.home.y - s.me.y) < 60) { s.me.has = 0; s.brought++; play("bell"); } },
  score(s) { return s.brought; },
  over(s) { return s.left <= 0 && { won: s.brought > 3, say: "Dark." }; },
  draw(s, g) { g.clear("#20242c"); g.circle(s.me.x, s.me.y, 40, "#ffd977"); g.rect(s.home.x - 60, s.home.y - 60, 120, 120, "#335566"); for (const p of s.stones) g.circle(p.x, p.y, 8, "#cfc7ff"); g.text("home", s.home.x, s.home.y, { color: "#ffffff" }); },
})'''


def _two_steps(code: str, tmp_path: Path, tests: str = ""):
    keys = [how.Control(input=k, does=f"go {k}") for k in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")]
    design = _design(state={}, rules=[Rule(says="a stone brought home counts", of="bring stones home")], controls=[*keys, how.Control(input="Space", does="put the stone down")])
    return _tried(page_of(design, code, tests=tests), tmp_path)


def test_what_takes_two_steps_is_found_by_playing_it(tmp_path):
    trial = _two_steps(TWO_STEPS, tmp_path)
    assert [(r.name, r.why) for r in trial.failing()] == []
    assert any(r.name == "it can be scored in" and "scored" in r.why for r in trial.generic)


def test_a_picture_that_slides_out_of_the_view_is_told_and_one_in_its_own_place_is_not(tmp_path):
    moved = TWO_STEPS.replace('g.clear("#20242c");', 'g.clear("#20242c"); g.ctx.translate(W / 2 - s.me.x * 6, 0); BACK')
    sky = "g.ctx.save(); for (let i = 0; i < 12; i++) g.rect(2400 + i * 80, 0, 80, 600, ['#112233','#445566','#778899','#aa3355'][i % 4]); g.ctx.restore();"
    world = _two_steps(moved.replace("BACK", sky), tmp_path)
    own = _two_steps(moved.replace("BACK", sky.replace("g.ctx.save();", "g.screen(() => {").replace("2400 + i * 80", "i * 80").replace(" g.ctx.restore();", "});")), tmp_path)
    named = "the picture is filled wherever play goes"
    assert next(r for r in world.generic if r.name == named).why.startswith("at the beginning") and next(r for r in own.generic if r.name == named).ok


def test_whoever_writes_a_game_is_told_the_pieces_it_is_drawn_with(tmp_path):
    made = maker._Maker("x", ask=None, write=None, work=Work("w", "x"), folder=tmp_path, browser=None)
    made.design = _design()
    assert "scene.sky(g," in made._given() and "figures.draw(g," in made._given()
    made.design = _design(kind="app")
    assert "scene.sky(g," not in made._given()
    design = _design(pieces=["vec"])
    page = page_of(design, GOOD.replace('g.sky("#11142a", "#1d1233");', 'scene.sky(g, { kind: "night" });'), tests=TESTS)
    made.design = design
    made._written(f"```js\n{GOOD.replace('g.sky(', 'scene.sky(')}\n```", "x")
    assert "scene" in design.pieces and "const scene" not in page


def test_what_can_never_be_reached_is_told_with_what_never_ran(tmp_path):
    trial = _two_steps(TWO_STEPS.replace("if (e.type === \"key\" && e.key === \"Space\" && e.down) this.put(s);\n    if (e.type !== \"tick\") return;",
                                         "if (e.type !== \"tick\") return;\n    if (e.key === \"Space\") this.put(s);"), tmp_path)
    failing = {r.name: r.why for r in trial.failing()}
    assert "Space does something (put the stone down)" in failing
    assert "its score never rose from 0" in failing["it can be scored in"] and "me.has 0 to 1" in failing["it can be scored in"]
    assert any(text.startswith("put(...) was never called") for text in trial.never_ran), trial.never_ran
    blocked = _two_steps(TWO_STEPS.replace("< 60) { s.me.has = 0;", "< -1) { s.me.has = 0;"), tmp_path)
    assert any(text.startswith("in put:") and "< -1) { s.me.has = 0; s.brought++" in text for text in blocked.never_ran), blocked.never_ran


def test_what_never_ran_goes_to_the_mend(tmp_path):
    from core.making.trying import Result, Trial

    asked: list[str] = []

    async def write(prompt, most, **_how):
        asked.append(prompt)
        return "```js\n({ score(s) { return 1; } })\n```"

    made = maker._Maker("x", ask=None, write=write, work=Work("w", "x"), folder=tmp_path, browser=None)
    made.design = _design()
    made.trial = Trial(generic=[Result("it can be scored in", False, "never")], never_ran=["put(...) was never called"])
    asyncio.run(made._a_mend(made.trial.failing(), warm=0.2))
    assert "none of this of it ever ran:\n- put(...) was never called" in asked[0]


def test_a_test_of_a_state_there_is_not_is_the_tests_fault_and_what_changed_is_told(tmp_path):
    tests = ('test("a", t => { t.tick(0.1); t.expect(t.s.camera.x === 4, "no camera"); });'
             'test("b", t => { const s = t.s; t.tick(0.1); t.expect(s.wind === 4, "no wind"); });'
             'test("c", t => { t.hold("ArrowRight", 0.5); t.expect(t.s.me.has === 1, "has nothing"); });'
             'test("d", t => { t.expect(t.sees("home") && t.sees("score"), "not shown"); });')
    tests += 'test("e", t => { t.expect(t.hud()[0].value === 0 && t.hud(t.s).length === 1 && t.put() === undefined, "no hud"); });'
    got = {r.name: r for r in _two_steps(TWO_STEPS.replace("  score(s)", "  hud(s) { return [{ label: 'Stones', value: s.brought }]; },\n  score(s)"), tmp_path, tests).rules}
    assert got["e"].ok, got["e"].why
    assert got["a"].the_test and "s.camera" in got["a"].why and "it has me, stones, home, brought, left" in got["a"].why
    assert got["b"].the_test and not got["c"].the_test and got["d"].ok
    assert "me.x 480 to 600" in got["c"].why and "left 90 to 89.5" in got["c"].why


def test_a_rule_is_held_to_with_nothing_else_about_where_something_else_came_between(tmp_path):
    code = TWO_STEPS.replace("stones: [{ x: 60, y: 60 }]", "stones: [{ x: 60, y: 60 }], thieves: [{ x: 480, y: 300 }]").replace(
        "s.left -= e.dt;", "s.left -= e.dt; for (const q of s.thieves) if (Math.hypot(q.x - s.me.x, q.y - s.me.y) < 30) s.me.has = 0;")
    tests = ('test("a", t => { t.s.stones = [{ x: 480, y: 300 }]; t.tick(0.1); t.expect(t.s.me.has === 1, "has it not"); });'
             'test("b", t => { t.s.stones = [{ x: 480, y: 300 }]; t.tick(0.05); t.s.thieves[0].x = 480; t.tick(0.1); t.expect(t.s.me.has === 0, "has it still"); });'
             'test("c", t => { t.tick(0.1); t.expect(t.s.me.has === 1, "has nothing"); });')
    more = code.replace("< 30) s.me.has = 0;", "< 30) s.me.has = 0; if (s.thieves.length < 9) s.thieves.push({ x: s.me.x, y: s.me.y });")
    tests += ('test("d", t => { t.s.thieves = []; t.s.stones = [{ x: 480, y: 300 }]; t.tick(2); t.expect(t.s.me.has === 1, "has it not"); });')
    got = {r.name: r for r in _two_steps(more, tmp_path, tests).rules}
    assert got["a"].ok and got["a"].why == "with nothing else about"
    assert got["d"].ok and got["d"].why == "with nothing else about", "kept empty, whatever comes into it"
    assert got["b"].ok and not got["c"].ok


def test_a_rule_nobody_asked_for_that_the_window_keeps_is_not_built_again(tmp_path, monkeypatch):
    import core.cognition.evidence_relevance as relevance

    def vectors(texts):
        return [[float(any(w in text for w in ("start screen", "pause"))), float("wind" in text), float("crow" in text)] for text in texts]

    monkeypatch.setattr(relevance, "vectors_if_ready", vectors)
    made = maker._Maker("x", ask=None, write=None, work=Work("w", "x"), folder=tmp_path, browser=None)
    rules = [Rule(says="the wind rises", of="windier"), Rule(says="a pause that slows the wind", of="pause slowly"), Rule(says="the game has a start screen"),
             Rule(says="crows fly in pairs")]
    kept = made._not_the_windows(_design(rules=rules))
    assert [rule.says for rule in kept] == ["the wind rises", "a pause that slows the wind", "crows fly in pairs"]
    assert [rule.says for rule in made._not_the_windows(_design(kind="site", rules=rules))] == [rule.says for rule in rules]
    design = _design(rules=rules, controls=[how.Control(input="Enter", does="go past the start screen"), how.Control(input="ArrowUp", does="climb the wind")])
    made._not_the_windows(design)
    assert [control.input for control in design.controls] == ["ArrowUp"]


def test_putting_right_what_breaks_counts_for_more_than_what_it_uncovers():
    from core.making.trying import Result

    broken = [Result("it runs without breaking, whatever is pressed", False, "state.t became NaN"), Result("a rule", False)]
    uncovered = [Result("a rule", False), Result("another", False), Result("a third", False), Result("Space does something (clap)", False, "pressing it changes nothing")]
    assert maker._how_much_is_wrong(uncovered) < maker._how_much_is_wrong(broken)


def test_a_name_used_before_it_has_a_value_is_told_and_breaks_nothing(tmp_path):
    trial = _tried(page_of(_design(), "(() => { const a = b + 1; const b = 2; return { initial() { return { a }; } }; })()", tests=TESTS), tmp_path)
    assert [r.name for r in trial.failing()] == ["it can be read"] and "before initialization" in trial.failing()[0].why


def test_code_read_failure_and_an_unmeasured_trial_timeout_are_distinct(tmp_path, monkeypatch):
    trial = _tried(page_of(_design(), "({ initial( { return {}; } })", tests=""), tmp_path)
    assert not trial.generic[0].ok
    from core.making import trying

    monkeypatch.setattr(trying, "TRIAL_S", 2.0)
    trial = _tried(page_of(_design(), GOOD.replace("s.t += e.dt;", "while (true) {}"), tests=""), tmp_path)
    [timeout] = trial.failing()
    assert timeout.name == "it comes to an end" and timeout.measured is False
    assert "no trial result within 2 seconds" in timeout.why


APP = '''({
  initial() { return { name: "", items: [] }; },
  update(s, e) {
    if (e.type === "input") s[e.name] = e.value;
    if (e.type === "do" && e.name === "add" && s.name.trim()) { s.items.push({ name: s.name.trim() }); s.name = ""; }
    if (e.type === "do" && e.name === "remove") s.items.splice(e.value, 1);
  },
  view(s, ui) { return ui.column(ui.title("Loaves"), ui.row(ui.input("Loaf", "name", s.name, { enter: "add" }), ui.button("Add", "add")),
    ui.list(s.items, (i, n) => ui.row(ui.text(i.name), ui.button("Remove " + i.name, "remove", n)))); },
})'''


def test_an_app_is_tried_by_its_controls(tmp_path):
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "rye"}]})
    tests = ('test("adding shows it", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.sees("Remove rye"), "no rye"); });'
             'test("removing", t => { t.type("Loaf", "rye").click("Add").click("Remove rye"); t.expect(!t.sees("rye"), "still there"); });')
    assert _tried(page_of(design, APP, tests=tests), tmp_path).failing() == []
    dead = _tried(page_of(design, APP.replace('e.name === "remove"', 'e.name === "never"'), tests=tests), tmp_path).failing()
    assert {"removing"} <= {r.name for r in dead}


def test_a_test_that_reads_back_only_what_it_set_is_the_tests_fault(tmp_path):
    """No program makes such a test hold: nothing of the program runs between what the test puts in its state and what it reads
    of it, and the program beginning from another state altogether changes nothing of what it reads. LIVE 7 December 2026 a
    plant tracker's tests set its list in one order and read that order back, and four mends of its program changed nothing."""
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "rye"}]})
    tests = ('test("set and read back", t => { t.s.items = [{ name: "rye" }, { name: "oat" }]; t.expect(t.s.items[0].name === "oat", "oat first"); });'
             'test("set whole and read back", t => { t.s = { name: "", items: [{ name: "rye" }] }; t.expect(t.s.items.length === 2, "two"); });'
             # What begins it is the program's: one that began with a loaf would hold.
             'test("read what it begins with", t => { t.expect(t.s.items.length === 1, "one to begin with"); });'
             # What the program shows is the program's, though nothing of the state was changed by it.
             'test("set and looked for", t => { t.s.items = [{ name: "rye" }]; t.expect(t.sees("Remove oat"), "no oat"); });'
             # What the program does with what it is given is the program's.
             'test("set, added and read", t => { t.s.items = []; t.type("Loaf", "rye").click("Add"); t.expect(t.s.items.length === 2, "two"); });'
             # A name it begins with that the test does not set is the program's, though it is nothing to begin with.
             'test("read a name never set", t => { t.s.items = []; t.expect(t.s.name === "rye", "rye"); });')
    got = {r.name: r for r in _tried(page_of(design, APP, tests=tests), tmp_path).rules}
    said = "it reads back only what it put there itself, and no program makes it hold as it is written"
    assert all(not r.ok for r in got.values()), [n for n, r in got.items() if r.ok]
    assert {n for n, r in got.items() if said in r.why} == {"set and read back", "set whole and read back"}
    assert got["set and read back"].the_test and got["set whole and read back"].the_test
    # What it begins with may yet be the fault of a test written to the design's example (the test above); not of one that reads
    # back what it set.
    assert not any(got[n].the_test for n in ("set and looked for", "set, added and read", "read a name never set"))
    assert said not in got["read what it begins with"].why


def test_a_failing_test_is_told_where_what_it_wants_is_written_and_nothing_ran(tmp_path):
    """The browser's count of what ran, laid beside where the words a test looked for are written and where what it reads is
    set. LIVE 5 December 2026 a run tracker's "Runs" label was written in a card its view never called, and five mends took
    the fault for one in how runs were counted; a plant tracker's tests pressed "Add Plant", which opened its form, where
    "Save" put the plant in."""
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "spelt"}], "made": 0})
    app = (APP.replace('items: [] }', 'items: [], made: 0 }', 1)
           .replace("  view(s, ui) {", "  counted(s) { s.made++; },\n  view(s, ui) { const baked = (n) => ui.row(ui.text(\"Baked\"), ui.text(String(n)));", 1)
           .replace('ui.button("Add", "add")', 'ui.button("Add", "nothing"), ui.button("Keep", "add")', 1))
    tests = ('test("its loaves are named", t => { t.type("Loaf", "rye").click("Keep"); t.expect(t.sees("Baked"), "no name"); });'
             'test("its loaves are counted", t => { t.type("Loaf", "rye").click("Keep"); t.expect(t.s.made === 1, "not counted"); });'
             'test("adding keeps it", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.sees("Remove rye"), "no rye"); });'
             'test("it holds", t => { t.type("Loaf", "rye").click("Keep"); t.expect(t.sees("Remove rye"), "no rye"); });')
    got = {r.name: r for r in _tried(page_of(design, app, tests=tests), tmp_path).rules}
    assert "“Baked” is written in baked, in view, where nothing ran while it was tried" in got["its loaves are named"].why
    assert "what it reads, s.made, is set in counted, where nothing ran while it was tried: counted(s) { s.made++; }" in got["its loaves are counted"].why
    assert "it holds where it presses “Keep” in place of “Add”" in got["adding keeps it"].why and not got["adding keeps it"].the_test
    assert got["it holds"].ok and "nothing ran" not in got["it holds"].why
    # Where nothing of what it wants is written where nothing ran, nothing is said of it.
    again = {r.name: r for r in _tried(page_of(design, APP, tests='test("named", t => { t.expect(t.sees("Loaves made"), "no"); });'), tmp_path).rules}
    assert not again["named"].ok and "nothing ran" not in again["named"].why


def test_a_failing_test_of_order_is_told_the_order_in_each_part_both_are_shown_in(tmp_path):
    """LIVE 5 December 2026 a dinner planner's tests of its shopping list's order found "zucchini" first in a dish above it."""
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "spelt"}]})
    app = APP.replace('ui.title("Loaves"),', 'ui.title("Loaves"), ui.heading("Ovens"), ui.text("rye, barley"), ui.heading("Bought"), ui.text("barley, rye"),', 1)
    tests = 'test("barley comes first", t => { t.expect(t.comesBefore("barley", "rye"), "rye first"); });'
    (failed,) = _tried(page_of(design, app, tests=tests), tmp_path).rules
    assert not failed.ok and "under “Ovens”, “barley” comes after “rye”; under “Bought”, “barley” comes before “rye”" in failed.why


def test_what_its_pieces_call_of_it_is_reached_though_nothing_in_it_calls_it(tmp_path):
    """LIVE 6 December 2026 a plant keeper's noted and more, which the records piece calls for a row's badges and for what
    stands above its lists, were said to be reached by nothing."""
    from core.making.kits import records_program

    kept = {"kinds": [{"name": "Loaf", "many": "Loaves", "icon": "list", "done": "", "again": None, "practise": None,
                       "fields": [{"name": "Name", "kind": "words", "choices": [], "needed": True, "unit": ""}]}], "figures": []}
    own = ['noted(s, many, record) { return many === "Loaves" ? [["Baked", "good"]] : []; }',
           'more(s, ui) { return ui.note("Fresh today"); }', "shelf(s) { return 1; }"]
    code = "({\n  " + ",\n  ".join([*records_program(kept).values(), *own]) + ",\n})"
    design = _design(name="Loaves", kind="app", controls=[], state={}, pieces=["records"], rules=[])
    trial = _tried(page_of(design, code, tests=""), tmp_path)
    left = next(r for r in trial.generic if r.name == maker.LEFT_OVER)
    assert not left.ok and left.why.startswith("shelf: written in it"), left.why


def test_what_nothing_reaches_is_taken_out_where_that_leaves_it_no_worse(tmp_path):
    """LIVE 5 December 2026 nothing reached a watchlist's render; sixteen mends said they took it out, and none could, since a
    mend writes what it changes and what it leaves out stays."""
    from core.making.code_parts import parts_in
    from core.making.maker import Parts, _Maker

    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "spelt"}]})
    left = APP.replace("  view(s, ui) {", "  shelf(s) { return s.items.length; },\n  card(s, ui) { return ui.text(\"Baked\"); },\n  view(s, ui) {", 1)
    tests = 'test("its loaves are named", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.sees("Baked"), "no name"); });'

    async def go(browser):
        made = _Maker("Loaves", ask=None, write=None, work=Work("w", "loaves"), folder=tmp_path, browser=browser)
        made.design, made.parts = design, Parts(functions=parts_in(left), tests=tests)
        made.trial = await made.tried()
        return await made._left_over_taken_out(), made

    taken, made = _in_a_browser(go)
    # What a test that fails finds written there, and nothing ran, was meant to be used, and stays.
    assert taken and "shelf" not in made.parts.functions and "card" in made.parts.functions
    assert [r.name for r in made.trial.failing()] == ["what is written in it is used", "its loaves are named"]


def test_a_test_that_holds_pressing_the_control_beside_the_one_it_pressed_is_put_right_so(tmp_path):
    """Where nothing asked names the control the test pressed, which control does what its rule says was the test's to guess.
    LIVE 7 December 2026 a plant tracker's tests filled in its form and pressed "Add Plant", which opened it, where "Save" put
    the plant in; four mends of its program rewrote 142 lines each and left the same tests failing."""
    from core.making.code_parts import each_test_in, parts_in
    from core.making.maker import Parts, _Maker

    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "spelt"}]},
                     rules=[Rule(says="A loaf put in is kept"), Rule(says="Pressing Add keeps the loaf")])
    app = APP.replace('ui.button("Add", "add")', 'ui.button("Add", "nothing"), ui.button("Keep", "add")', 1)
    tests = ('test("A loaf put in is kept", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.sees("Remove rye"), "no rye"); });'
             'test("Pressing Add keeps the loaf", t => { t.type("Loaf", "oat").click("Add"); t.expect(t.sees("Remove oat"), "no oat"); });'
             # It holds pressing "Add" in place of "Keep", and as well with nothing pressed: no other control does what it asks.
             'test("A loaf kept is not shown", t => { t.type("Loaf", "rye").click("Keep"); t.expect(!t.sees("Remove rye"), "rye shown"); });'
             # What it pressed was not there to press; "Remove rye" in its place holds, and says nothing.
             'test("A loaf opened is not shown", t => { t.type("Loaf", "rye").click("Keep").click("Open rye"); t.expect(!t.sees("Remove rye"), "rye shown"); });')

    async def go(browser):
        made = _Maker("Make me a list of loaves.", ask=None, write=None, work=Work("w", "loaves"), folder=tmp_path, browser=browser)
        made.design, made.parts = design, Parts(functions=parts_in(app), tests=tests)
        made.trial = await made.tried()
        failing = made.trial.failing()
        return await made._presses_put_right(failing), await made._presses_put_right(made.trial.failing()), made

    put, again, made = _in_a_browser(go)
    texts = dict(each_test_in(made.parts.tests)[1])
    assert put and 'click("Keep")' in texts["A loaf put in is kept"]
    # Its rule names what it pressed: that is for the program to do, and the test is left as it was.
    assert 'click("Add")' in texts["Pressing Add keeps the loaf"]
    assert [r.name for r in made.trial.rules if not r.ok] == ["Pressing Add keeps the loaf", "A loaf kept is not shown", "A loaf opened is not shown"]
    assert "in place of" not in next(r for r in made.trial.rules if r.name == "A loaf opened is not shown").why
    assert 'click("Keep")' in texts["A loaf kept is not shown"], "what holds with nothing pressed says nothing of another control"
    assert "in place of" not in next(r for r in made.trial.rules if r.name == "A loaf kept is not shown").why
    assert not again, "a press put right is tried once"


def test_a_failing_test_carries_what_each_function_was_given_and_gave(tmp_path):
    """What a person debugging it would print. LIVE 7 December 2026 a plant tracker showed a date a day early, and nothing
    told her model what its format_date gave; it rewrote 142 lines four times."""
    from core.making.code_parts import parts_in
    from core.making.maker import Parts, _Maker

    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": []}, rules=[Rule(says="A loaf is shown by name")])
    app = APP.replace("ui.text(i.name)", "ui.text(this.shown(i.name))").replace("({\n", "({\n  shown(name) { return name.slice(1); },\n", 1)
    tests = ('test("A loaf is shown by name", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.sees("Remove rye") && t.sees("rye "), "not shown"); });'
             'test("A loaf put in is kept", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.s.items.length === 1, "not kept"); });')
    asked: list[str] = []

    async def write(words, *_a, **_k):
        asked.append(words)
        return "Nothing to change."

    async def go(browser):
        made = _Maker("Make me a list of loaves.", ask=None, write=write, work=Work("w", "loaves"), folder=tmp_path, browser=browser)
        made.design, made.parts = design, Parts(functions=parts_in(app), tests=tests)
        made.trial = await made.tried()
        await made._a_mend([r for r in made.trial.rules if not r.ok], warm=0.2)
        return made

    made = _in_a_browser(go)
    failed = next(r for r in made.trial.rules if r.name == "A loaf is shown by name")
    assert not failed.ok and any(line.startswith('shown("rye") gave "ye"') for line in failed.trace), failed.trace
    assert not next(r for r in made.trial.rules if r.name == "A loaf put in is kept").trace, "a test that holds carries none"
    assert 'As “A loaf is shown by name” ran' in asked[0] and 'shown("rye") gave "ye"' in asked[0]
    row = next(h for h in made.work.seen()["happened"] if h["what"] == "tried")
    assert any(line.startswith('shown("rye") gave "ye"') for r in row["results"] for line in r.get("trace", ()))


def test_failures_of_one_cause_are_mended_together_and_her_model_is_told_the_cause(tmp_path):
    """LIVE 7 December 2026 a plant tracker's mends were each told of five failures of three causes, and each rewrote 142
    lines and mended none: three of them pressed a control that added nothing, and read what nothing had changed."""
    from core.making.code_parts import parts_in
    from core.making.maker import Parts, _Maker

    # Its example begins with nothing kept: a test that reads what one begun from the example has is written to the example.
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": []},
                     rules=[Rule(says="A loaf put in is kept"), Rule(says="Loaves are listed")])
    app = APP.replace('e.name === "add" &&', 'e.name === "never" &&', 1)
    tests = ('test("A loaf put in is kept", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.s.items.length === 1, "not kept"); });'
             'test("Two loaves put in are kept", t => { t.type("Loaf", "rye").click("Add").type("Loaf", "oat").click("Add"); '
             't.expect(t.s.items.length === 2, "not both"); });'
             'test("A loaf put in keeps its name", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.s.items[0].name === "rye", "no name"); });'
             'test("Loaves are listed under a heading", t => { t.expect(t.sees("Your loaves"), "no heading"); });')
    asked: list[str] = []

    async def write(words, *_a, **_k):
        asked.append(words)
        return "Nothing to change."

    async def go(browser):
        made = _Maker("Make me a list of loaves.", ask=None, write=write, work=Work("w", "loaves"), folder=tmp_path, browser=browser)
        made.design, made.parts = design, Parts(functions=parts_in(app), tests=tests)
        made.trial = await made.tried()
        # The checks of any program (a control that does nothing) are mended first, by themselves; these are the rules'.
        failing = [r for r in made.trial.rules if not r.ok]
        first = made._first_to_mend(failing)
        await made._a_mend(failing, warm=0.2)
        return first, made

    first, made = _in_a_browser(go)
    assert {r.name for r in first} == {"A loaf put in is kept", "Two loaves put in are kept", "A loaf put in keeps its name"}
    assert "Loaves are listed under a heading" in {r.name for r in made.trial.failing()}
    # What they read is set in a branch of update that none of them reached.
    assert "What these fail by is one thing" in asked[0] and "set by, “update”, and none of that ran" in asked[0]
    found = [h for h in made.work.seen()["happened"] if h["what"] == "investigated"]
    assert len(found) == 1 and found[0]["found"].startswith("3 do: what each looks for is written in, or what it reads is set by, “update”")


def test_a_test_that_contradicts_one_more_versions_agree_with_is_read_again_and_put_right(tmp_path):
    """LIVE 7 December 2026 a plant tracker's tests asked for a date as the day it was put in, and as the day before, which
    is how the program showed it: no version could hold both."""
    from core.making.code_parts import each_test_in, parts_in
    from core.making.maker import Parts, _Maker

    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "spelt"}]},
                     rules=[Rule(says="A loaf keeps its name"), Rule(says="Loaves are listed")])
    # The loud version keeps the name as it was not put in, and removes nothing: the versions holding the other test agree
    # with more of the rest.
    loud = (APP.replace('s.items.push({ name: s.name.trim() });', 's.items.push({ name: s.name.trim().toUpperCase() });')
            .replace("s.items.splice(e.value, 1);", "{}"))
    assert loud.count("toUpperCase") == 1 and "splice" not in loud
    tests = ('test("A loaf keeps its name as it was put in", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.s.items[0].name === "rye", "not as put in"); });'
             'test("A loaf is kept loud", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.s.items[0].name === "RYE", "not loud"); });'
             'test("A loaf removed is gone", t => { t.type("Loaf", "rye").click("Add").click("Remove rye"); t.expect(t.s.items.length === 0, "kept"); });'
             'test("A loaf put in is kept", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.s.items.length === 1, "not kept"); });')
    right = 'test("A loaf is kept loud", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.s.items[0].name.toUpperCase() === "RYE", "not loud"); });'

    async def write(words, *_a, **_k):
        return f"The test asks for what the other test of the loaf forbids.\n```js\n{right}\n```"

    async def go(browser):
        made = _Maker("Make me a list of loaves.", ask=None, write=write, work=Work("w", "loaves"), folder=tmp_path, browser=browser)
        made.design, made.parts = design, Parts(functions=parts_in(loud), tests=tests)
        await made.tried()
        made.parts = Parts(functions=parts_in(APP), tests=tests)
        made.trial = await made.tried()
        return await made._contradictions_read(made.trial.failing()), made

    read, made = _in_a_browser(go)
    assert read
    assert dict(each_test_in(made.parts.tests)[1])["A loaf is kept loud"] == right.removesuffix(";")
    assert not [r for r in made.trial.rules if not r.ok]
    found = [h for h in made.work.seen()["happened"] if h["what"] == "investigated"]
    assert found and "“A loaf is kept loud” is read again" in found[0]["found"]


def test_a_test_of_nothing_its_design_asks_that_asks_for_what_there_is_not_is_let_go(tmp_path):
    """LIVE 5 December 2026 a lighthouse game held three tests of a hedgehog and its puddles, from words of another game filed
    with its request, after its design was made again without them."""
    from core.making.code_parts import each_test_in, parts_in
    from core.making.maker import Parts, _Maker

    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "spelt"}]},
                     rules=[Rule(says="Adding shows it.", of="keep loaves")])
    hedgehog = 't.expect(t.s.hedgehog.y > 0, "it does not roll");'
    tests = (f'test("Adding shows it", t => {{ {hedgehog} }});test("The hedgehog rolls", t => {{ {hedgehog} }});'
             f'test("It counts, worked out another way", t => {{ {hedgehog} }});test("A loaf is shown", t => {{ t.expect(t.sees("rye"), "no rye"); }});')

    async def go(browser):
        made = _Maker("Loaves", ask=None, write=None, work=Work("w", "loaves"), folder=tmp_path, browser=browser)
        made.design, made.parts = design, Parts(functions=parts_in(APP), tests=tests)
        made.trial = await made.tried()
        return made._tests_of_nothing_asked_let_go([r for r in made.trial.failing() if r.the_test]), made

    gone, made = _in_a_browser(go)
    assert gone and [name for name, _ in each_test_in(made.parts.tests)[1]] == ["Adding shows it", "It counts, worked out another way", "A loaf is shown"]


def test_what_is_written_as_words_is_found_apart_from_the_code():
    from core.making.code_parts import literals_in

    code = 'view(s, ui) { const a = "Runs"; // it\'s "x"\n const r = /ab"c/g; return `t ${s.x} u` + \'q\' + s.runs / 2; }'
    assert [code[a:b] for a, b in literals_in(code)] == ['"Runs"', "`t ${s.x} u`", "'q'"]


HIDDEN = '''({
  initial() { return { plants: [], adding: false, name: "", gone: 0 }; },
  update(s, e) {
    if (e.type === "input") s[e.name] = e.value;
    if (e.type === "do" && e.name === "open") s.adding = true;
    if (e.type === "do" && e.name === "clear") { s.plants = []; s.gone++; }
    if (e.type === "do" && e.name === "add") { s.plants.push({ id: s.plants.length + 1, name: s.name, wet: 0 }); s.adding = false; s.name = ""; }
    if (e.type === "do" && e.name === "water") s.plants.find((p) => p.id === e.value).wet++;
  },
  view(s, ui) {
    const list = s.plants.slice().sort((a, b) => a.wet - b.wet);
    return ui.column(ui.button("Add plant", "open"), ui.button("Clear all", "clear"), s.adding ? ui.row(ui.input("Name", "name", s.name), ui.button("Save", "add", null, { disabled: !s.name })) : null,
      list.map((p) => ui.card(ui.heading(p.name), ui.text("Watered " + p.wet), ui.button("Water", "water", p.id))));
  },
})'''


def test_what_is_used_is_found_as_a_person_finds_it(tmp_path):
    design = _design(name="Plants", kind="app", controls=[], state={"plants": [{"id": 1, "name": "fig", "wet": 0}], "adding": False, "name": "", "gone": 0})
    two = 't.s.plants = [{ id: 1, name: "A", wet: 0 }, { id: 2, name: "Fig", wet: 3 }]; '
    tests = ('test("behind a button", t => { t.type("Name", "Ivy").click("Save"); t.expect(t.s.plants[0].name === "Ivy", "no ivy"); });'
             f'test("by what it stands with", t => {{ {two}t.click("Fig"); t.expect(t.s.plants[1].wet === 4 && t.s.plants[0].wet === 0, "not watered"); }});'
             f'test("whole words", t => {{ {two}t.click("A"); t.expect(t.s.plants[0].wet === 1 && !t.s.adding, "not A"); }});'
             f'test("in order", t => {{ {two}t.expect(t.comesBefore("A", "Fig") && !t.comesBefore("Fig", "A")); t.click("A").click("A").click("A").click("A"); t.expect(t.comesBefore("Fig", "A"), "not after"); }});'
             'test("not yet", t => { t.click("Add plant"); t.click("Save"); });'
             'test("nothing taken away to find it", t => { t.s.plants = [{ id: 1, name: "A", wet: 0 }]; t.type("Colour", "red"); });')
    got = {r.name: r for r in _tried(page_of(design, HIDDEN, tests=tests), tmp_path).rules}
    assert all(got[name].ok for name in ("behind a button", "by what it stands with", "whole words", "in order")), [(r.name, r.why) for r in got.values() if not r.ok]
    assert "cannot be used now" in got["not yet"].why and "it shows “" in got["not yet"].why
    assert "no “Colour” to use" in got["nothing taken away to find it"].why


def test_a_mend_that_gains_nothing_whole_is_tried_a_part_at_a_time(tmp_path, unsearched):
    work = Work("w", "moths")
    wrong = _RULES.replace("s.saved++", "s.saved += 0")
    update = "update" + _RULES.split("  update", 1)[1].split("  score(s)")[0].rstrip().rstrip(",")
    both = f"```js\n({{ {update}, hud(s) {{ return s.nothing.there; }}, over(s) {{ return s.nothing.there; }} }})\n```"
    made = _make(tmp_path, _Model([f"```js\n{TESTS}\n```", f"```js\n{wrong}\n```", f"```js\n{_LOOKS}\n```", both]), work)
    assert made is not None and made.trial.failing() == [] and "s.saved++" in made.parts.functions["update"]
    assert "nothing.there" not in made.parts.code()
    assert any(row["what"] == "tried" and row["title"].startswith("Trying the part of it that gains: update") for row in work.seen()["happened"])


def test_an_app_that_shows_the_machines_words_or_begins_filled_is_told_so(tmp_path):
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"id": 1, "name": "rye"}]})
    for change, named in (('ui.title("Loaves")', "it is shown"), ("items: [] }", "it begins with nothing in it that nobody put there")):
        bad = APP.replace(change, {'ui.title("Loaves")': 'ui.text("" + s.never)', "items: [] }": 'items: [{ id: 1, name: "rye" }] }'}[change], 1)
        assert bad != APP
        assert named in [r.name for r in _tried(page_of(design, bad, tests=""), tmp_path).failing()]
    # What shows what it was made with begins with it. LIVE 5 December 2026 an album explorer was held to begin with no tracks.
    shows = design.model_copy(update={"used": "something else"})
    filled = APP.replace("items: [] }", 'items: [{ id: 1, name: "rye" }] }', 1)
    assert "it begins with nothing in it that nobody put there" not in [r.name for r in _tried(page_of(shows, filled, tests=""), tmp_path).failing()]


def test_an_app_does_not_begin_with_the_examples_own_sums(tmp_path):
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "rye"}], "owed": {"Ana": 5000, "Ben": -5000}, "steps": [1, 5]})
    bad = APP.replace('{ name: "", items: [] }', '{ name: "", items: [], owed: { Ana: 5000, Ben: -5000 }, steps: [] }')
    named = "it begins with nothing in it that nobody put there"
    failing = {r.name: r.why for r in _tried(page_of(design, bad, tests=""), tmp_path).failing()}
    assert "the example's own owed" in failing[named]
    for good in ("owed: { Ana: 0, Ben: 0 }", "owed: {}"):
        page = page_of(design, APP.replace('{ name: "", items: [] }', f'{{ name: "", items: [], {good}, steps: [] }}'), tests="")
        assert named not in [r.name for r in _tried(page, tmp_path).failing()]


def test_white_words_can_be_read_on_the_accent_whatever_it_was_designed_as():
    from core.making.design import _seen_at, that_can_be_read_on

    for accent in ("#4c6ef5", "#ffd43b", "#e63946", "#00ff00", "#ffffff", "#111111"):
        assert 1.05 / (_seen_at(that_can_be_read_on(accent)) + 0.05) >= 4.5
    assert that_can_be_read_on("#111111") == "#111111" and that_can_be_read_on("red") == "#4263eb"


def test_what_looks_unfinished_is_measured_and_mended_where_that_leaves_less_of_it(tmp_path):
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "rye"}]}, rules=[Rule(says="adding shows it", of="catch the moths")])
    wide = APP.replace('ui.title("Loaves")', 'ui.canvas("c", 10, 10, () => {}), ui.title("Loaves")')
    tests = '```js\ntest("adding shows it", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.sees("Remove rye")); });\n```'
    rules, looks = wide[: wide.index("  view(s, ui)")] + "})", "({" + wide[wide.index("  view(s, ui)"):].rstrip()[:-2] + "})"
    measured = iter([["two things overlap"], []])

    async def unfinished(self, parts, *, html=None):
        found = next(measured)
        html = self._page_for(parts) if html is None else html
        self._in_page[maker._sha(html)] = [Result(maker.LOOKS, not found, ", ".join(found))]
        return found

    import unittest.mock

    with unittest.mock.patch.object(maker._Maker, "_unfinished", unfinished):
        made = _make(tmp_path, _Model([tests, f"```js\n{rules}\n```", f"```js\n{looks}\n```", "Apart.\n```js\n({ view(s, ui) { return ui.column(ui.title(\"Loaves\"), "
                                       "ui.row(ui.input(\"Loaf\", \"name\", s.name), ui.button(\"Add\", \"add\")), ui.list(s.items, (i, n) => ui.row(ui.text(i.name), "
                                       "ui.button(\"Remove \" + i.name, \"remove\", n)))); } })\n```"], design),
                     request="Make an app for adding and removing loaves.")
    assert made is not None and made.trial.failing() == [] and "canvas" not in made.parts.functions["view"]


def test_a_site_is_tried_by_reading_it(tmp_path):
    design = _design(name="Tide Pools", kind="site", controls=[], state={})
    body = "<h1>Tide pools</h1><a href='#hours'>Hours</a><p>" + "Come and see what the sea leaves. " * 20 + "</p><h2 id='hours'>Hours</h2>"
    assert _tried(site_of(design, body, tests='test("hours", () => see("hours"));'), tmp_path).failing() == []
    bad = _tried(site_of(design, body.replace("id='hours'", ""), tests='test("prices", () => see("prices"));'), tmp_path)
    assert {r.name for r in bad.failing()} == {"every link goes somewhere", "prices"}


@pytest.mark.asyncio
@pytest.mark.parametrize("browser_unavailable", [False, True])
async def test_the_saved_page_and_work_use_the_final_page_checks(tmp_path, monkeypatch, browser_unavailable):
    from core.making.trying import Trial
    from core.understanding.carriers import building
    from core.understanding.requests_of_her import HERSELF

    async def no_model(*args, **kwargs):
        pytest.fail("Checking a retained page requires no model.")

    _ledger, request = _request(tmp_path)
    request.conversation = HERSELF
    build = maker._Maker("Make a page.", ask=no_model, write=no_model,
                         work=Work("w", "x"), folder=tmp_path, browser=None)
    build.design = _design(kind="site", name="First title")
    build.parts = maker.Parts(text="<h1>A kept page</h1>")
    build.trial = Trial(generic=[Result("it is shown", True)])
    rendered = []

    async def check(parts, *, html):
        rendered.append(html)
        if len(rendered) == 2 and browser_unavailable:
            raise TimeoutError()
        build._in_page[maker._sha(html)] = [Result(maker.LOOKS, len(rendered) == 1, "Measured on this page.")]
        return []

    monkeypatch.setattr(build, "_unfinished", check)
    assert (await build.on_its_page(build.page()))[0].ok
    assert (await build.on_its_page(build.page()))[0].ok
    assert len(rendered) == 1

    async def change_title():
        build.design.name = "New title"

    made = await maker._run(build, change_title)

    assert len(rendered) == 2
    assert rendered[0] != rendered[1] == made.path.read_text()
    assert len(made.page_checks) == 1 and not made.page_checks[0].ok
    record = json.loads((tmp_path / "program.json").read_text())
    assert record["tried"][-1] == {
        "name": made.page_checks[0].name, "ok": False, "why": made.page_checks[0].why,
        **({"measured": False} if browser_unavailable else {}),
    }
    saved = build.work.seen()["saved_checks"]
    assert saved.get("unchecked", 0) == int(browser_unavailable)
    came = await building._as_it_came_out(request, made)
    states = {part.what: part.stands for part in came.parts}
    assert states[made.page_checks[0].name] == ("unknown" if browser_unavailable else "unmet")
    assert made.working() is not browser_unavailable
    assert not any(row.get("words", "").startswith("Finished:") for row in build.work.seen()["happened"])


def test_a_tool_is_run_with_no_network_and_no_writing_outside(tmp_path):
    if not shutil.which("sandbox-exec"):
        pytest.skip("no sandbox here")
    outside = tmp_path / "outside.txt"
    code = ("import sys\nif '--help' in sys.argv: print('usage: prints its word backwards'); sys.exit(0)\n"
            "print(sys.argv[1][::-1])\n")
    cases = [Case(rule="backwards", args=["abc"], prints=["cba"], leaves_with=0), Case(rule="wrong", args=["abc"], prints=["abc!"])]
    trial = asyncio.run(try_tool(code, languages()["python"], cases))
    assert [r.ok for r in trial.rules] == [True, False] and trial.generic[-1].ok
    bad = "import sys\nopen(%r, 'w').write('x')\nprint('done')\n" % str(outside)
    trial = asyncio.run(try_tool(bad, languages()["python"], [Case(rule="writes", prints=["done"])]))
    assert not trial.rules[0].ok and not outside.exists()
    net = "import urllib.request\nprint(urllib.request.urlopen('http://127.0.0.1:9').status)\n"
    assert not asyncio.run(try_tool(net, languages()["python"], [Case(rule="net", prints=["200"])])).rules[0].ok


def test_a_tool_can_only_read_its_admitted_trial_data(monkeypatch, tmp_path):
    if not shutil.which("sandbox-exec"):
        pytest.skip("no sandbox here")
    outside = tmp_path / "unrelated.txt"
    outside.write_text("outside the trial")
    monkeypatch.setenv("AURA_MAKER_SENTINEL", "trial environment test")
    code = """
import os
import sys
from pathlib import Path

if "--help" in sys.argv:
    print("Usage: check the trial's file access")
    sys.exit(0)

try:
    Path(sys.argv[1]).read_bytes()
except PermissionError:
    print("outside read denied")
print("private environment absent", "AURA_MAKER_SENTINEL" not in os.environ)
Path("result.txt").write_bytes(Path("input.txt").read_bytes())
"""
    case = Case(rule="trial file isolation", args=[str(outside)], files={"input.txt": "example data"},
                prints=["outside read denied", "private environment absent True"],
                writes={"result.txt": "example data"}, leaves_with=0)
    trial = asyncio.run(try_tool(code, languages()["python"], [case]))
    assert trial.rules[0].ok, trial.rules[0].why


# ── making one ───────────────────────────────────────────────────────

class _Model:
    """Answers as a model would, from what it was given to answer with."""

    def __init__(self, written: list[str], design: Design | None = None, again: str = "None.") -> None:
        self.written, self.design, self.asked, self.again = list(written), design or _design(pieces=["vec"]), [], again

    async def ask(self, prompt, schema, n, *, given=""):
        self.asked.append(given + prompt)
        if schema is Asked:
            return Asked(asks=["catch the moths"])
        if schema is Cases:
            return Cases(cases=[])
        return self.design.model_copy(deep=True)

    async def write(self, prompt, n, *, warmth=0.2, given=""):
        self.asked.append(given + prompt)
        # Asked for advice, or to write what holds every check better: what these programs are tried for is elsewhere.
        if "What contextual advice would you offer" in prompt or "without changing anything it does" in prompt:
            return ""
        return self.again if warmth == 0.7 else self.written.pop(0)


@pytest.fixture
def unsearched(monkeypatch):
    """What her model is asked for where nothing is found without it."""
    async def search(*_a, **_k):
        return searching.Found()

    monkeypatch.setattr(maker, "search", search)


def _make(tmp_path, model: _Model, work: Work | None = None, *, request: str = "Make a game where I catch the moths."):
    return _in_a_browser(lambda browser: maker.make(request, ask=model.ask, write=model.write,
                                                    work=work or Work("w", "moths"), where=tmp_path, browser=browser))


_RULES = GOOD[: GOOD.index("  draw(s, g)")] + "})"
_LOOKS = "({" + GOOD[GOOD.index("  draw(s, g)"):].rstrip()[:-2] + "})"


def test_it_is_tested_before_it_is_written_and_kept_whole(tmp_path):
    work = Work("w", "moths")
    made = _make(tmp_path, _Model([f"Tests.\n```js\n{TESTS}\n```", f"I will move the hand.\n```js\n{_RULES}\n```", f"A dark room.\n```js\n{_LOOKS}\n```"]), work)
    assert made is not None and made.working() and made.trial.failing() == []
    assert made.path.is_file() and "Frame.open(PROGRAM)" in made.path.read_text()
    design, parts, asked = maker.parts_of(made.folder)
    assert design.name == "Moth Lamp" and "update" in parts.functions and asked == "Make a game where I catch the moths."
    told = [row["what"] for row in work.seen()["happened"]]
    assert told.index("design") < told.index("code") < told.index("tried")
    assert any(row["what"] == "says" and "move the hand" in row["words"] for row in work.seen()["happened"])


def test_what_she_said_in_chat_as_she_began_is_kept_out_of_the_design(tmp_path):
    """2931800e1 (3 December 2026) kept what she says in chat out of the work it is about: the design is made from what was asked."""
    model = _Model([])
    made = maker._Maker("Make a game where I catch the moths.", ask=model.ask, write=model.write, work=Work("w", "x"), folder=tmp_path, browser=None)
    asyncio.run(made.designed())
    assert model.asked and not any("You have told them" in prompt for prompt in model.asked)
    assert "told" not in maker.make.__code__.co_varnames[: maker.make.__code__.co_kwonlyargcount + maker.make.__code__.co_argcount]


def test_what_fails_is_mended_by_the_part_that_is_wrong_and_kept_only_where_less_fails(tmp_path, unsearched):
    wrong = _RULES.replace("s.saved++", "s.saved += 0")
    worse = "Trying.\n```js\n({ update(s, e) { s.moths = null; } })\n```"
    right = "The catch did not count.\n```js\n({ update" + _RULES.split("  update", 1)[1].split("  score(s)")[0].rstrip().rstrip(",") + " })\n```"
    work = Work("w", "moths")
    made = _make(tmp_path, _Model([f"```js\n{TESTS}\n```", f"```js\n{wrong}\n```", f"```js\n{_LOOKS}\n```", worse, right]), work)
    assert made is not None and made.trial.failing() == [] and "s.saved++" in made.parts.functions["update"]
    said = " ".join(row.get("words", "") for row in work.seen()["happened"])
    assert "Not kept" in said and "Kept" in said


class _ModelWithItsState(_Model):
    """Brings back a state of its own with each thing it writes, where one is asked for, as her model's client does."""

    async def write(self, prompt, n, *, warmth=0.2, given=""):
        from core.consciousness import her_model_state

        said = await super().write(prompt, n, warmth=warmth, given=given)
        if her_model_state.asked_for():
            her_model_state.heard({"her_state": {"layer": 35, "width": 4, "taken_out": 40, "passes": 2, "prompt_end": None,
                                                 "written_end": np.full(4, len(said), np.float16).tobytes()}})
        return said


def test_each_mend_is_kept_with_her_models_state_as_it_wrote_it_and_whether_it_made_less_wrong(tmp_path, unsearched,
                                                                                                monkeypatch):
    """The second step of coupling her model's state to the rest of her mind (review of 29 November 2026): a reading of
    it is learned from her own outcomes, and a mend tried is one."""
    from core.consciousness import her_model_state

    monkeypatch.setattr(her_model_state, "_where", lambda: tmp_path / "states")
    wrong = _RULES.replace("s.saved++", "s.saved += 0")
    worse = "Trying.\n```js\n({ update(s, e) { s.moths = null; } })\n```"
    right = "The catch did not count.\n```js\n({ update" + _RULES.split("  update", 1)[1].split("  score(s)")[0].rstrip().rstrip(",") + " })\n```"
    made = _make(tmp_path, _ModelWithItsState([f"```js\n{TESTS}\n```", f"```js\n{wrong}\n```", f"```js\n{_LOOKS}\n```",
                                                        worse, right]))
    assert made is not None and made.trial.failing() == []
    states, came_out_well, rows = her_model_state.kept_so_far("a mend", root=tmp_path / "states")
    assert list(came_out_well) == [False, True]
    # Each with the state brought back as that mend was written, and nothing but the mends.
    assert [float(s[1][0]) for s in states] == [float(np.float16(len(worse))), float(np.float16(len(right)))]
    assert rows[0]["program"] == "game" and rows[0]["failing_after"] >= rows[0]["failing_before"]


def test_a_test_her_model_reads_as_wrong_stands_where_nothing_tried_bears_it_out(tmp_path, unsearched):
    """Bryan, 30 November 2026: the model is never "the authority or deciding factor". A test that expects seven where the program
    gives one, read by her model as wrong, with no second test of its rule holding and nothing it asks for missing, stands."""
    wrong = TESTS.replace('t.expect(t.score === 1, "score " + t.score)', 't.expect(t.score === 7, "score " + t.score)')
    right = 'The test is wrong: one moth is one.\n```js\n' + TESTS.splitlines()[0] + "\n```"
    work = Work("w", "moths")
    made = _make(tmp_path, _Model([f"```js\n{wrong}\n```", f"```js\n{_RULES}\n```", f"```js\n{_LOOKS}\n```",
                                   "It is right as it is.", right]), work)
    assert made is not None and [r.name for r in made.trial.failing()] == ["a moth that is caught is saved"] and "=== 7" in made.parts.tests
    assert any("Not taken: tests her model would write again" in row.get("words", "") for row in work.seen()["happened"])
    made = _make(tmp_path / "b", _Model([f"```js\n{wrong}\n```", f"```js\n{_RULES}\n```", f"```js\n{_LOOKS}\n```",
                                         "It is right as it is.", "It is right as it is.", "It is the program: a moth is worth seven."]))
    assert made is not None and [r.name for r in made.trial.failing()] == ["a moth that is caught is saved"]


def test_a_word_in_the_middle_of_it_goes_back_to_the_design(tmp_path):
    work = Work("w", "moths")
    model = _Model([f"```js\n{TESTS}\n```", f"```js\n{_RULES}\n```", f"```js\n{_LOOKS}\n```"])
    later = model.design.model_copy(deep=True)
    later.rules.append(Rule(says="the lamp is green", of="make the lamp green"))
    model.written += ['```js\ntest("the lamp is green", t => { t.s.lamp = 2; t.tick(0.1); t.expect(t.s.lamp === 2); });\n```',
                      "Green now.\n```js\n({ draw(s, g) { g.clear(\"#020\"); g.circle(W / 2, H / 2, 30, \"#0f0\"); for (const m of s.moths) g.circle(m.x, m.y, 9, \"#cfc7ff\"); } })\n```"]
    real = model.write

    async def write(prompt, n, **how):
        answer = await real(prompt, n, **how)
        if len(model.written) == 2 and not work.somebody_spoke() and model.design is not later:
            work.say("make the lamp green")
            model.design = later
        return answer

    model.write = write
    made = _make(tmp_path, model, work)
    assert made is not None and "#0f0" in made.parts.functions["draw"] and "make the lamp green" in maker.parts_of(made.folder)[2]


def test_what_breaks_off_leaves_the_program_as_it_stood(tmp_path, unsearched):
    work = Work("w", "moths")
    model = _Model([f"```js\n{TESTS}\n```", f"```js\n{_RULES.replace('s.saved++', 's.saved += 0')}\n```", f"```js\n{_LOOKS}\n```"])
    real, kept = model.write, []

    async def write(prompt, n, **how):
        if not model.written:
            raise RuntimeError("her model went away")
        return await real(prompt, n, **how)

    model.write = write
    made = _in_a_browser(lambda browser: maker.make("Make a game where I catch the moths.", ask=model.ask, write=model.write, work=work,
                                                    where=tmp_path, browser=browser, when_kept=kept.append))
    assert made is not None and made.working() and made.trial.failing() and set(kept) == {made.path}
    assert any(row["what"] == "trouble" and "her model went away" in row["why"] for row in work.seen()["happened"])
    # And it is gone on with from there.
    right = "```js\n({ update" + _RULES.split("  update", 1)[1].split("  score(s)")[0].rstrip().rstrip(",") + " })\n```"
    again = _Model([right])
    made = _in_a_browser(lambda browser: maker.mend(made.folder, ask=again.ask, write=again.write, work=Work("w", "x"), browser=browser))
    assert made is not None and made.trial.failing() == []


def test_what_was_cut_short_before_all_of_it_was_built_is_built(tmp_path):
    model = _Model([f"```js\n{TESTS}\n```", f"```js\n{_RULES}\n```", f"```js\n{_LOOKS}\n```"])
    made = _make(tmp_path, model)
    record = json.loads((made.folder / "program.json").read_text())
    assert record["built"] == [rule.says for rule in made.design.rules]
    record["design"]["rules"].append({"says": "the lamp hums", "of": ""})
    (made.folder / "program.json").write_text(json.dumps(record))
    more = _Model(['```js\ntest("the lamp hums", t => { t.tick(0.1); t.expect(t.s.hum === 1); });\n```',
                   "```js\n({ initial() { return { x: W / 2, y: H / 2, moths: [], next: 0.5, saved: 0, lamp: 3, t: 0, hum: 1 }; } })\n```"])
    made = _in_a_browser(lambda browser: maker.mend(made.folder, ask=more.ask, write=more.write, work=Work("w", "x"), browser=browser))
    assert made is not None and made.trial.failing() == [] and "the lamp hums" in json.loads((made.folder / "program.json").read_text())["built"]
    assert any("To be built in now:\n- the lamp hums" in prompt for prompt in more.asked)


def test_a_work_told_to_stop_is_put_down(tmp_path):
    work = Work("w", "moths")
    model = _Model([f"```js\n{TESTS}\n```"])

    async def write(prompt, n, **_how):
        work.stop()
        raise PutDown("it was stopped")

    model.write = write
    with pytest.raises(PutDown):
        _make(tmp_path, model, work)


# ── the workbench ────────────────────────────────────────────────────

def test_a_work_shows_what_happens_and_what_it_waits_on():
    work = Work("w", "a clock")
    work.step("Writing it")
    work.writing("const a = 1;", 4)
    seen = work.seen()
    assert seen["now"]["what"] == "Writing it" and seen["now"]["writing"] == "const a = 1;" and seen["stalled"] == ""
    work.now["last_wrote"] -= 100
    assert "nothing written for" in work.stalled()
    work.wrote_it()
    work.waits("the conversation, which comes first")
    assert "waiting for the conversation" in work.stalled()
    n = work.seen()["happened"][-1]["n"]
    work.trouble("it broke")
    assert [row["what"] for row in work.seen(after=n)["happened"]] == ["trouble"]


def test_a_work_is_held_let_go_spoken_to_and_stopped():
    async def run():
        work = Work("w", "a clock")
        work.hold()
        waiting = asyncio.create_task(work.may_go_on())
        await asyncio.sleep(0.02)
        assert not waiting.done()
        work.go_on()
        await asyncio.wait_for(waiting, 1)
        work.say("bigger numbers")
        assert work.somebody_spoke() and work.heard() == ["bigger numbers"] and not work.somebody_spoke()
        work.stop()
        with pytest.raises(PutDown):
            await work.may_go_on()

    asyncio.run(run())


def test_an_ask_belongs_to_the_work_it_is_made_in():
    work = get_workbench().begin("one", "a clock")
    with working_on(work):
        assert this_work() is work
    assert this_work() is None
    work.finished("done")
    assert get_workbench().begin("one", "a clock") is work and work.state == "going"
    work.finished("done")


def test_what_is_being_written_reaches_whoever_watches_that_request_and_nobody_else():
    from core.brain.llm import what_is_being_written as written

    seen: list[tuple[str, int]] = []
    with written.watched(lambda text, tokens: seen.append((text, tokens))):
        assert written.watch_for("a")
        written.pass_on({"id": "a", "written": "const x", "tokens_generated": 3})
        written.pass_on({"id": "b", "written": "private", "tokens_generated": 3})
        written.forget("a")
        written.pass_on({"id": "a", "written": "more", "tokens_generated": 9})
    assert not written.watch_for("b")
    assert seen == [("const x", 3)]


def test_the_workbench_is_in_her_window_and_its_script_is_whole():
    root = Path(__file__).resolve().parents[1]
    index = (root / "interface/static/index.html").read_text()
    assert 'data-tab="work"' in index and 'id="pane-work"' in index and "workbench.js" in index
    if shutil.which("node"):
        for script in (root / "interface/static/workbench.js", root / "core/making/frame.js"):
            assert subprocess.run(["node", "--check", str(script)], check=False, capture_output=True).returncode == 0, script


def test_the_works_routes_show_and_steer(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from interface.auth import _require_internal
    from interface.routes import work as routes

    app = FastAPI()
    app.include_router(routes.router, prefix="/api")
    app.dependency_overrides[_require_internal] = lambda: None
    client = TestClient(app)
    work = get_workbench().begin("seen1", "a clock")
    work.step("Writing it")
    assert "seen1" in [w["id"] for w in client.get("/api/work").json()["works"]]
    got = client.get("/api/work/seen1").json()
    assert got["happened"][-1]["title"] == "Writing it"
    assert client.get(f"/api/work/seen1?after={got['happened'][-1]['n']}").json()["happened"] == []
    assert client.post("/api/work/seen1/hold").json()["state"] == "held"
    assert client.post("/api/work/seen1/go_on").json()["state"] == "going"
    assert client.get("/api/work/none").status_code == 404
    assert "workbench" in client.get("/api/workbench").text
    work.finished("done")


# ── a request carried out by it ──────────────────────────────────────

def _request(tmp_path, said="Could you make me a moth game? Put it in my Documents."):
    from core.understanding.requests_of_her import RequestsOfHer

    ledger = RequestsOfHer(tmp_path / "r.json")
    return ledger, ledger.asked(said, effect="program", conversation="c")


def test_what_is_so_of_a_program_is_told_rule_by_rule_and_where_it_is(tmp_path, monkeypatch):
    from core.making.trying import Result, Trial
    from core.understanding.carriers import building

    _ledger, request = _request(tmp_path)
    home = tmp_path / "home"
    (home / "Documents").mkdir(parents=True)
    (home / "Music").mkdir()
    monkeypatch.setattr(building.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(building, "runs_here", lambda app, **kw: True)
    from core.rebuilding import as_a_mac_app as apps

    def installed(page, name, *, accent="", picture=None):
        app = tmp_path / f"{name}.app"
        app.mkdir(exist_ok=True)
        return app

    monkeypatch.setattr(apps, "as_a_mac_app", installed)
    page = tmp_path / "index.html"
    page.write_text("x")
    made = maker.Made(_design(), maker.Parts(), tmp_path, page,
                      Trial([Result("it begins", True), Result("it is drawn", True)], [Result("a moth is saved", True), Result("it ends", False, "still going")]), 60.0)
    came = asyncio.run(building._as_it_came_out(request, made))
    stands = {part.what: part.stands for part in came.parts}
    assert stands["a moth is saved"] == "met" and stands["it ends"] == "unmet" and stands["it is in Documents"] == "met"
    assert (home / "Documents" / "Moth Lamp.app").is_symlink() and not (home / "Music" / "Moth Lamp.app").exists()
    assert came.made["app"].endswith("Moth Lamp.app") and came.again


def test_something_of_theirs_of_the_same_name_is_left(tmp_path):
    from core.understanding.carriers.building import _linked_in

    (tmp_path / "Clock.app").mkdir()
    assert _linked_in(tmp_path, tmp_path / "made" / "Clock.app", "Clock") is None


def test_a_request_told_to_stop_is_set_aside_and_not_reported_as_failed(tmp_path):
    from core.understanding import carrying_out
    from core.understanding.requests_of_her import SET_ASIDE

    ledger, request = _request(tmp_path)

    async def carrier(request, tell):
        raise PutDown("it was stopped")

    asyncio.run(carrying_out.carry_out(request, carrier, tell=lambda line: None, ledger=ledger))
    assert request.stands == SET_ASIDE and request.tries[-1].how == "it was stopped by them"


def test_words_said_to_a_work_reach_it_or_take_the_request_up_again(tmp_path, monkeypatch):
    from core.understanding import carrying_out
    from interface.routes import chat_carrying_out as chat

    ledger, request = _request(tmp_path)
    monkeypatch.setattr(chat, "get_requests_of_her", lambda: ledger)
    work = get_workbench().begin(request.id, "a moth game")
    monkeypatch.setattr(carrying_out, "is_under_way", lambda r: True)
    assert asyncio.run(chat.said_to_work(request.id, "make it green")) == "heard" and work.heard() == ["make it green"]
    begun: list[str] = []
    monkeypatch.setattr(carrying_out, "is_under_way", lambda r: False)
    monkeypatch.setattr(carrying_out, "begin", lambda r, **kw: begun.append(r.effect) or True)
    request.made["page"] = str(tmp_path / "index.html")
    assert asyncio.run(chat.said_to_work(request.id, "and slower")) == "taken up again"
    assert begun == ["program_changed"] and request.added == ["make it green", "and slower"]
    work.finished("done")


def test_work_waiting_for_a_program_type_resumes_only_with_an_explicit_choice(tmp_path, monkeypatch):
    from core.making.which_kind import PROGRAM_TYPE, program_type_answer, program_type_question
    from core.understanding import carrying_out
    from interface.routes import chat_carrying_out as chat

    ledger, request = _request(tmp_path, "Help me keep track of my books.")
    question = request.ask(program_type_question(preview=False), about=PROGRAM_TYPE)
    monkeypatch.setattr(chat, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(carrying_out, "is_under_way", lambda _: False)
    begun = []
    monkeypatch.setattr(carrying_out, "begin", lambda item, **_: begun.append(item.whole) or True)
    assert asyncio.run(chat.said_to_work(request.id, "Maybe one with a blue cover.")) == "program_type_required"
    assert asyncio.run(chat.gone_on_with(request.id)) == question.words
    assert request.waits_on() is question and not begun
    assert asyncio.run(chat.said_to_work(request.id, "An app.")) == "taken up again"
    assert question.answer == "An app." and request.waits_on() is None
    assert begun[0].endswith("An app.") and program_type_answer(question.answer, preview=False) == "app"
    # Nothing shows of it until its execution is admitted, which the stand-in for ``begin`` does not do.
    assert get_workbench().get(request.id) is None


def test_a_program_type_question_survives_a_workbench_reconstruction(tmp_path):
    from core.making.which_kind import PROGRAM_TYPE, program_type_question
    from core.understanding.carrying_out import CameTo, carry_out
    from core.understanding.requests_of_her import ASKED, RequestsOfHer
    from interface.routes.work import _from_project, _work_progress

    ledger, request = _request(tmp_path, "Make a game or an app for sorting seeds.")
    words = program_type_question(preview=False)

    async def carrier(item, _tell):
        item.ask(words, about=PROGRAM_TYPE)
        return CameTo(how="established the unresolved type", again=False, waiting_for_answer=True)

    asyncio.run(carry_out(request, carrier, tell=lambda _: None, ledger=ledger))
    restored = RequestsOfHer(tmp_path / "r.json").get(request.id)
    assert restored is not None and restored.stands == ASKED
    view = _from_project(restored).seen()
    _work_progress(view, restored)
    assert view["waiting_for_answer"] == {"about": PROGRAM_TYPE, "words": words}
    assert any(event["what"] == "asks" and event["about"] == PROGRAM_TYPE for event in view["happened"])


def test_she_can_say_how_a_work_goes_from_the_work(tmp_path, monkeypatch):
    from interface.routes import chat_carrying_out as chat

    _ledger, request = _request(tmp_path)
    work = get_workbench().begin(request.id, "a moth game")
    work.step("Mending it: the lamp")
    work.tried("Trying it", [{"name": "it ends", "ok": False}, {"name": "it begins", "ok": True}])
    told = chat._as_it_goes(request)
    assert told["doing_now"] == "Mending it: the lamp" and "failing now: it ends" in told["lately"]
    work.finished("done")
    assert chat._as_it_goes(request) == {}


# ── her own mends, before her model's ─────────────────────────────────

ADDER = '''import sys


def total(rows):
    out = 0
    for row in rows:
        out = out - float(row)
    return out


def main():
    if "--help" in sys.argv:
        print("adds up the numbers it is given, one a line")
        return
    rows = [line for line in sys.stdin.read().split() if line]
    print("total", round(total(rows), 2))
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
'''
ADDS = [{"rule": "adds", "typed": "1\n2\n", "prints": ["total 3.0"]}, {"rule": "adds", "typed": "5\n5\n5\n", "prints": ["total 15.0"]},
        {"rule": "none", "typed": "", "prints": ["total 0"]}]


def _tool_maker(tmp_path, text: str, cases: list, model) -> maker._Maker:
    made = maker._Maker("add these up", ask=model.ask, write=model.write, work=Work("w", "x"), folder=tmp_path, browser=None)
    made.design = _design(name="Adder", kind="tool", language="python", state={}, controls=[], rules=[Rule(says="adds", of="add")])
    made.parts = maker.Parts(text=text, cases=[Case.model_validate(c).model_dump() for c in cases])
    return made


class _Nobody:
    """A model that is not to be asked."""

    def __init__(self):
        self.asked = []

    async def ask(self, prompt, *_a, **_k):
        self.asked.append(prompt)

    async def write(self, prompt, *_a, **_k):
        self.asked.append(prompt)
        return ""


def test_her_own_python_mends_a_tool_before_her_model_is_asked(tmp_path):
    model = _Nobody()
    made = _tool_maker(tmp_path, ADDER, ADDS, model)
    asyncio.run(made.mended())
    assert made.trial.failing() == [] and model.asked == []
    assert "import json" in made.parts.text and "out + float(row)" in made.parts.text
    said = [row["words"] for row in made.work.seen()["happened"] if row["what"] == "says"]
    assert any(words.startswith(("Kept a mend of her own, written without her model: added `import json`", "Kept a mend she found by searching: added `import json`")) for words in said)
    assert json.loads((tmp_path / "program.json").read_text())["parts"]["text"] == made.parts.text


def test_a_change_made_to_fit_one_case_is_not_kept(tmp_path):
    """One case of a rule, and a template that makes it so: nothing says the rule holds anywhere else."""
    model = _Nobody()
    code = ADDER.replace("import sys", "import json\nimport sys").replace("out = out - float(row)", "out = out + float(row)").replace("round(total(rows), 2)", "round(total(rows), 2) - 0")
    made = _tool_maker(tmp_path, code, [{"rule": "adds", "typed": "1\n2\n", "prints": ["total 4.0"]}, ADDS[1]], model)
    asyncio.run(made.mended())
    assert made.parts.text == code and [r.ok for r in made.trial.rules] == [False, True]


def test_what_can_be_read_to_be_wrong_is_told_without_running_it(tmp_path):
    trial = asyncio.run(try_tool(ADDER, languages()["python"], []))
    assert any(r.name == "nothing in it is wrong that can be read" and "json" in r.why and not r.ok for r in trial.generic)


def test_a_piece_above_a_tool_is_never_what_is_mended(tmp_path):
    from core.making import her_own_mends as own

    assert own.ran({"a": {3, 40, 41}}, {"b": {3, 41}}, after=10) == [(40, 1.0), (41, pytest.approx(0.707, abs=0.01))]
    assert list(own.missing_imports("x = 1\n", "name 'nowhere' is not defined")) == []
    (_sort, says, code), = own.missing_imports('"""What it is."""\nfrom __future__ import annotations\nx = 1\n', "NameError: name \\'re\\' is not defined")
    assert says == "added `import re`" and code.splitlines()[2] == "import re"


def test_small_edits_are_guesses_and_the_one_that_gains_is_kept(tmp_path, unsearched):
    from core.self_modification.edits_her_model_proposes import ProposedEdit, ProposedEdits

    wrong = _RULES.replace("s.saved++", "s.saved += 0")
    work = Work("w", "moths")
    model = _Model([f"```js\n{TESTS}\n```", f"```js\n{wrong}\n```", f"```js\n{_LOOKS}\n```"])
    real = model.ask

    async def ask(prompt, schema, n, *, given=""):
        if schema is not ProposedEdits:
            return await real(prompt, schema, n, given=given)
        line = next(int(row[:4]) for row in prompt.splitlines() if row[4:5] == ":" and "s.saved += 0" in row)
        return ProposedEdits(edits=[ProposedEdit(line=line, old="s.lamp--", new="s.lamp = 0", why="the lamp"),
                                    ProposedEdit(line=line, old="s.nowhere", new="1", why="not there"),
                                    ProposedEdit(line=line, old="s.saved += 0", new="s.saved++", why="a catch did not count.")])

    model.ask = ask
    made = _make(tmp_path, model, work)
    assert made is not None and made.trial.failing() == [] and "s.saved++" in made.parts.code() and "s.lamp = 0" not in made.parts.code()
    assert any(row["what"] == "says" and row["words"].startswith("Kept a small edit: a catch did not count.") for row in work.seen()["happened"])


def test_a_program_that_cannot_be_read_is_never_the_better_of_two():
    from core.making.trying import Result, Trial

    broken = Trial(generic=[Result("it can be read", False, "Unexpected token")])
    partly = Trial(generic=[Result("it begins", True), Result("it is shown", True)], rules=[Result(f"rule {n}", n > 6, "no") for n in range(12)])
    stuck = Trial(generic=[Result("it begins", False, "today is not defined")], rules=[Result(f"rule {n}", False, "today", broke=True) for n in range(12)])
    known: set[str] = {r.name for t in (broken, partly, stuck) for r in [*t.generic, *t.rules]}
    assert maker._how_wrong(partly, known) < maker._how_wrong(stuck, known) < maker._how_wrong(broken, known)
    fewer = Trial(generic=partly.generic, rules=partly.rules[:4])
    assert maker._how_wrong(partly, known) < maker._how_wrong(fewer, known), "what is no longer got as far as is not right"


def test_an_edit_that_breaks_the_program_is_not_kept_and_a_mend_that_lets_it_be_read_is(tmp_path):
    from core.self_modification.edits_her_model_proposes import ProposedEdit, ProposedEdits

    half = _RULES.replace("s.saved++", "s.saved += 0")
    model = _Model([f"```js\n{TESTS}\n```", f"```js\n{half}\n```", f"```js\n{_LOOKS}\n```", "It is right as it is.", "It is the program."])
    real = model.ask

    async def ask(prompt, schema, n, *, given=""):
        if schema is not ProposedEdits:
            return await real(prompt, schema, n, given=given)
        return ProposedEdits(edits=[ProposedEdit(line=2, old="", new="const const x;", why="breaks it")])

    model.ask = ask
    made = _make(tmp_path, model)
    assert "const const" not in made.parts.code() and any(r.name == "it begins" and r.ok for r in made.trial.generic)
    # And the other way about: what could not be read, and now can and fails at more.
    again = maker._Maker("x", ask=ask, write=model.write, work=Work("w", "x"), folder=tmp_path, browser=None)
    again.design = _design()
    from core.making.trying import Result, Trial

    again.trial = Trial(generic=[Result("it can be read", False, "Identifier 'a' has already been declared")])
    read = Trial(generic=[Result("it begins", False, "today is not defined")], rules=[Result(f"rule {n}", False, "today") for n in range(10)])
    assert again._wrong(read) < again._wrong(again.trial)


def test_what_mended_one_program_is_there_for_the_next(tmp_path, monkeypatch, what_has_worked_here):
    import core.cognition.evidence_relevance as relevance
    from core.making.what_has_worked import Kept

    monkeypatch.setattr(relevance, "vectors_if_ready", lambda texts: [[float("score" in t), float("import" in t or "json" in t), 0.1] for t in texts])
    asyncio.run(_tool_maker(tmp_path, ADDER, ADDS, _Nobody()).mended())
    held = Kept(tmp_path / "kept" / "what_has_worked.json")
    assert any("json" in m for m in held.like("tool", "NameError: name 'json' is not defined"))
    assert held.like("game", "NameError: name 'json' is not defined") == [], "of its own kind"
    assert held.pays("missing_import") > held.pays("never_tried") == 0.5
    held.tried("x", kept=False)
    assert held.pays("x") == pytest.approx(1 / 3)


def test_functions_of_programs_that_held_are_what_the_next_starts_from(tmp_path, monkeypatch):
    import core.cognition.evidence_relevance as relevance
    from core.making.what_has_worked import functions_like

    monkeypatch.setattr(relevance, "vectors_if_ready", lambda texts: [[float("wind" in t), float("score" in t)] for t in texts])
    for name, ok in (("good", True), ("bad", False)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "program.json").write_text(json.dumps({"design": {"kind": "game", "functions": ["gust(s, dt): moves the wind", "tally(s): the score"]},
            "parts": {"functions": {"gust": f"gust(s) {{ /* {name} */ }}", "tally": "tally(s) {}"}}, "tried": [{"name": "it begins", "ok": ok}]}))
    got = functions_like(["blow(s): the wind rises"], tmp_path, kind="game", at_most=1)
    assert got == ["gust(s) { /* good */ }"] and functions_like(["blow(s): the wind"], tmp_path, kind="app") == []
    assert functions_like(["blow(s): the wind"], tmp_path, kind="game", but=tmp_path / "good") == []


def test_a_test_some_version_held_to_is_not_the_one_that_is_wrong(tmp_path):
    from core.making.trying import Result

    made = maker._Maker("x", ask=None, write=None, work=Work("w", "x"), folder=tmp_path, browser=None)
    made._failed_by = {"held once": {"a", "b"}, "never held": {"a", "b"}, "seen once": {"a"}, "asks for nothing there": {"a"}}
    made._held_by = {"held once": {"c"}}
    failing = [Result(name, False, the_test=name.startswith("asks")) for name in made._failed_by]
    assert [r.name for r in made._to_be_doubted(failing)] == ["never held", "asks for nothing there"]


def test_a_test_that_holds_whatever_happens_is_not_one_it_no_longer_gets_as_far_as():
    from core.making.trying import Result, Trial

    before = Trial(generic=[Result("it begins", True)], rules=[Result("a", True), Result("b", False, "no")])
    after = Trial(generic=[Result("it begins", True)], rules=[Result("a", True)], hollow=["b"])
    known = {"it begins", "a", "b"}
    assert maker._how_wrong(after, known) == (0, 0.0) < maker._how_wrong(before, known)


def test_what_it_holds_to_already_is_not_built_again_and_what_leaves_it_worse_is_not_kept(tmp_path, unsearched):
    model = _Model([f"```js\n{TESTS}\n```", f"```js\n{_RULES}\n```", f"```js\n{_LOOKS}\n```"])
    made = _make(tmp_path, model)
    record = json.loads((made.folder / "program.json").read_text())
    record["design"]["rules"] += [{"says": "a moth comes in time", "of": ""}]
    (made.folder / "program.json").write_text(json.dumps(record))
    here = '```js\ntest("a moth comes in time", t => { t.tick(1); t.expect(t.s.moths.length > 0); });\n```'
    work, model = Work("w", "x"), _Model([here])
    again = _in_a_browser(lambda browser: maker.mend(made.folder, ask=model.ask, write=model.write, work=work, browser=browser))
    assert again.trial.failing() == [] and model.written == [] and any(r["what"] == "says" and "does that already" in r["words"] for r in work.seen()["happened"])
    record = json.loads((made.folder / "program.json").read_text())
    # Asked for: a rule nobody asked for that cannot be made to hold is let go (her_own), and this one is to keep failing.
    record["design"]["rules"] += [{"says": "it rains", "of": "it rains"}]
    (made.folder / "program.json").write_text(json.dumps(record))
    rains = '```js\ntest("it rains", t => { t.tick(0.1); t.expect(t.s.rain === 9, "no rain"); });\n```'
    worse = "Rain.\n```js\n({ update(s, e) { s.nothing.there; } })\n```"
    work, model = Work("w", "x"), _Model([rains, worse, "Nothing to change.", "Nothing to change.", "It is the program.", "It is the program."])
    again = _in_a_browser(lambda browser: maker.mend(made.folder, ask=model.ask, write=model.write, work=work, browser=browser))
    assert [r.name for r in again.trial.failing()] == ["it rains"] and "nothing.there" not in again.parts.code()
    assert any(r["what"] == "says" and "so it is as it was before" in r["words"] for r in work.seen()["happened"])


SETTLES = "settle(b) { const out = [], o = Object.entries(b).filter(([, v]) => v < 0).map(([n, v]) => [n, -v]), c = Object.entries(b).filter(([, v]) => v > 0); let i = 0, j = 0; while (i < o.length && j < c.length) { const a = Math.min(o[i][1], c[j][1]); out.push({ from: o[i][0], to: c[j][0], amount: a }); o[i][1] -= a; c[j][1] -= a; if (!o[i][1]) i++; if (!c[j][1]) j++; } return out; }"


def _fewest():
    return maker.Another(function="settle", claims="It settles everyone up in the fewest payments.",
                         inputs="r => { const a = 1 + Math.floor(r() * 9), b = 1 + Math.floor(r() * 9); return [r() < 0.5 ? { A: a, B: b, C: -b, D: -a } : { A: a, B: -a }]; }",
                         surely="b => { const v = Object.values(b); const two = v.length > 2; return two ? 2 : 1; }",
                         holds="(got, sure) => got.length <= sure")


def test_what_is_worked_out_is_held_to_the_same_worked_out_another_way(tmp_path):
    """20 of 20 on its own tests, and not the fewest payments: A owed 3, B owed 5, C owes 5 and D owes 3 is two, and it makes three."""
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "rye"}]}, functions=["settle(b): who pays whom"])
    app = APP.replace("  view(s, ui)", f"  {SETTLES},\n  view(s, ui)")
    trial = _tried(page_of(design, app, tests=maker.another_way(_fewest())), tmp_path)
    (result,) = trial.rules
    assert result.name == "It settles everyone up in the fewest payments, worked out another way" and not result.ok and "is what is surely so" in result.why
    better = SETTLES.replace("let i = 0, j = 0;", "for (const x of o) { const k = c.findIndex((y) => y[1] === x[1]); if (k >= 0) { out.push({ from: x[0], to: c[k][0], amount: x[1] }); c.splice(k, 1); x[1] = 0; } } for (let k = o.length - 1; k >= 0; k--) if (!o[k][1]) o.splice(k, 1); let i = 0, j = 0;")
    trial = _tried(page_of(design, app.replace(SETTLES, better), tests=maker.another_way(_fewest())), tmp_path)
    assert [r.ok for r in trial.rules] == [True] and trial.hollow == [], "it needs nothing to happen, and is no less a check for it"
    empty = _fewest().model_copy(update={"holds": "() => true"})
    (result,) = _tried(page_of(design, app, tests=maker.another_way(empty)), tmp_path).rules
    assert result.the_test and "says nothing" in result.why


def test_a_check_of_what_is_mostly_nothing_is_no_check_that_says_nothing(tmp_path):
    """LIVE 28 November 2026 a dinner planner's clash finder gave nothing for a dish nobody minds, and was right to for most of
    what it was tried on; its check was held to say nothing, for holding of nothing where nothing is right."""
    clash = "clash(dish, guest) { const hit = dish.find((x) => guest.includes(x)); return hit === undefined ? null : hit + ' allergy'; }"
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "rye"}]}, functions=["clash(dish, guest): what clashes"])
    app = APP.replace("  view(s, ui)", f"  {clash},\n  view(s, ui)")
    check = maker.Another(function="clash", claims="It names the first thing in the dish the guest cannot eat, or nothing.",
                          inputs="r => [[r.pick(['egg', 'rice', 'leek'])], r() < 0.15 ? ['egg'] : ['nuts']]",
                          surely="(dish, guest) => { const hit = dish.find((x) => guest.includes(x)); return hit === undefined ? null : hit + ' allergy'; }",
                          holds="(got, sure) => got === sure")
    (result,) = _tried(page_of(design, app, tests=maker.another_way(check)), tmp_path).rules
    assert result.ok, result.why


def test_a_check_that_breaks_on_whatever_it_is_given_is_the_check_s_fault(tmp_path):
    """LIVE 28 November 2026 "sure is not a function", from a check's own words, was laid on a reading app's search."""
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "rye"}]}, functions=["settle(b): who pays whom"])
    app = APP.replace("  view(s, ui)", f"  {SETTLES},\n  view(s, ui)")
    broken = _fewest().model_copy(update={"holds": "(got, sure) => got.length <= sure()"})
    (result,) = _tried(page_of(design, app, tests=maker.another_way(broken)), tmp_path).rules
    assert result.the_test and not result.ok and "sure is not a function" in result.why


def test_a_program_is_held_to_another_way_once_it_is_built(tmp_path):
    made = maker._Maker("x", ask=None, write=None, work=Work("w", "x"), folder=tmp_path, browser=None)
    made.design = _design(functions=["settle(b): who pays whom"])
    made.parts.functions = {"settle": SETTLES}
    asked, ran = [], []

    async def ask(prompt, schema, n, *, given=""):
        asked.append(schema)
        return maker.Anothers(checks=[_fewest(), _fewest().model_copy(update={"function": "nowhere"})])

    async def mended():
        ran.append(True)

    async def kept():
        return tmp_path

    made.ask, made.mended, made.kept = ask, mended, kept
    asyncio.run(made.worked_out_another_way())
    assert asked == [maker.Anothers] and ran and made.parts.tests.count("worked out another way") == 1
    asyncio.run(made.worked_out_another_way())
    assert asked == [maker.Anothers], "once"


BETTER = SETTLES.replace("let i = 0, j = 0;", "for (const x of o) { const k = c.findIndex((y) => y[1] === x[1]); if (k >= 0) { out.push({ from: x[0], to: c[k][0], amount: x[1] }); c.splice(k, 1); x[1] = 0; } } for (let k = o.length - 1; k >= 0; k--) if (!o[k][1]) o.splice(k, 1); let i = 0, j = 0;")


@pytest.mark.parametrize("third,agrees", [(BETTER, True), (SETTLES, False)])
def test_where_two_workings_part_a_third_decides_and_where_none_agree_they_are_asked(tmp_path, third, agrees):
    """What to ask is found by what differs, on a case, and is no field of the design for her model to fill."""
    asked: list[tuple[str, str]] = []

    async def ask(prompt, schema, n, *, given=""):
        return None

    async def write(prompt, n, *, warmth=0.2, given=""):
        assert "without sight" not in prompt and SETTLES[:40] not in prompt, "it is written without sight of either"
        return f"```js\n({{ {third} }})\n```"

    async def run(browser):
        work = Work("w", "x")
        work.when_asked = lambda words, goes_with: asked.append((words, goes_with))
        made = maker._Maker("settle up", ask=ask, write=write, work=work, folder=tmp_path, browser=browser)
        made.design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "rye"}]}, functions=["settle(b): who pays whom"])
        made.parts = maker.Parts(functions=maker.patched({}, APP.replace("  view(s, ui)", f"  {SETTLES},\n  view(s, ui)"))[0], tests=maker.another_way(_fewest()))
        made.trial = await made.tried()
        await made.where_two_workings_part([_fewest()])
        return made

    made = _in_a_browser(run)
    name = "It settles everyone up in the fewest payments, worked out another way"
    if agrees:
        assert not asked and made.parts.functions["settle"].startswith("settle(b)") and "splice" in made.parts.functions["settle"] and name in {r.name for r in made.trial.passing()}
    else:
        ((words, goes_with),) = asked
        assert "fewest payments: is that what you want of it?" in words and "For [{" in words and goes_with == "what it does now"
        assert maker.ANOTHER_WAY not in made.parts.tests and name not in {r.name for r in made.trial.failing()}


AGAIN_MOTH = '```js\ntest("a moth that is caught is saved", t => { t.s.moths = [{ x: 200, y: 400 }, { x: 900, y: 20 }]; t.s.next = 9; t.point(200, 400, 0.1); t.expect(t.s.saved === 1 && t.s.moths.length === 1, "saved " + t.s.saved); });\n```'


def test_a_mistake_is_put_right_by_searching_and_her_model_writes_no_code_of_it(tmp_path):
    """Two tests of the rule have to hold with it: one that fits a single test may be no mend at all."""
    work = Work("w", "moths")
    model = _Model([f"```js\n{TESTS}\n```", f"```js\n{_RULES.replace('s.saved++', 's.saved += 0')}\n```", f"```js\n{_LOOKS}\n```"], again=AGAIN_MOTH)
    made = _make(tmp_path, model, work)
    assert made is not None and made.trial.failing() == [] and model.written == []
    said = [row["words"] for row in work.seen()["happened"] if row["what"] == "says"]
    assert any(words.startswith("Kept a mend she found by searching") for words in said)
    assert maker.AGAIN in made.parts.tests


def test_two_tests_of_a_rule_that_part_are_read_before_anything_is_mended_to_either(tmp_path):
    wrong = TESTS.replace('t.expect(t.score === 1, "score " + t.score)', 't.expect(t.score === 7, "score " + t.score)')
    right = "The test is wrong: one moth is one.\n```js\n" + TESTS.splitlines()[0] + "\n```"
    work = Work("w", "moths")
    model = _Model([f"```js\n{wrong}\n```", f"```js\n{_RULES}\n```", f"```js\n{_LOOKS}\n```", right], again=AGAIN_MOTH)
    made = _make(tmp_path, model, work)
    assert made is not None and made.trial.failing() == [] and "=== 1" in made.parts.tests and model.written == []
    steps = [row["title"] for row in work.seen()["happened"] if row["what"] == "step"]
    assert "Testing again, another way, what fails" in steps and not any(step.startswith(("Searching", "Mending")) for step in steps)
    assert any("Another test of the same rule holds" in prompt for prompt in model.asked)


def test_a_rule_that_is_tested_twice_is_one_rule_and_is_had_where_both_hold():
    from core.making.trying import by_rule

    both = [Result("it counts", True), Result("it counts" + maker.AGAIN, False, "it does not"), Result("it ends", True)]
    assert [(r.name, r.ok) for r in by_rule(both)] == [("it counts", False), ("it ends", True)]
    assert maker._how_much_is_wrong([Result("it counts", False), Result("it counts" + maker.AGAIN, False)]) == maker._how_much_is_wrong([Result("it counts", False)])


# ── what is true of any program, that no test of its rules says ──────

SHELF = """({
  initial() { return { books: [], title: "", by: { Ana: 0 } }; },
  next(s) { return s.books.reduce((n, b) => Math.max(n, b.id), 0) + 1; },
  update(s, e) {
    if (e.type === "input") { s[e.name] = e.value; return s; }
    if (e.name === "add" && s.title.trim()) { s.books.push({ id: this.next(s), title: s.title, who: "Ana" }); s.title = ""; }
    if (e.name === "drop") { s.books = s.books.filter((b) => b.id !== e.value); }
    s.by = { Ana: s.books.filter((b) => b.who === "Ana").length };
    return s;
  },
  view(s, ui) { return ui.column(ui.title("Shelf"), ui.input("Title", "title", s.title), ui.button("Add", "add"), ui.text("Ana has " + s.by.Ana),
    ui.list(s.books.slice().sort((a, b) => a.title.localeCompare(b.title)), (b) => ui.row(ui.text(b.title), ui.button("Drop " + b.title, "drop", b.id)))); },
})"""
SHELF_STATE = {"books": [{"id": 1, "title": "Emma", "who": "Ana"}], "title": "", "by": {"Ana": 1}}


def test_a_program_that_keeps_things_rightly_is_found_nothing_wrong_with(tmp_path):
    trial = _tried(page_of(_design(name="Shelf", kind="app", controls=[], state=SHELF_STATE), SHELF, tests=""), tmp_path)
    assert [f"{r.name}: {r.why}" for r in trial.failing()] == []
    assert {"showing it changes nothing in it", "each thing in it can be told from the others", "nothing is put in where nothing was filled in",
            "what is put in and taken out again leaves it as it was", "it is quick with a lot in it"} <= {r.name for r in trial.passing()}


@pytest.mark.parametrize("was,instead,named", [
    ("s.books.reduce((n, b) => Math.max(n, b.id), 0) + 1", "s.books.length + 1", "each thing in it can be told from the others"),
    ("s.books.slice().sort(", "s.books.sort(", "showing it changes nothing in it"),
    ('e.name === "add" && s.title.trim()', 'e.name === "add"', "nothing is put in where nothing was filled in"),
    ("s.by = { Ana: s.books.filter((b) => b.who === \"Ana\").length };", 'if (e.name === "add") s.by = { Ana: s.books.length };', "what is put in and taken out again leaves it as it was"),
])
def test_what_is_wrong_with_how_a_program_keeps_things_is_told_though_no_rule_says_it(tmp_path, was, instead, named):
    """LIVE 24 November 2026 an app at 20 of 20 kept sums of what was no longer there."""
    assert SHELF.count(was) == 1
    trial = _tried(page_of(_design(name="Shelf", kind="app", controls=[], state=SHELF_STATE), SHELF.replace(was, instead), tests=""), tmp_path)
    assert named in {r.name for r in trial.failing()}, [f"{r.name}: {r.why}" for r in trial.failing()]


@pytest.mark.parametrize("was,instead,named", [
    ('g.sky("#11142a", "#1d1233");', 'g.sky("#11142a", "#1d1233"); s.t += 1;', "showing it changes nothing in it"),
    ("s.moths = s.moths.filter((m) => !m.gone);", "s.trail = (s.trail || []); for (let i = 0; i < 3; i++) s.trail.push({ x: s.x, y: s.y }); s.moths = s.moths.filter((m) => !m.gone); s.lamp = 3;", "it does not fill up as it goes on"),
])
def test_a_game_that_changes_as_it_is_drawn_or_fills_up_is_told_so(tmp_path, was, instead, named):
    assert GOOD.count(was) == 1
    design = _design(pieces=["vec"], state={"x": 480, "y": 300, "t": 0, "next": 1, "lamp": 3, "saved": 0, "moths": [{"x": 10, "y": 10}], "trail": []})
    trial = _tried(page_of(design, GOOD.replace(was, instead), tests=""), tmp_path)
    assert named in {r.name for r in trial.failing()}, [f"{r.name}: {r.why}" for r in trial.failing()]


# ── the session as it is watched ─────────────────────────────────────

def _bench_client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from interface.auth import _require_internal
    from interface.routes import work as routes

    app = FastAPI()
    app.include_router(routes.router, prefix="/api")
    app.dependency_overrides[_require_internal] = lambda: None
    return TestClient(app), routes


def test_what_she_writes_is_streamed_a_little_at_a_time():
    _client, routes = _bench_client()
    work = Work("streamed", "a clock")
    work.step("Writing it")

    async def run():
        out, going = [], routes._as_it_goes(work, 0)
        out.append(await anext(going))
        for text in ("const", "const x = 1;", "const y"):
            work.writing(text, 3)
            out.append(await asyncio.wait_for(anext(going), timeout=5))
        work.wrote_it()
        work.reading(40, 100)
        out.append(await asyncio.wait_for(anext(going), timeout=5))
        return [json.loads(event.split("data: ", 1)[1]) for event in out]

    first, one, two, three, last = asyncio.run(run())
    assert first["happened"][0]["title"] == "Writing it" and "happened" in one and one["happened"] == []
    assert (one["now"]["more"], two["now"]["more"], three["now"]["more"]) == ([0, "const"], [5, " x = 1;"], [6, "y"])
    assert last["now"]["is_writing"] is False and last["now"]["reading"] == [40, 100]


def test_how_far_two_texts_are_the_same():
    _client, routes = _bench_client()
    assert [routes._alike(a, b) for a, b in (("", "a"), ("abc", "abd"), ("abc", "abc"), ("abc", "xbc"), ("abcdefg", "abc"))] == [0, 2, 3, 0, 3]


def test_the_program_is_shown_running_apart_from_everything_of_hers(tmp_path, monkeypatch):
    client, routes = _bench_client()
    ledger, request = _request(tmp_path)
    folder = tmp_path / "moth"
    (folder / "pictures").mkdir(parents=True)
    (folder / "index.html").write_text("<p>moths</p>")
    (folder / "icon.png").write_bytes(b"\x89PNG")
    (folder / "program.json").write_text(json.dumps({"design": {"kind": "game"}, "parts": {"functions": {"update": "update(s) {}"}, "tests": "test();"}}))
    request.made["page"] = str(folder / "index.html")
    monkeypatch.setattr(routes, "get_requests_of_her", lambda: ledger)
    get_workbench().begin(request.id, "moths").finished("done")
    shown = client.get(f"/api/work/{request.id}/preview")
    assert shown.text == "<p>moths</p>" and shown.headers["content-security-policy"] == "sandbox allow-scripts"
    assert client.get(f"/api/work/{request.id}/program").json() == {"parts": {"update": "update(s) {}", "tests": "test();"}, "language": "javascript"}
    assert client.get(f"/api/work/{request.id}/picture/icon").status_code == 200
    assert client.get(f"/api/work/{request.id}/picture/..%2f..%2fprogram").status_code == 404
    assert next(w for w in client.get("/api/work").json()["works"] if w["id"] == request.id)["icon"] is True
    assert client.get("/api/work/nobody/preview").status_code == 404


def test_the_works_are_there_after_she_has_been_closed(tmp_path, monkeypatch):
    from core.rebuilding import her_build_writes
    from core.understanding.workbench import Workbench

    monkeypatch.setattr(her_build_writes, "governed", lambda what, path, *a, **_k: Path(path).mkdir(parents=True, exist_ok=True) if what == "ensure_directory" else Path(path).write_text(a[0]))
    bench = Workbench(tmp_path / "b" / "workbench.json")
    one, two = bench.begin("one", "a clock"), bench.begin("two", "a map")
    one.step("Writing it")
    one.wrote("rules", "first")
    one.wrote("rules", "second")
    two.step("Looking")
    two.finished("done")
    assert bench.keep() and not bench.keep(), "written once for what has happened"
    again = Workbench(tmp_path / "b" / "workbench.json")
    again.load()
    assert [(w.id, w.state) for w in again.all()] == [("one", "stopped"), ("two", "done")]
    rows = again.get("one").seen()["happened"]
    assert [r.get("code") for r in rows if r["what"] == "code"] == ["", "second"] and rows[-1]["what"] == "left off"
    assert again.begin("one", "a clock").state == "going", "taken up again, in the same place"
    assert again.get("one").seen()["happened"][0]["title"] == "Writing it"


def test_active_works_remain_addressable_and_restart_with_a_full_history_cache(tmp_path, monkeypatch):
    from core.rebuilding import her_build_writes
    from core.understanding import workbench

    def write(operation, path, *args, **_kwargs):
        if operation == "ensure_directory":
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.write_text(args[0], encoding="utf-8")

    monkeypatch.setattr(her_build_writes, "governed", write)
    monkeypatch.setattr(workbench, "WORKS", 2)
    monkeypatch.setattr(workbench, "KEPT_WORKS", 2)
    path = tmp_path / "workbench.json"
    bench = workbench.Workbench(path)
    reading = bench.begin("reading", "read a large archive")
    held = bench.begin("held", "paused by the user")
    held.hold()
    bench.begin("complete", "already done").finished("done")
    editing = bench.begin("editing", "finish the manuscript")
    assert bench.get("reading") is reading
    assert bench.get("held") is held
    assert bench.get("editing") is editing
    assert bench.get("complete") is None
    assert bench.keep()

    after_restart = workbench.Workbench(path)
    after_restart.load()
    assert [(work.id, work.state) for work in after_restart.all()] == [
        ("reading", "stopped"), ("held", "held"), ("editing", "stopped"),
    ]


def test_layer_progress_has_its_own_number_and_old_streams_are_recovered(tmp_path):
    from core.understanding.workbench import Workbench

    path = tmp_path / "workbench.json"
    path.write_text(json.dumps({"works": [{
        "id": "layers", "title": "Layered build", "state": "done", "began": 1.0, "ended": 3.0, "n": 2,
        "happened": [
            {"what": "layer", "n": 1, "of": 3},
            {"what": "step", "title": "verify", "n": 101},
            {"what": "layer", "n": 2, "of": 3},
        ],
    }]}), encoding="utf-8")
    bench = Workbench(path)
    bench.load()
    work = bench.get("layers")
    assert [row["n"] for row in work.seen()["happened"]] == [100, 101, 102]
    assert work.seen(after=101)["happened"] == [{"what": "layer", "n": 102, "part": 2, "of": 3}]

    work = bench.begin("layers", "Layered build")
    assert work.happened("layer", part=3, of=3)["n"] == 104
    assert [row["part"] for row in work.seen()["happened"] if row["what"] == "layer"] == [1, 2, 3]


def test_only_what_is_new_of_what_she_writes_is_sent():
    from core.brain.llm.what_is_being_written import forget, more_of, pass_on, watch_for, watched

    job: dict = {}
    sent = [more_of(text, job) for text in ("const", "const x", "const x = 1", "again")]
    assert sent == [{"written": "const", "written_at": 0}, {"written": " x", "written_at": 5}, {"written": " = 1", "written_at": 7}, {"written": "again", "written_at": 0}]
    got, read = [], []

    def seen(text, tokens):
        got.append(text)

    seen.reading = lambda done, of: read.append((done, of))
    with watched(seen):
        watch_for("r1")
        pass_on({"id": "r1", "phase": "prefill", "prompt_tokens_processed": 5, "prompt_tokens_total": 9})
        for message in sent:
            pass_on({"id": "r1", **message})
    forget("r1")
    assert got == ["const", "const x", "const x = 1", "again"] and read == [(5, 9)]


# ── a change that gives the state another shape ──────────────────────

def test_a_state_of_another_shape_is_told_by_its_names_and_what_they_hold():
    was = {"items": [{"name": "rye", "who": "Ana", "cost": 3}], "open": False, "by": {"Ana": 1}}
    now = {"items": [{"name": "rye", "who": ["Ana"], "cost": 3}], "open": False, "by": {"Ana": 1}, "note": ""}
    a, b = maker.shape_of(was), maker.shape_of(now)
    assert {n for n in a if a[n] != b.get(n)} == {"who"} and maker.shape_of({"a": [1, "x"]})["a"] == ("list",)


def test_tests_of_the_state_as_it_was_are_written_again_to_the_state_as_it_is(tmp_path):
    """LIVE 24 November 2026: an expense came to be for several people, and every test of the app set one that was for one."""
    made = maker._Maker("x", ask=None, write=None, work=Work("w", "x"), folder=tmp_path, browser=None)
    state = {"expenses": [{"id": 1, "payer": "Ana", "for": "Ben", "cents": 300}], "people": ["Ana"]}
    before = _design(kind="app", state=state, rules=[Rule(says="An expense is for somebody"), Rule(says="People can be added"), Rule(says="It adds up")])
    made.design = before.model_copy(deep=True)
    made.design.state = {"expenses": [{"id": 1, "payer": "Ana", "for": ["Ben"], "cents": 300}], "people": ["Ana"]}
    made.parts.tests = ('test("An expense is for somebody", t => { t.s.expenses = [{ id: 1, payer: "Ana", for: "Ben", cents: 300 }]; t.expect(t.sees("Ben")); });\n\n'
                        'test("People can be added", t => { t.type("Name", "Cy"); t.click("Add"); t.expect(t.s.people.includes("Cy")); });\n\n'
                        'test("It adds up, tested again", t => { t.s = { expenses: [{ "for": "Ana", cents: 1 }] }; t.expect(t.sees("1")); });')
    assert made.tests_of_another_shape(before) == ["An expense is for somebody", "It adds up"]
    assert [name for name, _text in maker.each_test_in(made.parts.tests)[1]] == ["People can be added"]
    assert made.tests_of_another_shape(made.design) == [] and made.tests_of_another_shape(None) == []


def test_a_label_the_design_has_not_is_the_tests_own_and_one_it_has_is_looked_for(tmp_path):
    design = _design(name="Shelf", kind="app", state=SHELF_STATE, controls=[Control(input="Title", does="what it is called"), Control(input="Add", does="puts it in"), Control(input="Drop", does="takes it out")])
    tests = '''test("a", t => { t.type("Title", "Emma"); t.click("Add"); t.click("Drop Emma"); t.expect(t.s.books.length === 0); });
test("b", t => { t.type("Heading", "Emma"); });
test("c", t => { t.click("Drop"); });
test("d", t => { t.s = { books: [{ id: 1, title: "Emma", who: "Ana" }] }; t.click("Drop Emma"); t.click("Drop"); });'''
    trial = _tried(page_of(design, SHELF, tests=tests), tmp_path)
    got = {r.name: r for r in trial.rules}
    assert got["a"].ok and got["b"].the_test and "the design has none of that name" in got["b"].why and not got["d"].the_test
    # The shelf begins with nothing on it to drop, and its design's example has a book: that test is written to the example.
    assert got["c"].the_test and "written to the example" in got["c"].why
    assert "the controls it was designed with are there" in {r.name for r in trial.passing()}
    design.controls.append(Control(input="Lend to", does="lends it"))
    trial = _tried(page_of(design, SHELF, tests=""), tmp_path)
    (gone,) = [r for r in trial.failing() if r.name == "the controls it was designed with are there"]
    assert "“Lend to”" in gone.why


def test_a_change_that_is_in_the_design_already_is_gone_on_with(tmp_path):
    """LIVE 25 November 2026 a program being changed was designed again, and its tests written again, at every try."""
    from core.understanding.carriers.building import _taken_in

    (tmp_path / "program.json").write_text(json.dumps({"asked": "Make a ledger.\nLet an expense be for  several of us."}), encoding="utf-8")
    assert _taken_in(tmp_path, "Let an expense be for several\nof us.") and not _taken_in(tmp_path, "And export it.") and not _taken_in(tmp_path / "none", "x")
    import inspect

    from core.understanding.carriers import building

    for carrier in (building.build, building.change):
        source = inspect.getsource(carrier)
        assert "_taken_in" in source and "maker.mend(" in source


def test_what_runs_is_not_put_out_by_a_change_that_does_not(tmp_path, monkeypatch):
    """A change is kept as it goes, so that it can be gone on with; what is opened meanwhile is what ran before it."""
    from core.making.trying import Result, Trial

    made = maker._Maker("a clock", ask=None, write=None, work=Work("w", "a clock"), folder=tmp_path, browser=None)
    made.design = _design()
    made.parts = maker.Parts(functions={"initial": "initial() { return { t: 0 }; }"})
    monkeypatch.setattr(made, "page", lambda: "<p>it runs</p>")
    made.trial = Trial(generic=[Result("it begins", True)], rules=[Result("It counts", False, "no")])
    path = asyncio.run(made.kept())
    assert path.read_text(encoding="utf-8") == "<p>it runs</p>", "a rule that fails is no reason not to open it"
    monkeypatch.setattr(made, "page", lambda: "<p>it does not</p>")
    made.parts.functions["initial"] = "initial() { return nothing; }"
    made.trial = Trial(generic=[Result("it begins", False, "nothing is not defined")], rules=[])
    assert asyncio.run(made.kept()).read_text(encoding="utf-8") == "<p>it runs</p>"
    kept = json.loads((tmp_path / "program.json").read_text(encoding="utf-8"))
    assert "nothing" in kept["parts"]["functions"]["initial"], "and what it has come to is gone on with"
    made.trial = Trial(generic=[Result("it begins", True)])
    assert "does not" in asyncio.run(made.kept()).read_text(encoding="utf-8")


async def test_cancellation_finishes_the_first_program_checkpoint(tmp_path, monkeypatch):
    from threading import Event

    from core.rebuilding import her_build_writes

    admitted, finish = Event(), Event()
    original = her_build_writes.governed
    notified = []

    def writes(action, path, *args):
        if action == "write_text" and path.name == "index.html":
            admitted.set()
            assert finish.wait(10.0)
        return original(action, path, *args)

    monkeypatch.setattr(her_build_writes, "governed", writes)
    made = maker._Maker("a clock", ask=None, write=None, work=Work("w", "a clock"), folder=tmp_path, browser=None)
    made.design = _design()
    made.when_kept = notified.append
    monkeypatch.setattr(made, "page", lambda: "<p>A clock</p>")
    checkpoint = asyncio.create_task(made.kept(under=tmp_path))
    assert await asyncio.to_thread(admitted.wait, 3.0)
    checkpoint.cancel()
    await asyncio.sleep(0)
    assert not checkpoint.done() and not notified
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await checkpoint
    assert notified == [made.folder / "index.html"]
    assert notified[0].read_text(encoding="utf-8") == "<p>A clock</p>"
    assert maker.parts_of(made.folder)[2] == "a clock"


def _said_by(work: Work) -> list[str]:
    return [row["words"] for row in work.seen()["happened"] if row.get("what") == "says"]


def _a_clock(tmp_path, monkeypatch):
    made = maker._Maker("a clock", ask=None, write=None, work=Work("w", "a clock"), folder=tmp_path, browser=None)
    made.design = _design()
    monkeypatch.setattr(made, "page", lambda: "<p>it runs</p>")
    return made


BEST = {"initial": "initial() { return { t: 0 }; }"}
WORSE = {"initial": "initial() { return { t: 1 }; }"}


def test_a_work_that_ends_worse_than_it_was_is_put_back_as_it_was_at_its_best(tmp_path, monkeypatch):
    """LIVE 28 November 2026 a vocabulary trainer that held 48 of its 50 checks was asked to be finished; the code for the new
    rules was kept a layer at a time, and the work was stopped with 34 of its 59 checks holding, which is how it was left."""
    from core.making.trying import Result, Trial

    made = _a_clock(tmp_path, monkeypatch)
    made.parts = maker.Parts(functions=dict(BEST), tests="the tests")
    made.trial = Trial(generic=[Result("it begins", True)], rules=[Result("It counts", True), Result("It stops", False, "no")])
    asyncio.run(made.kept())
    made.parts = maker.Parts(functions=dict(WORSE), tests="the tests")
    made.trial = Trial(generic=[Result("it begins", True)], rules=[Result("It counts", False, "no"), Result("It stops", False, "no")])
    asyncio.run(made.kept())

    assert asyncio.run(made.put_back_its_best()) is True
    assert made.parts.functions == BEST and [r.ok for r in made.trial.rules] == [True, False]
    assert json.loads((tmp_path / "program.json").read_text(encoding="utf-8"))["parts"]["functions"] == BEST
    assert _said_by(made.work)[-1] == "Put back as it was at its best: 2 of its 3 checks hold that way, where 1 did."
    assert asyncio.run(made.put_back_its_best()) is False, "a program at its best is left as it is"


def test_its_best_by_other_tests_is_tried_by_the_tests_it_has_now_before_it_is_put_back(tmp_path, monkeypatch):
    """What was written before a rule was asked for does not have that rule, and may still be the better program to leave."""
    from core.making.trying import Result, Trial

    made = _a_clock(tmp_path, monkeypatch)
    made.parts = maker.Parts(functions=dict(BEST), tests="the tests before")
    made.trial = Trial(generic=[Result("it begins", True)], rules=[Result("It counts", True)])
    asyncio.run(made.kept())
    made.parts = maker.Parts(functions=dict(WORSE), tests="the tests now")
    made.trial = Trial(generic=[Result("it begins", False, "t is not defined")],
                       rules=[Result("It counts", False, "no"), Result("It chimes", False, "no")])
    asyncio.run(made.kept())
    tried: list[tuple[dict, str]] = []

    async def trying(parts, what="Trying it", *, quiet=False):
        tried.append((dict(parts.functions), parts.tests))
        return Trial(generic=[Result("it begins", True)], rules=[Result("It counts", True), Result("It chimes", False, "no")])

    monkeypatch.setattr(made, "tried", trying)
    assert asyncio.run(made.put_back_its_best()) is True
    assert tried == [(BEST, "the tests now")]
    assert made.parts.functions == BEST and made.parts.tests == "the tests now", "the tests it has now stay"


def test_a_work_told_to_stop_is_left_at_its_best(tmp_path, monkeypatch):
    from core.making.trying import Result, Trial

    made = _a_clock(tmp_path, monkeypatch)

    async def first():
        made.parts = maker.Parts(functions=dict(BEST), tests="the tests")
        made.trial = Trial(generic=[Result("it begins", True)], rules=[Result("It counts", True)])
        await made.kept()
        made.parts = maker.Parts(functions=dict(WORSE), tests="the tests")
        made.trial = Trial(generic=[Result("it begins", True)], rules=[Result("It counts", False, "no")])
        await made.kept()
        made.work.stop()
        raise PutDown("it was stopped")

    with pytest.raises(PutDown):
        asyncio.run(maker._run(made, first))
    assert json.loads((tmp_path / "program.json").read_text(encoding="utf-8"))["parts"]["functions"] == BEST


def test_what_mending_a_part_at_a_time_does_not_reach_is_written_whole_again_and_kept_where_less_fails(tmp_path):
    """LIVE 28 November 2026 a dinner planner's form showed only once Save had been pressed, and no mend of a part of it reached
    that: it was done with what it was asked for still failing."""
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "rye"}]})
    gated = APP.replace("ui.row(ui.input(", "s.saved && ui.row(ui.input(").replace('if (e.type === "do" && e.name === "remove")',
                                                                                  'if (e.type === "do" && e.name === "save") s.saved = true;\n    if (e.type === "do" && e.name === "remove")')
    tests = 'test("adding shows it", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.sees("Remove rye"), "no rye"); });'
    rules = "It was hidden behind saving.\n```js\n" + APP[: APP.index("  view(s, ui)")] + "})\n```"
    looks = "As a column.\n```js\n({" + APP[APP.index("  view(s, ui)"):].rstrip()[:-2] + "})\n```"

    def run(written):
        async def go(browser):
            from core.making.maker import Parts, _Maker
            from core.making.code_parts import patched

            asked = list(written)

            async def write(prompt, n, **_how):
                return asked.pop(0)

            made = _Maker("Loaves to keep", ask=None, write=write, work=Work("w", "loaves"), folder=tmp_path, browser=browser)
            made.design, made.parts = design, Parts(functions=patched({}, gated)[0], tests=tests)

            async def kept():
                return tmp_path / "index.html"

            made.kept = kept
            made.trial = await made.tried()
            before = len(made.trial.failing())
            return before, await made._written_whole_again(), made
        return _in_a_browser(go)

    before, kept, made = run([rules, looks])
    assert before > 0 and kept and made.trial.failing() == [] and "s.saved && ui.row" not in made.parts.code()
    worse = "Worse.\n```js\n({ update(s, e) { s.nothing.there; } })\n```"
    before, kept, made = run([worse, looks.replace("ui.title(\"Loaves\")", "ui.title(\"Loaves\"), s.nothing.there")])
    assert not kept and "s.saved && ui.row" in made.parts.code(), "what leaves more failing is not kept"


def test_a_button_says_what_it_does_and_not_the_name_of_what_it_sends(tmp_path):
    """LIVE 28 November 2026 a vocabulary trainer's button said "addWord"."""
    design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": [{"name": "rye"}]})
    coded = APP.replace('ui.button("Add", "add")', 'ui.button("addLoaf", "addLoaf")').replace('e.name === "add"', 'e.name === "addLoaf"')
    shown = next(r for r in _tried(page_of(design, coded, tests=""), tmp_path).generic if r.name == "it is shown")
    assert not shown.ok and "“addLoaf”" in shown.why
    assert next(r for r in _tried(page_of(design, APP, tests=""), tmp_path).generic if r.name == "it is shown").ok


def test_whether_a_test_or_the_program_is_wrong_is_read_with_the_program_in_front_of_her(tmp_path):
    """LIVE 28 November 2026 a test took the field an answer is typed in for the answer, and asked which was wrong with only the
    test and the rule in front of her, her model laid it on the program."""
    from core.making.trying import Result

    givens = []

    async def write(prompt, n, *, given="", **_how):
        givens.append(given)
        return "It is the program."

    made = maker._Maker("Loaves", ask=None, write=write, work=Work("w", "loaves"), folder=tmp_path, browser=None)
    made.design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": []})
    made.parts.functions = {"initial": 'initial() { return { name: "", items: [] }; }'}
    made.parts.tests = 'test("adding shows it", t => { t.type("Loaf", t.s.name); t.click("Add"); t.expect(t.s.items.length === 1); });'
    asyncio.run(made._tests_read_again([Result("adding shows it", False, "it was not added; what the test did: put “” in “Loaf”, pressed “Add”", the_test=True)]))
    assert givens and 'initial() { return { name: "", items: [] }; }' in givens[0] and givens[0].startswith(made._given())


def test_what_is_written_is_written_with_the_tests_it_is_to_pass_in_front_of_her(tmp_path):
    """Measured 28 November 2026 over three makings: nine tenths of their time went to mending, much of it code written with
    names its tests did not use. The tests were written first and never shown to what wrote the code."""
    prompts = []

    async def write(prompt, n, **_how):
        # Asked for advice by what she consults, as every model here is: what is written is the code.
        if "What contextual advice would you offer" in prompt:
            return ""
        prompts.append(prompt)
        return "As a list.\n```js\n" + APP + "\n```"

    made = maker._Maker("Loaves", ask=None, write=write, work=Work("w", "loaves"), folder=tmp_path, browser=None)
    made.design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": []},
                          rules=[Rule(says="adding shows it"), Rule(says="removing")])
    made.parts.tests = ('test("adding shows it", t => { t.type("Loaf", "rye").click("Add"); t.expect(t.sees("Remove rye")); });\n\n'
                        'test("adding shows it, tested again", t => { t.type("Loaf", "oat").click("Add"); t.expect(t.sees("oat")); });\n\n'
                        'test("removing", t => { t.click("Remove rye"); });')
    asyncio.run(made.coded(["adding shows it"]))
    assert all('t.type("Loaf", "rye")' in p and 't.type("Loaf", "oat")' in p and 't.click("Remove rye")' not in p for p in prompts), \
        "the rules and how it looks are both written with the tests of what is built, and only those"
    prompts.clear()
    asyncio.run(made.added(["removing"]))
    assert 't.click("Remove rye")' in prompts[0]


def test_a_test_read_as_right_against_the_program_as_it_is_is_not_read_again(tmp_path):
    from core.making.trying import Result

    asked = []

    async def write(prompt, n, **_how):
        asked.append(prompt)
        return "It is the program."

    made = maker._Maker("Loaves", ask=None, write=write, work=Work("w", "loaves"), folder=tmp_path, browser=None)
    made.design = _design(name="Loaves", kind="app", controls=[], state={"name": "", "items": []})
    made.parts.functions = {"initial": 'initial() { return { name: "", items: [] }; }'}
    made.parts.tests = 'test("adding shows it", t => { t.click("Add"); t.expect(t.s.items.length === 1); });'
    failing = [Result("adding shows it", False, "not added", the_test=True)]
    asyncio.run(made._tests_read_again(failing))
    asyncio.run(made._tests_read_again(failing))
    assert len(asked) == 1
    made.parts.functions["initial"] = 'initial() { return { name: "x", items: [] }; }'
    asyncio.run(made._tests_read_again(failing))
    assert len(asked) == 2, "read again once the program has changed"


def test_what_its_own_tests_type_into_a_field_is_what_the_checks_of_any_program_fill_it_with():
    """LIVE 28 November 2026 a run tracker's time field was filled with its placeholder, "MM:SS or H:MM:SS", and with names, and
    "it can be filled from how it opens" failed for want of a time it could read; its tests typed "30:00"."""
    from core.making.trying import typed_in

    tests = ('test("a run is saved", t => { t.type("Time", "30:00").type(\'Distance\', "5.0"); t.type("Time", `1:30:00`); '
             't.type("Time", "30:00"); t.type(label, "x"); t.click("Save"); });')
    assert typed_in(tests) == {"time": ["30:00", "1:30:00"], "distance": ["5.0"]}
    assert typed_in("") == {}


def test_a_mend_is_written_with_where_she_found_the_fault_and_what_was_tried_and_not_kept(tmp_path):
    """LIVE 29 November 2026 she read a run tracker's failing check as "the `pluralizeRuns` function contains a syntax error
    (`toast <= 0`) that crashes the view", and the next mend was written without it."""
    from core.making.trying import Result, Trial

    asked = []

    async def write(prompt, n, **_how):
        asked.append(prompt)
        return "I change nothing."

    made = maker._Maker("runs", ask=None, write=write, work=Work("w", "runs"), folder=tmp_path, browser=None)
    made.design = _design(kind="app")
    made.parts = maker.Parts(functions={"view": "view(s, ui) { return ui.text('x'); }"}, tests='test("Runs show", t => { t.expect(t.sees("Runs")); });')
    failing = [Result("Runs show", False, "Runs label should be visible")]
    made.trial = Trial(rules=failing)
    made._diagnosed["Runs show"] = "It is the program: pluralizeRuns reads toast, which is null, and the view crashes."
    made._tried_for["Runs show"] = ["Labelled each figure (not kept: 4 failed before it and 3 after)"]
    asyncio.run(made._a_mend(failing, warm=0.0))
    assert "What you read the fault to be before, a view that nothing has checked:\n- Runs show: It is the program: pluralizeRuns reads toast" in asked[0]
    assert "Tried for these already, and not kept:\n- Runs show: Labelled each figure (not kept: 4 failed before it and 3 after)" in asked[0]


_FALLS = 'update(s, e) { s.y += 1; s.on = s.y + s.h / 2 >= s.top && s.planks.length > 0; }'
_STANDS = 'update(s, e) { s.y += 1; s.on = s.y + s.h >= s.top && s.planks.length > 0; }'
_ON_THE_FENCE = ('test("it runs along the fence", t => { t.s.y = 300; t.tick(1); t.expect(t.s.on); });\n\n'
                 'test("it runs along the fence, tested again", t => { t.s.y = 300; t.tick(0.1); t.expect(t.s.on); });\n\n'
                 'test("it falls in a gap", t => { t.s.gap = true; t.tick(1); t.expect(!t.s.on); });')
_THE_GAP_RIGHT = 'test("it falls in a gap", t => { t.s.gap = true; t.s.planks = []; t.tick(1); t.expect(!t.s.on); });'


def _on_a_fence(tmp_path, said: str):
    """A squirrel that falls from its fence everywhere, as LIVE 30 November 2026, tried as its tests would show it: the test of
    a gap holds wherever it falls, and only its corrected form holds where it stands."""
    from core.making.trying import Result, Trial

    asked = []

    async def ask(prompt, schema, n, *, given=""):
        asked.append(prompt)
        return None

    async def write(prompt, n, *, given="", **_how):
        asked.append(prompt)
        return said

    made = maker._Maker("a squirrel on a fence", ask=ask, write=write, work=Work("w", "fence"), folder=tmp_path, browser=None)
    made.design = _design(name="Fence Dash", state={"y": 300, "h": 32, "top": 332, "on": True, "gap": False, "planks": [1]})
    made.parts = maker.Parts({"update": _FALLS}, "", _ON_THE_FENCE, [])

    async def tried(parts=None, what="", *, quiet=False):
        parts = parts or made.parts
        stands, right = "s.h >= s.top" in parts.code(), "t.s.planks = []" in parts.tests
        return Trial(generic=[Result("it begins", True)],
                     rules=[Result("it runs along the fence", stands, "" if stands else "on true to false"),
                            Result("it runs along the fence, tested again", stands, "" if stands else "on true to false"),
                            Result("it falls in a gap", right or not stands, "" if right or not stands else "it stayed on")])

    async def kept():
        return tmp_path / "index.html"

    made.tried, made.kept = tried, kept
    made.trial = asyncio.run(tried())
    standing = maker.Parts({"update": _STANDS}, "", _ON_THE_FENCE, [])
    made._note_near(standing, asyncio.run(tried(standing)), "it lands by its feet")
    return made, asked


def test_a_mend_whose_broken_tests_held_only_by_the_fault_is_kept_with_them_corrected(tmp_path):
    """LIVE 30 November 2026 a squirrel landed by its middle and was set down by its top, so it fell from its fence every frame;
    the mend a search found was put by for breaking tests that had held only because it fell everywhere."""
    made, asked = _on_a_fence(tmp_path, f"It is the test: it lays a gap and leaves the plank under the squirrel.\n```js\n{_THE_GAP_RIGHT}\n```")
    assert made._near, "a mend that makes a rule hold by both its tests and breaks what held is put by, not thrown away"
    assert asyncio.run(made._what_a_mend_broke_read(made.trial.failing()))
    assert made.parts.functions["update"] == _STANDS and "t.s.planks = []" in made.parts.tests and made.trial.failing() == []
    assert any("Before:" in p and "s.h / 2" in p and "With the change, this test, which held before it, fails." in p for p in asked), \
        "the test is read with the change in front of her"
    assert "it falls in a gap" in made.corrected


def test_a_mend_is_not_kept_where_what_it_broke_is_read_as_right(tmp_path):
    made, asked = _on_a_fence(tmp_path, "It is the program: a squirrel over a gap falls.")
    assert not asyncio.run(made._what_a_mend_broke_read(made.trial.failing()))
    assert made.parts.functions["update"] == _FALLS and made.parts.tests == _ON_THE_FENCE
    assert not made._near and not asyncio.run(made._what_a_mend_broke_read(made.trial.failing())), "each is read once"


def test_a_change_that_breaks_a_check_of_any_program_is_not_put_by(tmp_path):
    from core.making.trying import Result, Trial

    was = Trial(generic=[Result("it begins", True), Result("it is drawn", True)], rules=[Result("a", False), Result("b", True)])
    assert maker._Maker._near_mend(was, Trial(generic=[Result("it begins", True), Result("it is drawn", True)],
                                              rules=[Result("a", True), Result("b", False)])) == ({"a"}, [Result("b", False)])
    assert maker._Maker._near_mend(was, Trial(generic=[Result("it begins", True), Result("it is drawn", False)],
                                              rules=[Result("a", True), Result("b", False)])) is None
    assert maker._Maker._near_mend(was, Trial(generic=was.generic, rules=[Result("a", True), Result("b", True)])) is None, \
        "one that breaks nothing is kept the plain way"




def _doubted(tmp_path, *, asks: bool, twin_holds: bool, corrected_holds: bool):
    """A test of a rule doubted on what is exact, and her model's correction of it, tried by a stand-in for the page."""
    from core.making.trying import AGAIN, Result, Trial

    async def write(prompt, n, **_how):
        return 'The test is wrong.\n```js\ntest("it counts", t => { t.expect(t.s.n === 1, "n " + t.s.n); });\n```'

    made = maker._Maker("a counter", ask=None, write=write, work=Work("w", "counter"), folder=tmp_path, browser=None)
    made.design = _design(name="Counter", kind="app", controls=[], state={"n": 0})
    made.parts.functions = {"initial": "initial() { return { n: 1 }; }"}
    made.parts.tests = ('test("it counts", t => { t.expect(t.s.count === 1, "count"); });\n\n'
                        'test("it counts, tested again", t => { t.expect(t.s.n >= 1, "n"); });')

    async def tried(parts=None, what="", *, quiet=False):
        tests = (parts or made.parts).tests
        fixed = "t.s.n === 1" in tests
        return Trial(rules=[Result("it counts", fixed and corrected_holds, "n 1", the_test=asks and not fixed),
                            Result(f"it counts{AGAIN}", twin_holds)])

    made.tried = tried
    made.trial = asyncio.run(tried())
    return made, made.trial.rules[0]


@pytest.mark.parametrize("asks, twin_holds, corrected_holds, taken", [
    (True, False, False, True),    # it asked for what there is not, and now asks for what there is, holding or not
    (False, True, True, True),     # its second test, written apart, holds, and the corrected one holds as that one does
    (False, True, False, False),   # its other test holds, and the corrected one does not
])
def test_a_corrected_test_is_taken_only_where_trying_it_bears_out_what_it_was_doubted_on(tmp_path, asks, twin_holds, corrected_holds, taken):
    made, doubted = _doubted(tmp_path, asks=asks, twin_holds=twin_holds, corrected_holds=corrected_holds)
    assert asyncio.run(made._tests_read_again([doubted])) is taken
    assert ("t.s.n === 1" in made.parts.tests) is taken and ("it counts" in made.corrected) is taken


def test_of_two_tests_of_a_rule_the_one_that_fails_where_the_other_holds_is_doubted_whichever_came_first(tmp_path):
    """LIVE 5 December 2026 a hedgehog game's first test of its rolling held, and its second, which asked for the 500 of the
    design's example, was never doubted."""
    from core.making.trying import AGAIN, Result, Trial

    made = maker._Maker("a counter", ask=None, write=None, work=Work("w", "counter"), folder=tmp_path, browser=None)
    for first, second, doubted in ((True, False, [f"it counts{AGAIN}"]), (False, True, ["it counts"]), (False, False, [])):
        made.trial = Trial(rules=[Result("it counts", first), Result(f"it counts{AGAIN}", second)])
        assert [r.name for r in made._to_be_doubted(made.trial.failing())] == doubted


@pytest.mark.parametrize("tells", [True, False])
def test_a_test_that_tells_nothing_apart_is_written_again_and_kept_only_where_it_tells_something(tmp_path, monkeypatch, tells):
    from core.making.searching import Strength
    from core.making.trying import Result, Trial

    async def write(prompt, n, **_how):
        assert "holds as well with each of 3 changes of the code it runs, 1 of which another test fails with" in prompt
        return 'Stronger.\n```js\ntest("it counts", t => { t.click("Add"); t.expect(t.s.n === 1, "n " + t.s.n); });\n```'

    made = maker._Maker("a counter", ask=None, write=write, work=Work("w", "counter"), folder=tmp_path, browser=None)
    made.design = _design(name="Counter", kind="app", controls=[], state={"n": 0})
    made.parts = maker.Parts({"initial": "initial() { return { n: 0 }; }"}, "",
                             'test("it counts", t => { t.expect(t.s.n >= 0, "n"); });\n\ntest("it starts", t => { t.expect(t.s.n === 0, "n"); });', [])

    async def tried(parts=None, what="", *, quiet=False):
        return Trial(rules=[Result("it counts", True), Result("it starts", True)])

    async def strength_of(*_a, **_k):
        return Strength(tried={"it counts": {1, 2, 3}, "it starts": {1, 2, 3}}, killed={"it counts": set(), "it starts": {2}})

    async def told(design, code, tests, name, strength, of, browser, where, seconds=30.0):
        assert 't.click("Add")' in tests and of == {2}
        return {2} if tells else set()

    async def kept():
        return tmp_path / "index.html"

    monkeypatch.setattr(maker, "how_strongly_each_test_holds", strength_of)
    monkeypatch.setattr(maker, "told_apart", told)
    made.tried, made.kept = tried, kept
    made.trial = asyncio.run(tried())
    asyncio.run(made.tests_made_to_tell())
    assert ('t.click("Add")' in made.parts.tests) is tells
    asyncio.run(made.tests_made_to_tell())



def test_completed_empty_search_is_reused_by_both_repair_paths_and_after_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace

    calls = []

    async def search(*args, **kwargs):
        calls.append(args[2])
        return searching.Found(tried=918, of=918)

    monkeypatch.setattr(maker, "search", search)
    failure = Result("it begins", False, why="initial state is missing a field")

    def scene():
        made = maker._Maker("Count entries", ask=None, write=None, work=Work("w", "entries"),
                            folder=tmp_path, browser=SimpleNamespace(version="143.0.0.0"))
        made.design = Design(name="Entries", kind="app", about="Count entries")
        made.parts.functions = {"initial": "initial() { return {}; }"}
        made.trial = maker.Trial(generic=[failure])
        return made

    async def run():
        made = scene()
        assert not await made._a_searched_mend([failure], of_any_program=True)
        assert not await made._a_searched_mend([failure])
        assert len(calls) == 1
        await made.kept()

        resumed = scene()
        _, _, resumed.came_from = maker._mending_of(tmp_path)
        assert resumed.came_from["exhausted_search"]
        assert not await resumed._a_searched_mend([failure])
        assert len(calls) == 1

        # An unchanged program under new tests must be tried again.
        resumed.parts.tests = 'test("count starts empty", t => t.expect(true));'
        assert not await resumed._a_searched_mend([failure])
        assert len(calls) == 2

    asyncio.run(run())


def test_incomplete_search_does_not_remove_the_next_repair_attempt(tmp_path, monkeypatch):
    attempts = []

    async def search(*args, **kwargs):
        attempts.append(1)
        return searching.Found(tried=917, of=918)

    monkeypatch.setattr(maker, "search", search)
    failure = Result("it begins", False, why="initial state is missing a field")
    made = maker._Maker("Count entries", ask=None, write=None, work=Work("w", "entries"),
                        folder=tmp_path, browser=None)
    made.design = Design(name="Entries", kind="app", about="Count entries")
    made.trial = maker.Trial(generic=[failure])

    async def run():
        assert not await made._a_searched_mend([failure], of_any_program=True)
        assert not await made._a_searched_mend([failure])
        assert len(attempts) == 2
        assert made._exhausted_search == ""

    asyncio.run(run())
