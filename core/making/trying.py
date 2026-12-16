"""Trying a program that was made: run without a window for whatever is pressed, tested by its rules, and measured.

A trial page holds the program, its tests and the frame that runs them, and nothing else: no network, no file but itself.
A program that never comes back is stopped and said to be that.
"""
from __future__ import annotations

import asyncio
import bisect
import json
import logging
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from core.making.code_parts import BEFORE, each_test_in, halves, literals_in, parts_in
from core.making.design import Design, that_can_be_read_on, tokens_of
from core.making.pieces import bundle, with_needs
from core.runtime.matched_progress import CheckRun
from core.runtime.page_gateway import await_browser_call, get_page_gateway, page_script

logger = logging.getLogger("Making.Trying")

__all__ = ["AGAIN", "ANOTHER_WAY", "Result", "Trial", "as_object", "by_rule", "page_of", "rule_of", "site_of", "try_page"]

_HERE = Path(__file__).resolve().parent
_TRY = page_script("() => window.__try()")
_PLAY, _RULES = page_script("() => window.__played()"), page_script("() => window.__ruled()")
#: Whether the program itself could be read: a test that cannot be leaves it as it is.
_THERE = page_script("() => { const there = () => { try { return typeof PROGRAM === 'object'; } catch (e) { return false; } };"
                     " return typeof window.__try === 'function' && (there() || (!document.getElementById('program') && document.body.innerText.length > 0)); }")
#: How the name of a test ends that works out what a function gives another way: what it tests needs nothing to happen.
ANOTHER_WAY = ", worked out another way"
#: How the name of a second test of a rule ends, written apart from the first.
AGAIN = ", tested again"
#: How long a trial may take before it is taken to be one that does not end.
TRIAL_S = 120.0


@dataclass
class Result:
    name: str
    ok: bool
    why: str = ""
    #: Whether it failed because the program broke, and not because something was not as expected.
    broke: bool = False
    #: Whether it was the test that asked for what there is not.
    the_test: bool = False
    #: How many of the things it does it had done when it failed.
    got: int = 0
    #: For a test of a rule, which of the program's own functions it ran.
    ran: tuple[str, ...] = ()
    #: What a test that failed looked for and found shown nowhere, and what of the state it reads that stayed as it was from
    #: where the test began it to its end, as it writes them.
    unseen: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()
    #: The program's own functions where what it looked for is written, or what it reads is set, and nothing ran.
    untried: tuple[str, ...] = ()
    #: For a test of a rule that failed, what each of the program's own functions was given and gave as it ran: the first
    #: two calls of each and its last, as a person debugging it would print them.
    trace: tuple[str, ...] = ()
    measured: bool = True

    @property
    def verdict(self) -> bool | None:
        return self.ok if self.measured and not self.the_test else None

    def evidence(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.verdict is True, "why": self.why,
                **({"measured": False} if self.verdict is None else {})}


#: What nothing runs without.
CANNOT_DO_WITHOUT = frozenset({"it can be read", "it has its functions", "it can be tried", "it comes to an end", "it begins", "it is drawn",
                               "it is shown", "it builds"})


@dataclass
class Trial:
    generic: list[Result] = field(default_factory=list)
    rules: list[Result] = field(default_factory=list)
    #: Tests that hold on the program with every event ignored: they test nothing that happens in it.
    hollow: list[str] = field(default_factory=list)
    #: What of it never ran while it was played or used, as it is written, with the function it stands in.
    never_ran: list[str] = field(default_factory=list)
    observed_run: CheckRun | None = None

    def generic_verdict(self) -> bool | None:
        """Decide whether the measured checks establish that the program holds."""
        verdicts = {result.verdict for result in self.generic}
        if False in verdicts:
            return False
        return True if verdicts == {True} else None

    def failing(self) -> list[Result]:
        return [r for r in [*self.generic, *self.rules] if not r.ok]

    def passing(self) -> list[Result]:
        return [r for r in [*self.generic, *self.rules] if r.ok]

    def breaks(self) -> list[Result]:
        """What it fails that nothing runs without."""
        return [r for r in self.generic if not r.ok and r.name in CANNOT_DO_WITHOUT]


def rule_of(name: str) -> str:
    """The rule a test is of."""
    return name.removesuffix(AGAIN)


def by_rule(results: list[Result]) -> list[Result]:
    """What tests showed, rule by rule: a rule that is tested twice holds where both do."""
    out: dict[str, Result] = {}
    for result in results:
        rule = rule_of(result.name)
        verdict = result.verdict
        previous = out.get(rule)
        if (previous is None or verdict is False and previous.verdict is not False
                or verdict is None and previous.verdict is True):
            out[rule] = replace(result, name=rule)
    return list(out.values())


def as_object(code: str) -> str:
    """Some code that gives a program's functions, as an expression that is the object of them: however it was written."""
    parts = parts_in(code)
    if any(not name.startswith(BEFORE) for name in parts):
        before, body = halves(parts)
        return f"(() => {{ {before}\nreturn {body}; }})()"
    code = re.sub(r"^export\s+default\s+", "", code.strip()).rstrip(";").strip()
    if parts:
        return f"(() => {{ {code}\nreturn {list(parts)[-1].removeprefix(BEFORE)}; }})()"
    return f"(() => {{ return ({code or '{}'}); }})()"


#: What a test says is not seen.
_NOT_SEEN = re.compile(r"!\s*(\w+)\.sees\(")
#: What a test asks of the trial as if it were a function, which it has as a value: t.over() for t.over. LIVE 29 November 2026
#: two of Hillside's first tests failed on "t.over is not a function", and were rewritten by her model, a minute each.
_A_VALUE_CALLED = re.compile(r"\b(\w+)\.(over|won|score|played|shown)\(\s*\)")


def _tests_apart(tests: str) -> list[str]:
    """Each test in a script of its own, so that one that cannot be read is one that cannot be read. What it says is not seen is
    asked as that, which takes what the test itself put in a control for what the test put there."""
    before, found = each_test_in(tests)
    return [*([before] if before.strip() else []), *(_A_VALUE_CALLED.sub(r"\1.\2", _NOT_SEEN.sub(r"\1.unseen(", text)) + ";" for _name, text in found)]


def _script(body: str) -> str:
    return "<script>" + body.replace("</script", "<\\/script") + "</script>"


#: A test typing a literal into a field by its label: t.type("Time", "30:00").
_TYPED = re.compile(r"""\.type\(\s*(["'`])((?:(?!\1).){1,80})\1\s*,\s*(["'`])((?:(?!\3).){0,200})\3\s*\)""")


#: A test working a control by its label: t.click("Add Word"), t.type("Title", ...), t.choose("Status", ...), t.enter("Search").
_WORKED_BY = re.compile(r"""\.(?:click|type|choose|enter)\(\s*(["'`])((?:(?!\1).){1,80})\1""")


def labels_worked(tests: str) -> list[str]:
    """The labels a program's own tests find its controls by, in the order they first use them: what it is to show them as."""
    return list(dict.fromkeys(match.group(2).strip() for match in _WORKED_BY.finditer(str(tests or "")) if match.group(2).strip()))


def typed_in(tests: str) -> dict[str, list[str]]:
    """What a program's own tests type into each of its fields, by the field's label: what a person would put in it, as its
    tests know it. The checks of any program fill its fields with these first. LIVE 28 November 2026 a run tracker's time
    field was filled with its placeholder, "MM:SS or H:MM:SS", and with names, and the check that it can be filled from how
    it opens failed for want of a time it could read; its tests typed "30:00"."""
    out: dict[str, list[str]] = {}
    for match in _TYPED.finditer(str(tests or "")):
        label, value = match.group(2).strip().lower(), match.group(4)
        if label and value not in out.setdefault(label, []):
            out[label].append(value)
    return out


def page_of(design: Design, code: str, *, tests: str | None = None, program: str = "", before: str = "", after: str = "",
            pictures: dict[str, str] | None = None, painted: list[str] | None = None) -> str:
    """The program as one page, with its pictures in it; with ``tests``, the page that tries it. ``program`` is the program
    where it is an expression already; ``before`` and ``after`` are scripts that stand before it and at the end. ``painted``
    names the pictures there are of it, for the page that tries it: those designed for it until they are painted."""
    head = ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, "
            "initial-scale=1\"><meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; script-src 'unsafe-inline'; "
            f"style-src 'unsafe-inline'; img-src data: blob:; media-src data: blob:\"><title>{design.name}</title>")
    style = (_HERE / "frame.css").read_text(encoding="utf-8")
    frame = (_HERE / "frame.js").read_text(encoding="utf-8")
    tokens = tokens_of(design.look)
    facts = {"name": design.name, "kind": design.kind, "about": design.about,
             "look": {"accent": tokens.get("--accent") or that_can_be_read_on(design.look.accent), "own": "--ground" in tokens},
             "controls": [c.model_dump() for c in design.controls], "ticks": bool(design.moves_by_itself), "used": design.used,
             **({"pictures": pictures} if pictures else {}), **({"designed": design.state} if tests is not None else {}),
             **({"typed": typed} if tests is not None and (typed := typed_in(tests)) else {}),
             **({"painted": list(painted)} if tests is not None and painted is not None else {})}
    # Its own look, set over the frame's and over the system's light and dark alike: a ground it chose is its ground.
    if tokens:
        style += ":root:root { " + " ".join(f"{name}: {value};" for name, value in tokens.items()) + " }"
    if pictures and "icon" in pictures:
        head += f'<link rel="icon" href="{pictures["icon"]}">'
    bundled = bundle(design.pieces)
    parts = [_script(frame), _script(bundled)]
    # What stands beside the program can be called as its own, too: this.between(...) is between(...).
    stood_beside = ["rnd", "between", "int", "pick", "shuffle", "play", "ui", "W", "H", *with_needs(design.pieces)]
    beside = ", ".join(stood_beside)
    # Which of what it is called by are the frame's and its pieces', not written in it.
    facts["beside"] = stood_beside
    # What its pieces call of the program they are given (records calls program.noted for a row's badges): reached where it
    # is written, though nothing written in it calls it.
    facts["called_by_its_pieces"] = sorted(set(re.findall(r"\bprogram\s*\.\s*([A-Za-z_$][\w$]*)", bundled)))
    if before:
        parts.append(_script(before))
    parts.append(_script(_program(beside, facts, code, program)))
    if tests is None:
        parts.append(_script("Frame.open(PROGRAM);"))
    else:
        if design.tried_on:
            # Tried on the day its tests were written to, whatever day it is (Design.tried_on), before anything of it reads the clock.
            parts.insert(0, _script(_ON_ITS_DAY.replace("%DAY%", design.tried_on)))
        parts.append(_script("window.TESTS = []; function test(name, body) { window.TESTS.push([name, body]); }"))
        parts += [_script(text) for text in _tests_apart(tests)]
        parts.append(_script("window.__missing = () => ['initial', 'update', PROGRAM.kind === 'app' ? 'view' : 'draw'].filter((k) => typeof PROGRAM[k] !== 'function');"
                             " window.__played = () => { const missing = window.__missing(); return { missing, generic: missing.length ? [] : Frame.tried(PROGRAM, null, false).generic }; };"
                             " window.__ruled = () => ({ hollow: Frame.tried(PROGRAM, window.TESTS, true).rules, rules: Frame.tried(PROGRAM, window.TESTS, false).rules });"
                             " window.__try = () => { const played = window.__played(); return played.missing.length ? played : { ...played, ...window.__ruled() }; };"))
    if after:
        parts.append(_script(after))
    return f"{head}<style>{style}</style></head><body><div id=\"program\"></div>{''.join(parts)}</body></html>"


#: The clock of a page that tries a program: noon on its day, a thousandth of a second on each time it is read, so that what is
#: numbered by the time it was made is numbered apart.
_ON_ITS_DAY = """(() => { const Real = Date, [y, m, d] = "%DAY%".split("-").map(Number); let at = new Real(y, m - 1, d, 12).getTime(); const now = () => at++;
  function OnItsDay(...a) { if (!new.target) return new Real(now()).toString(); return new Real(...(a.length ? a : [now()])); }
  OnItsDay.prototype = Real.prototype; OnItsDay.now = now; OnItsDay.UTC = Real.UTC; OnItsDay.parse = Real.parse; window.Date = OnItsDay; })();"""


def _program(beside: str, facts: dict[str, Any], code: str, program: str = "") -> str:
    return f"const PROGRAM = Object.assign({{ {beside} }}, {json.dumps(facts)}, {program or as_object(code)});"


def _result(row: dict[str, Any]) -> Result:
    return Result(str(row["name"]), bool(row["ok"]), str(row.get("why") or ""), bool(row.get("broke")), bool(row.get("theTest")), int(row.get("got") or 0),
                  tuple(str(name) for name in row.get("ran") or ()), tuple(str(text) for text in row.get("unseen") or ()),
                  tuple(str(path) for path in row.get("reads") or ()), trace=_traced(row.get("trace") or ()))


#: How many of the program's functions a test's trace tells of, and in how many letters each.
_TRACED, _TRACE_LETTERS = 12, 400


def _traced(rows: Any) -> tuple[str, ...]:
    """What the frame kept of each function a failing test ran, a line each: its calls, and how many more there were."""
    out = []
    for row in list(rows)[:_TRACED]:
        calls, n, same = [str(c) for c in row.get("calls") or ()], int(row.get("n") or 0), int(row.get("same") or 0)
        more = n - len(calls)
        line = ("; ".join(calls) + (f"; and {more} other call{'s' if more > 1 else ''} before the last" if more > 0 else "")
                + (f"; and the same {same} more time{'s' if same > 1 else ''}" if same else ""))
        out.append(line if len(line) <= _TRACE_LETTERS else line[:_TRACE_LETTERS - 1] + "…")
    return tuple(out)


async def _watched(context: Any, page: Any) -> Any:
    """A watch on which parts of the page's programs run, kept by the browser itself; None where it keeps none."""
    try:
        watch = await context.new_cdp_session(page)
        await watch.send("Profiler.enable")
        await watch.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": True})
        return watch
    except Exception as exc:  # noqa: BLE001 - a browser that keeps no such watch is one the program is tried in without it
        logger.info("What of a program runs is not watched here: %s", exc)
        return None


async def _gone_through(page: Any, watch: Any, *, played: bool) -> dict[str, Any]:
    """The program played or used, what of it ran in that, and then its tests; one that is not played, its checks and tests.
    ``counts`` is what of it ran, by the browser's own count, once for each part of trying it: the counts start again each
    time they are read."""
    if not played:
        got = dict(await get_page_gateway().read(page, _TRY, source="making.trying"))
        return {**got, "counts": [await _ran(watch)]}
    was = dict(await get_page_gateway().read(page, _PLAY, source="making.trying"))
    if was.get("missing"):
        return was
    ran = await _ran(watch)
    rules = dict(await get_page_gateway().read(page, _RULES, source="making.trying"))
    return {**was, **rules, "ran": ran, "counts": [ran, await _ran(watch)]}


async def _ran(watch: Any) -> list[dict[str, Any]]:
    """What of the page's programs ran since the watch was last read, by the browser's own count; nothing where it is not
    watched."""
    if watch is None:
        return []
    try:
        return (await watch.send("Profiler.takePreciseCoverage")).get("result") or []
    except Exception as exc:  # noqa: BLE001 - a watch that cannot be read says nothing of what ran
        logger.info("What of a program ran could not be read: %s", exc)
        return []


#: What something that bears on what happens does: it sets something, or makes a sound, or ends.
_BEARS = re.compile(r"[\w$\])]\s*(?:\+\+|--|[-+*/%|&]?=(?![=>]))|\.(?:push|splice|pop|shift|unshift)\(|\bplay\(")


def _never_ran(ran: list[dict[str, Any]], html: str, *, most: int = 8) -> list[str]:
    """What never ran of the program, from the browser's own count of each block of it."""
    found = re.search(r"<script>(const PROGRAM = [\s\S]*?)</script>", html)
    if found is None:
        return []
    # The browser counts in UTF-16 units.
    body = found.group(1).encode("utf-16-le")
    said = lambda a, b: body[2 * a: 2 * b].decode("utf-16-le", "replace")  # noqa: E731
    script = next((s for s in ran if s.get("functions") and s["functions"][0]["ranges"][0]["endOffset"] * 2 == len(body)), None)
    if script is None:
        return []
    rows: list[tuple[int, str]] = []
    for function in script["functions"][1:]:
        name, whole = function.get("functionName") or "", function["ranges"][0]
        if not name or name == "PROGRAM":
            continue
        if whole["count"] == 0:
            text = said(whole["startOffset"], whole["endOffset"])
            if _BEARS.search(text):
                rows.append((0, f"{name}(...) was never called"))
            continue
        for block in function["ranges"][1:]:
            text = said(block["startOffset"], block["endOffset"])
            if block["count"] == 0 and _BEARS.search(text):
                upto = said(whole["startOffset"], block["startOffset"])
                line = upto[upto.rfind("\n") + 1:].strip()
                rows.append((1, f"in {name}: " + " ".join(f"{line[-160:]} {text.strip()}".split())[:260]))
    return [text for _first, text in sorted(dict.fromkeys(rows), key=lambda row: row[0])][:most]


def _the_program_in(html: str) -> str | None:
    """The script of the page that is the program, as it stands in it."""
    found = re.search(r"<script>(const PROGRAM = [\s\S]*?)</script>", html)
    return found.group(1) if found else None


def _its_functions(counts: list[list[dict[str, Any]]], program: str) -> list[list[dict[str, Any]]] | None:
    """Of each count of what ran, the program's script's functions, each with the blocks of it counted; None where the
    first count, taken as it opened, does not have the script. A later count leaves out what did not run in it, the top of
    the script among it, and so the script is known in it by the browser's name for it. The browser counts in UTF-16 units."""
    length = len(program.encode("utf-16-le")) // 2
    first = next((s for s in counts[0] if s.get("functions") and s["functions"][0]["ranges"][0]["endOffset"] == length), None) if counts else None
    if first is None:
        return None
    return [next((s["functions"] for s in count if s.get("scriptId") == first.get("scriptId")), []) for count in counts]


def _count_at(functions: list[dict[str, Any]], at: int) -> int:
    """How many times the innermost block counted around this place ran."""
    inside = [r for f in functions for r in f["ranges"] if r["startOffset"] <= at < r["endOffset"]]
    return min(inside, key=lambda r: r["endOffset"] - r["startOffset"])["count"] if inside else 0


def _named_around(functions: list[dict[str, Any]], at: int) -> list[str]:
    """The names of the functions this place is written in, the innermost first, the program itself left out."""
    around = [f for f in functions if f.get("functionName") and f["functionName"] != "PROGRAM"
              and f["ranges"][0]["startOffset"] <= at < f["ranges"][0]["endOffset"]]
    return [f["functionName"] for f in sorted(around, key=lambda f: f["ranges"][0]["endOffset"] - f["ranges"][0]["startOffset"])]


def _where_nothing_ran(rules: list[Result], counts: list[list[dict[str, Any]]], html: str) -> list[Result]:
    """Each test of a rule that failed, told where in the program what it looked for is written, or what of the state it
    reads is set, and nothing ran while it was tried: in a function nothing calls, or in a branch nothing takes. The
    browser counts what ran, block by block, in every check and test.

    LIVE 5 December 2026 a run tracker's tests looked for the label "Runs" in its weekly cards, and it showed none. The label was
    written, in a card nothing called, and five mends over ten days took the fault for one in how a count of runs was said."""
    program = _the_program_in(html)
    failing = [r for r in rules if not r.ok and not r.the_test and (r.unseen or r.reads)]
    if program is None or not failing or not counts:
        return rules
    takes = _its_functions(counts, program)
    if takes is None:
        return rules
    units = [0]
    for c in program:
        units.append(units[-1] + (2 if ord(c) > 0xFFFF else 1))
    ran = lambda at: sum(_count_at(take, units[at]) for take in takes) > 0  # noqa: E731
    literals = [(a, program[a:b].lower()) for a, b in literals_in(program)]
    # The blocks of it that never ran, each with nothing around it that never ran either.
    never: list[tuple[int, int]] = []
    for a, b in sorted((bisect.bisect_left(units, r["startOffset"]), bisect.bisect_left(units, r["endOffset"]))
                       for f in takes[0] for r in f["ranges"]):
        if not any(x <= a and b <= y for x, y in never) and not ran(a):
            never.append((a, b))

    def place(at: int, result: Result) -> str:
        names = _named_around(takes[0], units[at])
        result.untried = tuple(dict.fromkeys([*result.untried, *names[-1:]]))
        line = program[program.rfind("\n", 0, at) + 1: (program.find("\n", at) + 1 or len(program) + 1) - 1].strip()
        return ((f"in {names[0]}" + (f", in {names[-1]}" if len(names) > 1 else "")) if names else "in it") + f", where nothing ran while it was tried: {line[:160]}"

    for result in failing:
        told = []
        for text in dict.fromkeys(result.unseen):
            at = next((a for a, said in literals if text.strip() and text.lower() in said and not ran(a)), None)
            if at is not None:
                told.append(f"“{text}” is written {place(at, result)}")
        # What of the state it reads and stayed as it was through the test, by the name the state has it under: where that is
        # set, in a state given back whole or in place, and nothing ran.
        for key in dict.fromkeys(re.match(r"[A-Za-z_$][\w$]*", path).group(0) for path in result.reads if re.match(r"[A-Za-z_$]", path)):
            sets = re.compile(rf"(?<![\w$.]){re.escape(key)}\s*:(?!:)|\.{re.escape(key)}\s*(?:[-+*/%|&]?=(?![=>])|\+\+|--|\.\s*(?:push|splice|pop|shift|unshift)\()")
            at = next((m.start() for a, b in never if (m := sets.search(program, a, b))), None)
            if at is not None:
                told.append(f"what it reads, s.{key}, is set {place(at, result)}")
        if told:
            result.why += "; " + "; ".join(dict.fromkeys(told[:3]))
    return rules


async def try_page(html: str, where: Path, browser: Any) -> Trial:
    """What trying the program in a page shows."""
    from core.rebuilding.her_build_writes import governed

    await asyncio.to_thread(governed, "write_text", where, html)
    problems: list[str] = []
    from core.making.experiment_browser import TRIAL_BROWSER_IO_S, open_trial, trial_context

    try:
        async with trial_context(browser, viewport={"width": 1180, "height": 760}) as context:
            page = await await_browser_call(context.new_page(), timeout=TRIAL_BROWSER_IO_S)
            page.on("pageerror", lambda error: problems.append(str(error)))
            watch = (await await_browser_call(_watched(context, page), timeout=TRIAL_BROWSER_IO_S)
                     if "window.__played" in html else None)
            await open_trial(browser, page, where, source="making.trying", timeout_ms=20000)
            try:
                there = not problems or await await_browser_call(
                    get_page_gateway().read(page, _THERE, source="making.trying"),
                    timeout=TRIAL_BROWSER_IO_S,
                )
            except TimeoutError:
                raise
            except Exception as exc:  # noqa: BLE001 - a page can fail while its fixtures are read
                problems.append(str(exc))
                there = False
            if not there:
                return Trial(generic=[Result("it can be read", False, "; ".join(problems)[:400])])
            try:
                got = await await_browser_call(
                    _gone_through(page, watch, played="window.__played" in html and watch is not None),
                    timeout=TRIAL_S,
                )
            except TimeoutError:
                return Trial(generic=[Result(
                    "it comes to an end", False, f"The browser returned no trial result within {TRIAL_S:.0f} seconds.",
                    measured=False,
                )])
            except Exception as exc:  # noqa: BLE001 - a page can fail while its fixtures are tried
                return Trial(generic=[Result("it can be tried", False, str(exc)[:400])])
    except TimeoutError:
        return Trial(generic=[Result("it can be tried", False, "The trial browser did not respond in time.",
                                     measured=False)])
    generic = [_result(r) for r in got.get("generic") or []]
    if got.get("missing"):
        generic.insert(0, Result("it has its functions", False, f"these are missing: {', '.join(got['missing'])}"))
    rules = _where_nothing_ran([_result(r) for r in got.get("rules") or []], got.get("counts") or [], html)
    return Trial(generic=generic, rules=rules,
                 hollow=[str(r["name"]) for r in got.get("hollow") or [] if r["ok"] and not str(r["name"]).endswith(ANOTHER_WAY)],
                 never_ran=_never_ran(got.get("ran") or [], html))


_SITE_HELP = """
window.TESTS = []; function test(name, body) { window.TESTS.push([name, body]); }
const __said = () => document.body.innerText.replace(/\\s+/g, " ").toLowerCase();
const see = (text) => { if (!__said().includes(String(text).toLowerCase())) throw new Error(`“${text}” is not on the page`); };
const one = (selector) => { const el = document.querySelector(selector); if (!el) throw new Error(`there is no ${selector}`); return el; };
const all = (selector) => [...document.querySelectorAll(selector)];
const press = (text) => { const el = all("a, button, summary, [role=button], [role=tab], label").find((e) => (e.innerText || e.getAttribute("aria-label") || "").toLowerCase().includes(String(text).toLowerCase())); if (!el) throw new Error(`there is nothing to press called “${text}”`); el.click(); return el; };
const expect = (ok, why) => { if (!ok) throw new Error(why || "what was expected is not so"); };
window.__try = () => { const run = (name, body) => { try { body(); return { name, ok: true, why: "" }; } catch (e) { return { name, ok: false, why: String((e && e.message) || e).slice(0, 300) }; } };
  const generic = [run("every link goes somewhere", () => { const lost = all("a[href^='#']").filter((a) => a.getAttribute("href").length > 1 && !document.getElementById(decodeURIComponent(a.getAttribute("href").slice(1)))).map((a) => a.getAttribute("href")); expect(!lost.length, "these lead nowhere: " + lost.slice(0, 6).join(", ")); const out = all("a[href]").filter((a) => /^https?:/.test(a.getAttribute("href"))); expect(!out.length, "links out of the page: " + out.slice(0, 4).map((a) => a.href).join(", ")); }),
    run("it has one main heading", () => { const n = all("h1").length; expect(n === 1, `there are ${n} h1 headings`); }),
    run("it is not cut off or wider than its window", () => { expect(document.documentElement.scrollWidth <= window.innerWidth + 1, `it is ${document.documentElement.scrollWidth} wide in a window of ${window.innerWidth}`); }),
    run("there is something to read", () => { expect(__said().length > 400, `it says ${__said().length} characters`); }),
    run("pictures say what they are", () => { const bare = all("img:not([alt]), svg:not([aria-hidden]):not([role]):not([aria-label])").length; expect(!bare, `${bare} pictures say nothing to somebody who cannot see them: give each role="img" and aria-label, or aria-hidden="true"`); }),
    run("nothing is filler", () => { const bad = ["lorem ipsum", "your text here", "placeholder", "example.com"].filter((w) => __said().includes(w)); expect(!bad.length, "it says: " + bad.join(", ")); })];
  return { missing: [], generic, rules: window.TESTS.map(([n, b]) => run(n, b)), hollow: [] }; };
"""


def site_of(design: Design, body: str, *, tests: str | None = None) -> str:
    """A site as one document; with ``tests``, the page that tries it."""
    body = re.sub(r"(?is)</?(?:!doctype[^>]*|html[^>]*|body[^>]*)>", "", body)
    head = re.findall(r"(?is)<head[^>]*>(.*?)</head>", body)
    body = re.sub(r"(?is)<head[^>]*>.*?</head>", "", body)
    kept = "".join(re.findall(r"(?is)<style[^>]*>.*?</style>", "".join(head)))
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:\">"
            f"<meta name=\"description\" content=\"{design.about.replace(chr(34), chr(39))}\"><title>{design.name}</title>{kept}</head><body>{body}"
            + (_script(_SITE_HELP) + "".join(_script(text) for text in _tests_apart(tests)) if tests is not None else "") + "</body></html>")
