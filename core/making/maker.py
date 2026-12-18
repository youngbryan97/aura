"""Making a program from what somebody said: designed, its tests written before it, written, tried, mended, finished.

  1. A design: what kind of program, what has to be so of it in their own words, what it remembers, how it is worked, what
     pieces it is made of. A design that leaves out something they asked for is asked for again.
  2. Tests of its rules, before any of it exists. A test that holds on a program that does nothing tests nothing, and goes.
  3. Its rules, then its looks, in code, in parts where it is large, over a frame and pieces that are there already.
  4. It is tried: run for minutes of whatever can be pressed, searched for whether it can be won, scored in and lost, held
     to its tests, measured for speed and for what it looks like. What fails is handed back with the code, and a mend is
     kept only where less fails. A test nothing can be made to pass is read again for whether it is the test that is wrong.
  5. What is so of it, and what is not, is what is told.

Every step is a step of her work (core/understanding/workbench.py): watched as it goes, and changed by a word said to it.
"""
from __future__ import annotations

import asyncio
import dataclasses
import functools
import hashlib
import json
import logging
import math
import random
import re
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import chain, islice
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from core.making import design as how
from core.making import her_own_mends as own
from core.making.code_parts import BEFORE, assembled, each_test_in, patched, python_patched
from core.making.investigating import causes, contradicting, not_run_by
from core.making.design import (
    Adds,
    Asked,
    Called,
    Control,
    Design,
    Look,
    Picture,
    Rule,
    in_proportion,
    left_out,
    with_an_icon,
    with_every_ask,
)
from core.making.kits import Kit, kit_named
from core.making.many_ways import FORCED, SORTS
from core.making.many_ways import made as made_with
from core.making.pieces import bundle, calls, catalogue, near, pieces, used_in, with_needs
from core.making.searching import (
    CHECKS_SEARCHED,
    could_be_believed,
    how_strongly_each_test_holds,
    is_believed,
    search,
    told_apart,
)
from core.making.searching_python import made_python, search_python
from core.making.tools import Case, Cases, Language, languages, lines_each_ran, try_tool
from core.making.trying import (
    AGAIN,
    ANOTHER_WAY,
    CANNOT_DO_WITHOUT,
    Result,
    Trial,
    page_of,
    rule_of,
    site_of,
    try_page,
)
from core.making.what_else_it_could_be import Change, Record
from core.making.what_has_worked import functions_like, get_kept
from core.making.what_it_is import what_it_is
from core.making.wrong_as_written import taken_by_the_places_of_another
from core.rebuilding.her_model import HerModelIsAwayError, WorkGenerationExhausted
from core.runtime.matched_progress import CheckRun, MatchedProgress
from core.runtime.errors import record_degradation
from core.understanding.carriers.finding import quoted_in
from core.understanding.workbench import PutDown, Work

logger = logging.getLogger("Making")

__all__ = ["Made", "Parts", "at_its_end", "change", "engine", "make", "parts_of"]

#: Ask for typed data: (prompt, schema, most tokens). Write: (prompt, most tokens, warmth).
Asks = Callable[[str, Any, int], Awaitable[Any]]
Writes = Callable[..., Awaitable[str]]

#: The most tokens of a design, of tests, and of what is written of a program at once.
DESIGN_TOKENS, TEST_TOKENS, CODE_TOKENS, MEND_TOKENS, A_TEST, EDITS_TOKENS = 3200, 3600, 4600, 3200, 700, 1200
#: How many rules are built at once: a program is built a layer at a time, each tested before the next.
A_LAYER = 8
#: How many of what fails are mended at once.
AT_ONCE = 5
#: Of the tests that fail in a trial, how many are shown in her work with what they ran.
TRACES_SHOWN = 5
#: How long her own mends of one state of a program are tried for, in seconds.
OWN_S = 60.0
#: How many mends in a row may gain nothing before the last of what fails is left.
GAINED_NOTHING = 2
#: How many times a mending writes the program whole again where mending it a part at a time has stopped gaining. LIVE 28
#: November 2026 a dinner planner's form showed only once Save was pressed, and no mend of a part of it reached that.
WHOLE_AGAIN = 2
#: How many places a mend changed, at most, for it to be tried a place at a time, a trial each: trying them all takes about as
#: long as her model takes to write one mend (85 seconds, MEASURED 29 November 2026 over 201 of them).
LINES_AT_A_TIME = 16
#: The check of any game that what the player does changes how it goes (frame.js).
PLAY_MATTERS = "how it is played changes how it goes"
#: The check of any program that every function in it is reached from what the window calls.
LEFT_OVER = "what is written in it is used"
#: How many rules are tested again at once, and how many of the ways a search finds are tried whole.
A_FEW_RULES, BELIEVED = 6, 6
#: How many of the changes a search found that break what held are tried whole and kept aside, and how many of those kept
#: aside are read with what they broke: half of those tried whole.
NEAR_TRIED = BELIEVED // 2
#: The way of mending that reads again what a mend broke, as what has worked keeps it.
WHAT_IT_BROKE = "what it broke read again"
#: The check of an app or a game that reads its code as written (core/making/wrong_as_written.py).
AS_WRITTEN = "each list is taken out of by its own places"
#: How long a program is used as a person uses it as it is finished, in each browser, in seconds
#: (core/rebuilding/used_as_a_person_uses_it.py). Used whole, 23 of her 25 kept programs took under 18 seconds, a flat share 34
#: to 41 and a dinner planner 60 (MEASURED 6 December 2026, in Chromium and WebKit).
USED_S = 30.0
#: The check of any program, as it is finished, that a person can use it on its page and nothing in it breaks.
IN_USE = "it can be used as a person uses it, and nothing in it breaks"
#: The check of an app or a site, as it is finished, of how it is laid out on its page.
LOOKS = "nothing in it overlaps, is cut off or is hard to read"


@dataclass
class Parts:
    """A program as it stands: its functions by name, or for a site or a tool its one text; and its tests."""

    functions: dict[str, str] = field(default_factory=dict)
    text: str = ""
    tests: str = ""
    cases: list[dict[str, Any]] = field(default_factory=list)

    def code(self) -> str:
        return self.text or assembled(self.functions)

    def copy(self) -> Parts:
        return Parts(dict(self.functions), self.text, self.tests, list(self.cases))


@dataclass
class Made:
    design: Design
    parts: Parts
    folder: Path
    path: Path
    trial: Trial
    seconds: float = 0.0
    why_not: str = ""
    #: The tests that were read again and corrected, which is told of them.
    corrected: frozenset[str] = frozenset()
    #: Whether it is as far as it goes as it is made: gone on with from where it stands, nothing came of it, nor of writing it
    #: whole again, and going on again would do what was done.
    at_its_end: bool = False
    progress: MatchedProgress | None = None
    page_checks: tuple[Result, ...] = ()

    def working(self) -> bool:
        """Whether it runs, and something it was asked for is so."""
        return (
            bool(self.trial.generic)
            and not self.trial.breaks()
            and all(r.verdict is not None for r in (*self.trial.generic, *self.page_checks))
            and (not self.trial.rules or any(r.verdict is True for r in self.trial.rules))
        )


def _first_up(text: str) -> str:
    return text[:1].upper() + text[1:]


def _prose(text: str) -> str:
    """What was said round the code."""
    said = re.sub(r"```[\s\S]*?(?:```|$)", " ", text)
    return " ".join(said.split())[:1200]


def _code(text: str) -> str:
    from core.rebuilding.her_model import _the_code_in

    return _the_code_in(text) or re.sub(r"^```[\w+-]*\n?", "", text.strip())


def _blocks(text: str) -> list[str]:
    """Each block of code in what was written, the last where it was cut off; all of it where it has no block."""
    found = [block.strip() for block in re.findall(r"```[\w+-]*\n(.*?)(?:```|$)", text, flags=re.S) if block.strip()]
    return found or [_code(text)]


class Another(BaseModel):
    function: str = Field(description="the name of one of its functions that works an answer out from what it is given")
    claims: str = Field(max_length=160, description="what has to be so of every answer it gives")
    inputs: str = Field(description="JavaScript, r => [arguments]: small arguments of the shape it takes, made by chance with r(), a number from 0 to 1")
    surely: str = Field(description="JavaScript, (...arguments) => the answer, or what the claim is about, worked out another way: by trying everything, slow and sure")
    holds: str = Field(description="JavaScript, (answer, sure, arguments) => true where the claim is so of the function's own answer")


class Settled(BaseModel):
    reading: str = Field(description="what the design means where the tests and the program part, one way for all of them, said so that each can "
                                     "be written to it: which point of a thing its place is, what is kept of a thing once it is used, in what order what happens happens")
    tests_that_read_it_so: list[bool] = Field(default_factory=list, description="for each test, in order, whether it reads the design that way")
    the_program_reads_it_so: bool = Field(description="whether the program reads the design that way")


class Anothers(BaseModel):
    checks: list[Another] = Field(default_factory=list, max_length=3)


def another_way(check: Another) -> str:
    """A check as a test: the function's answers, on many small inputs made by chance, held to what is surely so of them."""
    name = json.dumps(f"{check.claims.rstrip('.')}{ANOTHER_WAY}")
    return (f"test({name}, t => {{ const inputs = {check.inputs}, surely = {check.surely}, holds = {check.holds}; let z = 11, says_nothing = 0, probed = 0; "
            "const r = () => (z = (z * 48271) % 2147483647) / 2147483647, copy = (x) => JSON.parse(JSON.stringify(x)); "
            "Object.assign(r, { between: (a, b) => a + r() * (b - a), int: (a, b) => a + Math.floor(r() * (b - a + 1)), pick: (all) => all[Math.floor(r() * all.length)], shuffle: (all) => all.map((x) => [r(), x]).sort((a, b) => a[0] - b[0]).map((x) => x[1]) }); "
            # What it is made of going wrong is its own fault, and no fault of the function's.
            "const own = (f) => { try { return f(); } catch (e) { e.theTest = true; throw e; } }; "
            "for (let i = 0; i < 150; i++) { const args = own(() => inputs(r)), got = t.call(" + json.dumps(check.function) + ", ...copy(args)), sure = own(() => surely(...copy(args))); "
            # Where it breaks on the function's answer and breaks as well on its own sure one, it breaks on whatever it is given, and the
            # fault is the check's. LIVE 28 November 2026, "sure is not a function" was laid on a reading app's search.
            "let held; try { held = holds(got, sure, args); } catch (e) { try { holds(copy(sure), sure, args); } catch (x) { e.theTest = true; } throw e; } "
            # Held with no answer at all where the sure one is something: where the sure answer is itself nothing, holding of nothing is right.
            "if (sure !== null && sure !== undefined) { probed++; let nothing = false; try { nothing = holds(null, sure, args) === true; } catch (e) { nothing = false; } if (nothing) says_nothing++; } "
            "t.expect(held === true, `for ${JSON.stringify(args).slice(0, 220)} it gives ${JSON.stringify(got).slice(0, 220)}, and ${JSON.stringify(sure).slice(0, 120)} is what is surely so`); } "
            "if (probed >= 10 && says_nothing > (2 * probed) / 3) { const e = new Error('this holds of no answer at all, so it says nothing of one'); e.theTest = true; throw e; } });")


class _Maker:
    def __init__(self, asked: str, *, ask: Asks, write: Writes, work: Work, folder: Path, browser: Any) -> None:
        from core.making.experiment_browser import ExperimentBrowser

        self.asked, self.work, self.folder, self.browser = asked, work, folder, browser
        self.preview_only = isinstance(browser, ExperimentBrowser)
        self.confirmed_kind: str | None = None
        self.ask, self.write = _waiting_for_her_model(ask, work), _waiting_for_her_model(write, work)
        self.design: Design | None = None
        self.parts = Parts()
        self.trial = Trial()
        #: The rules built so far, a layer at a time, and what is told where the program stands each time it is kept.
        self.has: list[str] = []
        self._looked_at: set[str] = set()
        self._searched: set[tuple[str, bool]] = set()
        self._exhausted_search = ""
        #: The rules that have had a second test written of them.
        self._twice: set[str] = set()
        #: What nothing reaches and was tried taken out, which left it worse.
        self._kept_in: set[str] = set()
        # Which presses of which tests were put right to another control, and tried so: each is tried once.
        self._presses_tried: set[tuple[str, str, str]] = set()
        # The pairs of tests found to contradict, and the causes shown in her work, each found once (core/making/investigating.py).
        self._contradictions_seen: set[tuple[str, str]] = set()
        self._causes_said: set[tuple[str, ...]] = set()
        self._guessed_at: set[str] = set()
        #: The programs what the engine can work out of what they keep has been tried with, each with its tests.
        self._kit_worked_for: set[str] = set()
        # What was seen of it on its own page (how it is laid out, and using it as a person does), by the code it was of. Kept
        # out of its trials: a check that one trial has and the next has not is counted against the next (_how_wrong), and a
        # page is used for many seconds, too long to use each change on its way.
        self._in_page: dict[str, list[Result]] = {}
        self._known: set[str] = set()
        self._said_of_it = ""
        #: Of each check that fails: why she read it as the program's fault, and the mends tried for it that were not kept, with
        #: what came of each. Each mend is written with them, so that it goes where she found the fault and does not try again
        #: what was tried. LIVE 29 November 2026 she read a run tracker's failing check as "the `pluralizeRuns` function
        #: contains a syntax error (`toast <= 0`) that crashes the view", and the next mend was written without it.
        self._diagnosed: dict[str, str] = {}
        self._tried_for: dict[str, list[str]] = {}
        #: Which versions of the program each test held for and which it failed for; and the tests that were corrected.
        self._held_by: dict[str, set[str]] = {}
        self._failed_by: dict[str, set[str]] = {}
        self.corrected: set[str] = set()
        self.when_kept: Callable[[Path], None] | None = None
        #: What paints its pictures, and the painting of them, beside everything else.
        self.paints: Any = None
        #: What her sources said of it as it was designed.
        self.consulted: Any = None
        self._consulted_on: dict[str, str] = {}
        self.painting: asyncio.Task[list[str]] | None = None
        #: Her painter made ready while it is designed, ahead of its first picture.
        self.readying: asyncio.Task[None] | None = None
        #: Her eyes, where she is to look at what she made herself (core/making/her_view.py); and whether she has, this time.
        self.eyes: Any = None
        self.viewed = False
        #: What she thought of it when she last looked, and of what code: kept with it, so that she does not look again at what has
        #: not changed, and is told what she thought where it has.
        self.last_view: dict[str, Any] = {}
        #: Each test read against a program as it was, by the two of them, where it was read as right or its correction was not borne
        #: out by trying it: it is not read again against the same program.
        self._read_as_right: set[str] = set()
        #: How her model is given room to think where she is asked what she thinks, not what to write.
        self.thinking: dict[str, Any] = {}
        #: The program at its best by each set of tests it has been tried by, with the trial that showed it: put back where
        #: the work ends worse than that (put_back_its_best).
        self._best: dict[str, tuple[Parts, Trial]] = {}
        #: Where it stood when it was last left: its code, what failed of it, how many times in a row going on with it changed
        #: nothing, and the code that was last written whole again. Kept with it, so that going on with it again is not going
        #: round again (_as_far_as_it_goes).
        self.came_from: dict[str, Any] = {}
        self._rewritten = ""
        #: Whether its design has been gone back to for want of anything the player does mattering.
        self._redesigned = False
        #: Each page it has been tried as, by what is in it, and what trying it showed; and what its code as written says, by it.
        self._tried_already: dict[str, Trial] = {}
        #: What her own board player found playing each course of a game on the board kit, by the course.
        self._played_already: dict[str, list[Result]] = {}
        self._play_baselines: dict[str, CheckRun] = {}
        self._as_written: dict[str, Result] = {}
        #: Mends that made a rule that failed hold by every test of it and broke tests that held, by their code; and each read
        #: with what it broke, by its code and tests (_what_a_mend_broke_read).
        self._near: dict[str, tuple[Parts, str]] = {}
        self._near_read: set[str] = set()
        #: What her sources said of each failure they were asked about.
        self._consulted_by: dict[str, Any] = {}
        #: The ways it was written that it has been written better from, or tried to be.
        self._written_better: set[str] = set()
        #: Each version of it, with its tests, whose tests were held to changes of what they run (tests_made_to_tell).
        self._made_to_tell: set[str] = set()
        self.at_its_end = False
        #: What her mind heard when it chose which kit this is built on (core/making/which_kit.py), until what came of it is told.
        self._kit_heard: Any = None
        #: Where the kit her mind chose before it was designed could not begin it: it is made by hand (_made_at_once).
        self._kit_chosen: tuple[Kit | None, Any] | None = None
        self.began = time.monotonic()

    # ── 1. the design ────────────────────────────────────────────────

    async def designed(self, before: Design | None = None, played: str = "") -> Design | None:
        """Its design; ``before``, the design it had; ``played``, what playing it showed of that design, where that is why it is
        designed again."""
        self.work.step("Deciding what it is and what has to be so of it" if before is None else
                       "Designing it again, so that what the player does decides how it goes" if played else "Working what you said into the design")
        # What kind of program it is is asked of her whole mind before it is designed (core/making/which_kind.py), and her model
        # designs it as that kind. LIVE 28 November 2026 an app to keep track of books was designed as a command-line tool, twice.
        from core.making.which_kind import KINDS, PROGRAM_TYPE, designed_as, program_type_question, which_kind

        kind = before.kind if before is not None else self.confirmed_kind
        if kind is None:
            kind = (await which_kind(self.asked, options=tuple(k for k in KINDS if not (self.preview_only and k == "tool")))).chosen
        if kind is None or kind not in KINDS or self.preview_only and kind == "tool":
            self.work.asks(program_type_question(preview=self.preview_only), about=PROGRAM_TYPE)
            return None
        if kind in {"app", "game"} and self.paints is not None and self.readying is None:
            # Every app and game has an icon: her painter is made ready while it is designed (pictures.ready).
            self.readying = asyncio.create_task(self._painter_ready())
        if (at_once := await self._made_at_once(kind, before)) is not None:
            return self._settled(at_once, before)
        got_asks = await self.ask(f"Somebody said:\n{self.asked}\n\nWhat do they ask the program to be and do, and where do they want it put?", Asked, 600)
        asks = [a for a in (got_asks.asks if isinstance(got_asks, Asked) else []) if quoted_in(a, self.asked)]
        near_by = await asyncio.to_thread(near, self.asked)
        told = (f"Somebody asked for a program:\n{self.asked}\n\nWhat they ask of it:\n" + "\n".join(f"- {a}" for a in asks)
                + f"\n\nEngineered pieces there are to make it from:\n{catalogue()}\n"
                + f"\nFor a tool in Python, these:\n{catalogue('python')}\n"
                + (f"Nearest what they asked: {', '.join(near_by)}\n" if near_by else "")
                + f"\nTools can be written in: {', '.join(languages())}.\n")
        if kind is not None:
            told += f"\nWhat kind of program it is, decided before it is designed: {'an' if kind[0] in 'aeiou' else 'a'} {kind}.\n"
        if before is None:
            # Her sources are asked about what was asked for, and not about the pieces and
            # languages she makes things from. LIVE 28 November 2026, asked for a little app to keep track of the books
            # somebody reads, given those she asked how to structure a Python command line, twelve pages about argparse came
            # back, and it was designed as a command-line tool twice.
            told += await self._what_her_sources_say(f"Somebody asked for a program:\n{self.asked}")
        if before is not None:
            told += f"\nIt was designed as:\n{before.model_dump_json()}\n\n" + (
                f"It was made as that design, and played to see what playing it does: {played}. Everything they asked for stays a rule. "
                if played else "What they have said since is the last of what they asked. ")
        wrong: list[str] = []
        best: Design | None = None
        for _try in range(3):
            got = await self.ask(told + (f"\nA design of it was wrong: {'; '.join(wrong)}.\n" if wrong else "")
                                 + "\nDesign it, so that everything they asked for is a rule, and so is what anybody would expect of "
                                   "a finished program of its kind.", designed_as(kind), DESIGN_TOKENS)
            if not isinstance(got, Design) or got.kind != kind:
                wrong = ["it did not supply a complete design of the requested type"]
                continue
            if type(got) is not Design:
                got = Design.model_validate(got.model_dump())
            if self.preview_only and got.kind == "tool":
                wrong = ["this experiment can only use an offline browser design"]
                continue
            was = wrong
            wrong = left_out(got)
            got = with_every_ask(got, await self._what_adds(asks, got))
            got = with_an_icon(got)
            got.rules = in_proportion(got, asks)
            got.rules = await asyncio.to_thread(self._not_the_windows, got)
            held = pieces("python") if got.kind == "tool" else pieces()
            got.pieces = [name for name in dict.fromkeys(got.pieces) if name in held]
            if best is None or not wrong or len(wrong) < len(was):
                best = got
            if not wrong:
                break
            self.work.trouble("The design is not whole: " + "; ".join(wrong))
        # Which kit it is built on, or none, is asked of her whole mind (core/making/which_kit.py), and her model's design is
        # heard there and decides nothing. LIVE 30 November 2026 a fox's run was designed as "a side-scrolling runner", and was
        # written by hand from scene, bodies and camera, for nothing chose the kit. Bryan, 5 December 2026: "F25 on any model
        # decision". Where her mind chose what kind of program it is, the kit is one of that kind.
        if best is not None and not best.course and best.kind in {"game", "app"}:
            from core.making.which_kit import came_of_the_kit, which_kit

            kit, self._kit_heard = self._kit_chosen if self._kit_chosen is not None else await which_kit(self.asked, best, of=kind)
            self._kit_chosen = None
            if kit is not None:
                on_it = await self._on_a_kit(best if kit.of == best.kind else best.model_copy(update={"kind": kit.of}), kit)
                if on_it.course:
                    best = on_it
                elif self.browser is not None:
                    # It could not be begun on the kit chosen, which is what came of choosing it, and it is made by hand.
                    came_of_the_kit(self._kit_heard, False)
                    self._kit_heard = None
        return self._settled(best, before) if best is not None else None

    def _settled(self, best: Design, before: Design | None) -> Design:
        """``best`` as its design from now on, and said. Designed again, its tests are still tried on the day they were written to."""
        best.tried_on = best.tried_on or (before.tried_on if before is not None else "")
        self.design = best
        self.work.happened("design", design=best.model_dump())
        made_from = f"made from {', '.join(best.pieces)}" if best.pieces else ""
        said = f"{len(best.rules)} rules" + (f", {made_from}" if made_from else "") if best.rules else made_from[:1].upper() + made_from[1:]
        self.work.says(f"{best.name}: {best.about} {said}".rstrip() + ".")
        return best

    async def _made_at_once(self, kind: str | None, before: Design | None) -> Design | None:
        """An app that keeps things, or a game of figures and things, made with no design of her model's: where her mind, asked
        before anything is designed, builds it on the records kit or the world engine, and her readers read what it keeps or
        what figures and things it is made of, the kit and her readers make all of it. Her model gives what it is called and a
        sentence about it, and a look of its own is made for it (core/making/design.py, diverse_looks). Made again, as when
        somebody speaks to it, it is read again on its kit from all that was asked and keeps its name, look and pictures. None
        where it is neither, or what was asked cannot be read so, and it is designed as before; where the kit chosen could not
        begin it, that is told to her mind and it is made by hand.

        Her model's design decided none of this before. In her mind's choice of kit it was heard and had no part in what was
        chosen (core/cognition/a_decision_asked_of_her_mind.py, Answer.decides), and on a kit what it is made of and its checks
        are read and written by her system (_checked_by_what_it_is_made_of). MEASURED 7 December 2026 from her workbench: a
        cycling log was 106 seconds in design before its kit was chosen, 24 of them her model reading what was asked and about
        70 its design, whose 11 rules were all let go of once the kit had it."""
        if self.browser is None:
            return None
        if before is not None:
            kit = self._on_a_kit_of_its_own()
            if before is not self.design or kit is None:
                return None
            again = await self._on_a_kit(before, kit_named("records") if kit.of == "app" else kit)
            return again if again is not before and again.course else None
        if kind not in {"app", "game"}:
            return None
        from core.making.which_kit import came_of_the_kit, which_kit

        kit, heard = await which_kit(self.asked, None, of=kind)
        if kit is None or kit.name not in {"records", "world"}:
            return None
        # Her model gives what it is called. What it is, for whoever opens it, is what was asked for, read from the request
        # (core/making/what_it_is.py): LIVE 7 December 2026 it called a hedgehog game her system made to be seen from above
        # "A side-scrolling arcade game".
        named = await self.ask(f"Somebody asked for a program:\n{self.asked}\n\nWhat is it called?", Called, 120)
        if not isinstance(named, Called):
            return None
        about = await asyncio.to_thread(what_it_is, self.asked)
        others = await asyncio.to_thread(_looks_of_her_others, self.folder)
        looks = how.diverse_looks(Look(), named.name, 1, apart_from=others)
        design = with_an_icon(Design(name=named.name, kind=kit.of, about=about, look=looks[0] if looks else Look(),
                                     **({"played": kit.played} if kit.of == "game" else {})))
        on_it = await self._on_a_kit(design, kit)
        if not on_it.course:
            # It could not be begun on the kit chosen, which is what came of choosing it, and it is designed and made by hand.
            came_of_the_kit(heard, False)
            self._kit_chosen = (None, None)
            return None
        self._kit_heard = heard
        return on_it

    async def _on_a_kit(self, design: Design, kit: Kit) -> Design:
        """A program built on a kit (core/making/kits.py): what it is made of is data the kit takes and checks, the system
        writes the program from that, and its state is what the kit makes of it in its page. A game of figures and things is
        read from what was asked by her own system (core/making/what_a_game_is_made_of.py), and so is a game on a board; her
        model fills in none of either. What an app that keeps things keeps is read by her own readers as well
        (core/making/what_an_app_keeps.py), and so is what it works out of it (core/making/what_an_app_works_out.py), which
        the engine works out. For an app that only works something out of what is put in, what it works out is looked up and
        read where a page bears it out (core/making/sums_looked_up.py). Where nothing can be had of what it is made of, or
        the kit cannot begin it, it is made as before, by hand, and there her model writes it: for a reckon request whose
        formula no page bears out, that is a gap left open."""
        if self.browser is None:
            return design
        if kit.name == "world":
            return await self._on_the_world(design, kit)
        if kit.name == "records":
            import asyncio

            from core.making import what_an_app_keeps

            kept = await asyncio.to_thread(what_an_app_keeps.read, self.asked)
            if kept is None:
                self.work.says("What the app keeps could not be read from what was asked, so it is made as before.")
                return design
            self.work.says(kept.said())
            records = kept.records()
            # What it works out of what it keeps is read by her reader too (core/making/what_an_app_works_out.py), and where
            # anything is, it is built on the engine, which keeps things as the records kit does and works it out by rules.
            from core.making import what_an_app_works_out as works_out
            from core.making.kits import ENGINE_APP

            works = await asyncio.to_thread(works_out.read, self.asked, works_out.as_read(records))
            if works:
                self.work.says("Read from what was asked, it works out " + "; ".join(w.said for w in works) + ".")
                on_the_engine = await self._begun_on(design, ENGINE_APP, ENGINE_APP.taken(works_out.engine_app(records, works)))
                if on_the_engine is not design:
                    return on_the_engine
                self.work.says("The engine could not begin it, so it keeps what it keeps on the records kit.")
            return await self._begun_on(design, kit, kit.taken(records))
        if kit.name == "game":
            from core.making import what_a_board_game_is as board_game

            reading = await board_game.course_of(self.asked)
            if reading.course is None:
                self.work.says("It could not be read as a game of pieces on a board: there was nothing of " + "; nor of ".join(reading.gaps)
                               + ". So it is made as before.")
                return design
            self.work.says(("Read from its rules, as " + ", ".join(reading.where) if reading.where else "Read from what was asked")
                           + ": " + "; ".join(reading.said) + ".")
            return await self._begun_on(design, kit, kit.taken(reading.course))
        if kit.name == "reckon":
            # What it works out, and from what, is looked up and read where a page bears it out (core/making/sums_looked_up.py).
            # Bryan, 1 December 2026: her model does not fill in what something is given.
            from core.making import sums_looked_up

            looked = await sums_looked_up.sums_of(self.asked)
            if looked.sums is None:
                self.work.says("How it is worked out was not found borne out (" + "; ".join(looked.gaps) + "), so it is made as before.")
                return design
            self.work.says("Looked up: " + "; ".join(looked.said) + ".")
            return await self._begun_on(design, kit, looked.sums)
        names = [p.name for p in design.pictures if p.kind != "icon"]
        course = await self.ask(f"{design.said()}\n\nIt is {kit.told}, and it is built on the {kit.name} kit, which holds how it moves, "
                                "feels, looks and where things are placed so that they can be reached. Its pictures: "
                                f"{', '.join(names) or 'none yet'}.\n\nWhat is it made of, as the {kit.name} kit takes it?", kit.shaped() if kit.shaped else kit.shape, 900)
        if not isinstance(course, kit.shape):
            return design
        return await self._begun_on(design, kit, kit.taken(course))

    async def _on_the_world(self, design: Design, kit: Kit) -> Design:
        """A game of figures and things, read from what was asked and held at once (core/making/what_a_game_is_made_of.py):
        the likeliest way left is built, and where the engine cannot begin it, that way is ruled out with why and the next
        likeliest is built. Bryan, 1 December 2026: her model does not fill in what something is given."""
        import asyncio

        from core.making import what_a_game_is_made_of as made_of

        reading = await asyncio.to_thread(made_of.read, self.asked)
        ways = await asyncio.to_thread(made_of.held, reading, design.played) if reading is not None else None
        if ways is None:
            self.work.says("What was asked did not read as figures and things the world engine moves, so it is made as before.")
            return design
        for _try in range(made_of.TRIES):
            got = await asyncio.to_thread(made_of.course_of, reading, ways)
            if got is None:
                break
            game, way = got
            data = await self._her_ways(kit.taken(game), design)
            begun = await self._begun_on(design, kit, data)
            if begun is not design:
                self.work.says(made_of.said(reading, game))
                return begun
            made_of.ruled_out(ways, way, "the world engine could not begin it")
        self.work.says("No game the world engine could begin was read from what was asked, so it is made as before.")
        return design

    async def _begun_on(self, design: Design, kit: Kit, data: dict[str, Any]) -> Design:
        """The design built on a kit from what it is made of: its state as the kit begins it in its page, with one of each
        thing it keeps as an example, the pictures of what is in it to be painted, and the kit's controls. What a game's kit
        draws behind it is its own, so no backdrop is painted. The design as it was where the kit cannot begin it."""
        from core.making.kits import examples_of, proof_said, what_it_begins_as, what_its_page_proves

        if proof := await what_its_page_proves(design.model_copy(update={"pieces": [kit.name], "state": {}}), kit, data, self.browser):
            data = proof["data"]
            if said := proof_said(kit, proof):
                self.work.says(said)
        state = await what_it_begins_as(design.model_copy(update={"pieces": [kit.name], "state": {}}), assembled(kit.written(data)), self.browser)
        if not state:
            return design
        pictures = [p for p in design.pictures if p.kind != "backdrop"]
        for name in kit.painted(data):
            if name not in {p.name for p in pictures} and len(pictures) < 6:
                pictures.append(Picture(name=name[:40], kind="thing", shows=f"{name}, {kit.seen}"[:200]))
        self.work.says(f"It is built on the {kit.name} kit: {kit.said(data)}.")
        # An app whose program ticks is changed by time passing, whatever its design said.
        moves = design.moves_by_itself or (kit.of == "app" and "ticks" in kit.written(data))
        return design.model_copy(update={"pieces": [kit.name], ("played" if kit.of == "game" else "used"): kit.played, "course": data,
                                         "state": {**state, **examples_of(kit, data)}, "pictures": pictures,
                                         "controls": [Control(**c) for c in kit.controls(data)], "moves_by_itself": moves})

    async def _her_ways(self, data: dict[str, Any], design: Design) -> dict[str, Any]:
        """Each way of moving a game asks for that the world engine was not built with (core/making/her_ways.py): one she made
        before is used as it was kept; a new one is made of what the engine can do, the ways nearest in meaning to what the design
        says tried in a page, the nearest first, and the first that holds kept for every game after. Her model writes none of it.
        Where none holds, the thing moves as it comes, and she says so."""
        import asyncio

        from core.making import her_ways

        ways = dict(data.get("ways") or {})
        for thing in data.get("things") or []:
            name = thing.get("moves") or ""
            if name == "something else":
                name = " ".join(str(thing.get("moves_said") or "").split())[:60]
            if not name or name in her_ways.BUILT_IN:
                thing["moves"] = name
                continue
            had = ways.get(name) or (way.code if (way := her_ways.named(name)) else "")
            why = "" if had else "nothing the engine can do was found for it"
            if not had:
                nearest = await asyncio.to_thread(her_ways.ranked, name)
                for words, code in nearest[:her_ways.TRIES]:
                    why = await her_ways.checked(code, name, data.get("seen", "from the side"), self.browser, thing)
                    if not why:
                        had = code
                        her_ways.keep(her_ways.made(name, code, design.name))
                        self.work.says(f"She made a way of moving of her own, “{name}”, of what the engine can do ({words}), "
                                       "and kept it for the games after.")
                        break
            if had:
                ways[name], thing["moves"] = had, name
            else:
                thing["moves"] = ""
                self.work.trouble(f"A way of moving called “{name}” did not hold ({why}), so {thing['name']} move as they come.")
        if ways:
            data["ways"] = ways
        return data

    async def _what_her_sources_say(self, about: str) -> str:
        """Her library, the web and her own model, asked what is worth knowing to make it well: a reading of what they say,
        each with where it came from (core/making/consulting.py), or nothing where none of them could be asked."""
        from core.making.consulting import consult, questions_of

        self.work.step("Checking references for what she is making")
        try:
            # What is looked up is each part of what was asked for, read by its grammar (core/making/inquiry.py): her model writes none
            # of it, and advises once. Bryan, 30 November 2026, of a search that was the whole request pasted in: "not breaking the
            # request down into parts".
            from core.making.inquiry import of_a_request

            # Read off the loop: there the grammar of English is loaded where it is not yet held, and on the loop it is not, and
            # the request went whole to her sources whenever making began before the grammar was warm.
            parts = await asyncio.to_thread(of_a_request, self.asked)
            consulted = await consult(parts or questions_of([self.asked]), write=self.write, advice_on=about)
        except (OSError, RuntimeError, ValueError, TypeError) as why:
            self.work.trouble(f"Her sources could not be asked ({type(why).__name__}).")
            return ""
        self.consulted = consulted
        if consulted.said:
            self.work.happened("consulted", asked=consulted.asked, said=[{"question": s.question, "source": s.source, "where": s.where, "text": s.text} for s in consulted.said])
        return f"\n{consulted.reading()}\n" if consulted.said else ""

    def _questions_where_it_is_stuck(self, failing: Result, helped: list[str]) -> list[Any]:
        """What to ask where a mend has gained nothing, worked out from what failed (core/making/inquiry.py): what broke, in the
        engine's own words; how the rule is built, read by its grammar; how each call of the function the fault likeliest is in is
        used, with an example; and what helped with failures like it. Bryan, 30 November 2026: "reasking at moments where she gets
        stuck ... asking for bits of code", and none of it model driven."""
        from core.making.consulting import questions_of
        from core.making.inquiry import of_a_break, of_a_rule, of_its_calls

        assert self.design is not None
        written_in = self.language().name if self.design.kind == "tool" else "JavaScript"
        likeliest = where_the_fault_is(self.trial)
        at = likeliest[0][0] if likeliest else ""
        asked = [*(of_a_break(failing.why, function=at.removeprefix(BEFORE), written_in=written_in) if failing.broke else []),
                 *of_a_rule(rule_of(failing.name), kind=self.design.kind, genre=self._genre(), written_in=written_in),
                 *(of_its_calls(self.parts.functions[at], ours=self.parts.functions, written_in=written_in) if at in self.parts.functions else []),
                 *questions_of([], helped=helped, written_in=written_in)]
        return asked or questions_of([rule_of(failing.name), failing.why.split(";", 1)[0]], written_in=written_in)

    def _genre(self) -> str:
        """What kind of thing of its kind it is, where the system knows: how it is played or used, as the kit it is built on has it
        ("game played onward along land, seen from the side", "app for keeping things and what is so of each"). Nothing where it
        is on no kit, or on the one engine, which is used any way the kits are not.

        LIVE 5 December 2026: a cycling log was asked about as "a JavaScript side-scrolling game". Every program with a course was
        called one, which was so only while the side kit was the one kit with a course."""
        from core.making.kits import KITS

        design = self.design
        if design is None or not design.course:
            return ""
        if design.kind == "game" and design.played in KITS:
            return f"game played {design.played}"
        if design.kind == "app" and design.used in KITS:
            return f"app for {design.used}"
        return ""

    async def _how_to_build(self, rules: list[str]) -> str:
        """Before the rules of a layer are written, how each is built, asked of the web and her library: read from what each rule
        says is done (core/making/inquiry.py), and given as advice beside what is asked."""
        from core.making.consulting import consult
        from core.making.inquiry import of_a_rule

        assert self.design is not None
        written_in = self.language().name if self.design.kind == "tool" else "JavaScript"
        asked = [q for rule in rules for q in of_a_rule(rule, kind=self.design.kind, genre=self._genre(), written_in=written_in)]
        if not asked:
            return ""
        self.work.step("Asking the web and her library how each of these is built: " + "; ".join(rules)[:120])
        try:
            consulted = await consult(asked, write=self.write)
        except (OSError, RuntimeError, ValueError, TypeError) as why:
            self.work.trouble(f"Her sources could not be asked ({type(why).__name__}).")
            return ""
        if consulted.said:
            self.work.happened("consulted", asked=consulted.asked, said=[{"question": s.question, "source": s.source, "where": s.where, "text": s.text} for s in consulted.said])
        return f"\n{consulted.reading()}\n" if consulted.said else ""

    async def _what_her_sources_say_of(self, failing: Result) -> str:
        """Where a mend has gained nothing, what her sources say of what still fails, asked once for each thing: how it is
        worked out, what it is called, how others did it."""
        from core.making.consulting import consult

        assert self.design is not None
        rule = rule_of(failing.name)
        if rule in self._consulted_on:
            return self._consulted_on[rule]
        self.work.step(f"Asking her library, the web and her own model about: {rule[:90]}")
        about = f"Making {self.design.name}: {self.design.about}\nThis of it is not so yet, and mends have not made it so: {rule}\nWhy, as trying it shows: {failing.why[:400]}"
        helped = await asyncio.to_thread(get_kept().questions_like, self.design.kind, f"{failing.name}: {failing.why}")
        try:
            consulted = await consult(self._questions_where_it_is_stuck(failing, helped), write=self.write, advice_on=about)
        except (OSError, RuntimeError, ValueError, TypeError) as why:
            self.work.trouble(f"Her sources could not be asked ({type(why).__name__}).")
            consulted = None
        if consulted is not None and consulted.said:
            self.work.happened("consulted", asked=consulted.asked, said=[{"question": s.question, "source": s.source, "where": s.where, "text": s.text} for s in consulted.said])
            self._consulted_by[rule] = consulted
        self._consulted_on[rule] = f"\n{consulted.reading()}\n" if consulted is not None and consulted.said else ""
        return self._consulted_on[rule]

    def _not_the_windows(self, design: Design) -> list[Rule]:
        """Its rules but those nobody asked for that the window it runs in keeps by itself: a start screen built into a
        program that has one is a second one, and the program stands waiting behind it."""
        asked = [rule.says for rule in design.rules if rule.of]
        keys = design.controls
        if design.kind == "game" and asked:
            its_own = _the_windows_own([key.does for key in keys], asked)
            design.controls = [key for key, window_s in zip(keys, its_own, strict=True) if not window_s] or keys
        mine, window = [rule for rule in design.rules if not rule.of], _THE_WINDOW_HAS.get(design.kind, ())
        own = _the_windows_own([rule.says for rule in mine], [*asked, *(key.does for key in design.controls)], window) if window else [False] * len(mine)
        gone = [rule for rule, its in zip(mine, own, strict=True) if its]
        dropped = [*(rule.says.rstrip(".") for rule in gone), *(key.does for key in keys if key not in design.controls)]
        if dropped:
            self.work.says("The window it runs in has this already: " + "; ".join(dropped) + ".")
        return [rule for rule in design.rules if rule not in gone]

    # ── 2. its tests ─────────────────────────────────────────────────

    async def tested(self, rules: list[str]) -> None:
        design = self.design
        assert design is not None
        self.work.step("Writing its tests, before the code they test")
        listed = "\n".join(f"- {rule}" for rule in rules)
        if design.kind == "tool":
            got = await self.ask(f"Write cases that test these rules, two for each where it matters, with what each prints worked "
                                 f"out exactly:\n{listed}", Cases, TEST_TOKENS, given=self._given())
            cases = list(got.cases) if isinstance(got, Cases) else []
            self.parts.cases += [c.model_dump() for c in cases]
            self.work.tried("Cases to run", [{"name": f"{c.rule}: {' '.join(c.args) or c.typed[:40] or 'as it is'}", "ok": True} for c in cases])
            return
        said = await self.write(f"{_HOW_TESTS[design.kind]}\n\nWrite a test for each of these rules, as JavaScript, the tests alone and "
                                f"nothing of the program:\n{listed}", TEST_TOKENS, given=self._given())
        self.work.says(_prose(said))
        before, found = each_test_in(_code(said))
        code = "\n\n".join([*([before.strip()] if before.strip() else []), *(f"{text};" for _name, text in found)])
        if not found:
            self.work.trouble("No test of it could be read.")
        self.parts.tests = (self.parts.tests + "\n\n" + code).strip()
        self.work.wrote("tests", code)

    # ── 3. its code ──────────────────────────────────────────────────

    def _given(self) -> str:
        """What every ask about the program begins with: how such a program is written, and the design of this one. It
        goes to her model as a message of its own, so the next ask reads on from the end of it."""
        assert self.design is not None
        self._on_its_day()
        return f"{self._interface()}\n\n{self.design.said()}"

    def _on_its_day(self) -> None:
        """The day its tests are tried on, where it has none yet: today, and that day from then on (Design.tried_on)."""
        if self.design is not None and not self.design.tried_on and self.design.kind in {"app", "game"}:
            self.design.tried_on = time.strftime("%Y-%m-%d")

    def _interface(self) -> str:
        design = self.design
        assert design is not None
        if design.kind == "tool":
            language = self.language()
            run = " ".join(part.format(file=language.file, out="./program") for part in language.run) + " [arguments]"
            told = how.TOOL.format(language=language.name, run=run.replace(sys.executable, "python"), has=language.has)
            if language.name == "python" and design.pieces:
                told += f"\nThese are there to be called, above what is written, and are not written again:\n{calls(design.pieces, 'python')}"
            return told
        told = how.how_it_is_written(design)
        drawn_with: list[str] = []
        if design.kind == "game":
            told += f"\nThe pen: {how.PEN}"
            drawn_with = list(how.DRAWN_WITH)
        if any(p.kind != "icon" for p in design.pictures):
            told += f"\n{how.PICTURES[design.kind]}" if design.kind in how.PICTURES else ""
        if design.pieces or drawn_with:
            told += f"\nPieces that are there to be called, by these names:\n{calls(with_needs([*drawn_with, *design.pieces]))}"
        return told

    def language(self) -> Language:
        held = languages()
        design = self.design
        return held.get((design.language if design else "").lower()) or held["python"]

    def layers(self) -> list[list[str]]:
        design = self.design
        assert design is not None
        rules = [rule.says for rule in design.rules]
        if design.kind in {"site", "tool"} or len(rules) <= A_LAYER + 3:
            return [rules]
        return [rules[at:at + A_LAYER] for at in range(0, len(rules), A_LAYER)]

    def begin_painting(self) -> None:
        """Paint its pictures beside the writing of it: each takes a second or two, and the first some more."""
        from core.making.pictures import paint

        if self.paints is None or self.design is None or not self.design.pictures or (self.painting is not None and not self.painting.done()):
            return
        others = [p for p in self.folder.parent.glob("*/icon.png") if p.parent != self.folder]
        self.painting = asyncio.create_task(paint(self.design, self.folder, self.work, paints=self.paints, others=others, known_by=self._known_by))

    async def _painter_ready(self) -> None:
        from core.making.pictures import ready

        try:
            await ready(self.paints)
        except (OSError, RuntimeError, TimeoutError, ValueError) as why:
            logger.info("Her painter was not made ready: %s", why)

    async def _known_by(self, tried: list[str]) -> str:
        """The one thing it would be known by, other than what was tried. On a kit it is what the program is made of, in the
        order it was said (_made_of_things), and nothing where all of that was tried: her model is asked only of a program
        made by hand, a gap left open. LIVE 7 December 2026 a film app on the records kit was painted as her model's "a movie
        ticket stub"; it keeps films."""
        from core.making.design import KnownBy

        if self.design is not None and self._on_a_kit_of_its_own() is not None:
            from core.making.what_an_app_keeps import one_said

            return next((one for thing in _made_of_things(self.design) if (one := one_said(thing)) not in tried), "")

        told = f"{self.design.name}: {self.design.about}" if self.design is not None else ""
        said = await self.ask(f"{told}\n\n" + (f"Painted as its icon, and it could not be told what it was: {'; '.join(tried)}\n\n" if tried else "") + "What one thing would it be known by?", KnownBy, 200)
        return said.thing if isinstance(said, KnownBy) else ""

    async def tests_made_to_tell(self) -> None:
        """Each test that holds, held to every change of the code it runs that can be written in, one at a time, as mutation
        testing does (core/making/searching.py, how_strongly_each_test_holds): one that fails with none of them, where another
        test fails with one, tells the program from no broken one of it. Her model writes that rule's test again, and the new one
        is kept only where every check of the program still holds with it and it fails with a change the old one let through.
        MEASURED 30 November 2026: 6 of Fence Dash's 27 tests that hold, among them "The squirrel is on a plank if and only if its
        horizontal span overlaps the plank's span", held with each of 918 changes of what they run, 50 of which another test
        failed with; and one of a dinner planner's 12, of 64."""
        design = self.design
        if design is None or design.kind not in {"app", "game"} or not self.parts.functions or self.trial.failing():
            return
        key = _sha(f"{self.parts.code()}\n{self.parts.tests}")
        if key in self._made_to_tell:
            return
        self._made_to_tell.add(key)
        self.work.step("Holding each of its tests to changes of what it runs, for whether it tells the program from a broken one")
        where = self.folder / "strength.html"
        strength = await how_strongly_each_test_holds(design, self.parts.code(), self.parts.tests, self.browser, where, functions=list(self.parts.functions))
        weak = strength.tells_nothing_apart()
        if not weak:
            return
        self.work.says(f"{len(weak)} of its tests hold with every change of what they run that another test fails with: " + "; ".join(weak)[:300] + ".")
        head, tests = each_test_in(self.parts.tests)
        held = dict(tests)
        stronger = []
        for name in weak[:AT_ONCE]:
            missed = strength.missed(name)
            said = await self.write(f"{_HOW_TESTS[design.kind]}\n\nThis test of a rule holds of the program, and holds as well with each of "
                                    f"{len(strength.tried[name])} changes of the code it runs, {len(missed)} of which another test fails with: it tells "
                                    f"the program from none of them.\n```js\n{held[name]}\n```\nWrite it again, so that it holds of the program as it is "
                                    "and fails where the program does not do what the rule says, in one block.", A_TEST, given=self._given())
            new = each_test_in(_code(said))[1] if "```" in said else []
            if not new or name not in held:
                continue
            text = _named(new[0][1], name)
            written = "\n\n".join([*([head.strip()] if head.strip() else []), *(f"{t};" for t in {**held, name: text}.values())])
            parts = Parts(dict(self.parts.functions), self.parts.text, written, list(self.parts.cases))
            trial = await self.tried(parts, quiet=True)
            if trial.failing() or not await told_apart(design, parts.code(), written, name, strength, missed, self.browser, where):
                continue
            held[name], self.parts, self.trial = text, parts, trial
            stronger.append(name)
        if stronger:
            self.work.wrote("tests", self.parts.tests)
            self.work.says(f"Written again so that each tells it from a broken one, and every check still holds: {'; '.join(stronger)[:300]}.")
            await self.kept()

    async def written_better(self) -> None:
        """What holds every check, written better without changing what it does, once for each way it is written: kept only where
        every check still holds, nothing measured of how well it is written is worse, and something is better
        (core/making/how_well_written.py). Bryan, 29 November 2026: "How can a mend be better. More sophisticated. Deeper. More
        polished." A program that holds every check and is one long function with its numbers unnamed is hard to mend the next
        time something is asked of it."""
        from core.making.how_well_written import how_well_written, what_to_write_better

        design = self.design
        code = self.parts.code()
        if design is None or design.kind not in {"app", "game"} or not self.parts.functions or self.trial.failing() or _sha(code) in self._written_better:
            return
        self._written_better.add(_sha(code))
        before, began = how_well_written(self.parts.functions), time.monotonic()
        self.work.step("Writing it better, without changing what it does")
        said = await self.write(f"It is written as:\n```js\n{code}\n```\n\nEvery check of it holds. {what_to_write_better(self.parts.functions)}\n\n"
                                "Say in a sentence or two what you make better, then write it better without changing anything it does: a name for "
                                "what each number in how it goes means, what is written more than once written once, and a long function split into "
                                f"functions that each do one thing. Then {self._how_to_change()}.", CODE_TOKENS, given=self._given())
        parts = self.parts.copy()
        if not self._written(said, "written better", parts):
            return
        trial = await self.tried(parts, "Trying it written better")
        after = how_well_written(parts.functions)
        kept = not trial.failing() and after.better_than(before)
        get_kept().attempted(kind=design.kind, way="written better", against="how well it is written", kept=kept, seconds=time.monotonic() - began)
        await asyncio.to_thread(get_kept().keep)
        if kept:
            self.parts, self.trial = parts, trial
            self.work.says(f"Written better, and every check still holds: where {before.said()}, now {after.said()}.")
            await self.kept()
        else:
            self.work.says("Written better, it was not: " + ("something failed that held" if trial.failing() else f"{after.said()}, where {before.said()}") + ". It is as it was.")

    async def something_to_play_for(self) -> None:
        """Where nothing the player does comes to more than leaving it alone, what is wrong is its design and not its code: the
        design is gone back to, once, with what playing it showed, and what that changes is built in and kept only where it
        leaves the game no worse. LIVE 29 November 2026 Hillside's apples were off the one line its hedgehog could roll and its
        puddles on it; stopping and going, all the player could do, changed nothing of how a run ended, and no mend of its code
        could have, for what it would take was a control its design did not have."""
        design = self.design
        if design is None or design.kind != "game" or self._redesigned:
            return
        found = next((r for r in self.trial.generic if r.name == PLAY_MATTERS and not r.ok), None)
        if found is None:
            return
        self._redesigned = True
        rules = [rule.says for rule in design.rules]
        was = (self.parts.copy(), self.trial, design, list(self.has))
        if await self.designed(design, played=found.why) is None or self.design is None:
            self.design = design
            return
        # What is built in is built by its rules: a control with no rule of what it does is not built.
        new = [rule.says for rule in self.design.rules if rule.says not in rules]
        if not new:
            self.design = design
            return
        self.work.says("Designed again so that what the player does matters: " + "; ".join(new)[:500] + ".")
        await self.tested(new)
        await self.added_where_it_is_not(new)
        if _worse(self.trial, was[1]) or any(r.name == PLAY_MATTERS for r in self.trial.failing()):
            self.parts, self.trial, self.design, self.has = was
            self.work.says("What it was designed again as did not give the player more to do that matters, so it is as it was.")
        await self.kept()

    def _painted_now(self) -> list[str] | None:
        """The pictures it may draw, by name: those designed while they are being painted, those painted once that is over;
        None where nothing paints for it, and what it draws is not held to anything."""
        from core.making.pictures import there_are

        design = self.design
        if design is None or (self.paints is None and self.painting is None):
            return None
        if self.painting is not None and not self.painting.done():
            return [p.name for p in design.pictures if p.kind != "icon"]
        return there_are(self.folder, design)

    async def with_what_was_painted(self) -> None:
        """Its pictures waited for, and what it draws held to those that were painted: one that could not be painted is drawn
        with the pen. LIVE 29 November 2026 a hedgehog game's puddle could not be cut from what it was painted on, and the game
        drew a red square wherever a puddle was, on every run."""
        design = self.design
        if self.painting is None or design is None or not self.parts.code().strip():
            return
        designed = {p.name for p in design.pictures if p.kind != "icon"}
        await self.painted()
        if designed and set(self._painted_now() or []) != designed:
            self.work.says("Not every picture of it could be painted (" + ", ".join(sorted(designed - set(self._painted_now() or []))) + "), so what it draws of those is drawn with the pen.")
            await self.mended()
            await self.kept()

    async def painted(self) -> None:
        """Until its pictures are painted, or cannot be."""
        if self.painting is None:
            return
        if not self.painting.done():
            self.work.step("Finishing its pictures")
        try:
            await self.painting
        except (OSError, RuntimeError, ValueError, ImportError, TypeError) as why:
            logger.info("Its pictures were not all painted: %s", why)
            self.work.trouble(f"Its pictures could not all be painted ({type(why).__name__}).")

    def _a_kit_game(self) -> Kit | None:
        """The world engine a game of figures and things is built on, as it plays; None for anything else."""
        from core.making.kits import KITS

        design = self.design
        if design is None or design.kind != "game" or not design.course:
            return None
        kit = KITS.get(design.played)
        return kit if kit is not None and kit.name == "world" and design.pieces == [kit.name] else None

    def _on_a_kit_of_its_own(self) -> Kit | None:
        """The kit it is written whole on and checked by what it is made of: an app's that keeps things, or a game's on the
        world engine; None for anything else."""
        return self._a_kit_app() or self._a_kit_game()

    def _a_kit_app(self) -> Kit | None:
        """The kit an app that keeps things is built on, the records kit or the engine; None for anything else."""
        design = self.design
        if design is None or design.kind != "app" or not (design.course or {}).get("kinds"):
            return None
        kit = next((k for name in design.pieces if (k := kit_named(name))), None)
        return kit if kit is not None and kit.of == "app" else None

    async def _checked_by_what_it_is_made_of(self) -> bool:
        """An app that keeps things, or a game on the world engine, written whole by its kit and checked by what it keeps or is
        made of (core/making/what_an_app_is_checked_by.py, what_a_game_is_checked_by.py), and kept: her model writes none of
        its tests and mends nothing the kit wrote. A game's pictures are waited for first, for what it draws is held to what
        was painted for it. A check that fails is said, for it is a fault of the kit or of how what was asked was read, and either is
        mended there and not in this app. Bryan, 7 December 2026: "think about how fast it would take you to build all of these
        apps. or chatgpt. that's the speed i want. or better. for completed fully done and checked version". MEASURED that day
        from her workbench: a houseplant tracker took 85 minutes, 47 of them her model writing tests, reading them again and
        mending to them, the same fault diagnosed seven times; her plant keeper was gone on with fourteen times in a day and
        ended with 5 of its 9 checks holding. Her own look at what she made is not taken here: of 59 changes it gave, none was
        kept."""
        kit = self._on_a_kit_of_its_own()
        if kit is None or self.browser is None:
            return False
        from core.making import what_a_game_is_checked_by, what_an_app_is_checked_by

        design = self.design
        assert design is not None
        self._on_its_day()
        if kit.of == "app":
            checks, made_of = what_an_app_is_checked_by.checks_of(design.course, design.tried_on), "what it keeps"
        else:
            checks, made_of = what_a_game_is_checked_by.checks_of(design.course), "what it is made of"
            await self.painted()
        design.rules = [Rule(says=says) for says, _test in checks]
        self.parts = Parts(kit.written(design.course), "", "\n\n".join(test for _says, test in checks))
        self.has = [says for says, _test in checks]
        self.work.says(f"It is written whole by the {kit.name} kit from {made_of}, and checked by {made_of}: {len(checks)} "
                       "checks of it, written by her system, beside what every program is checked by.")
        self.work.wrote("tests", self.parts.tests)
        self.trial = await self.tried()
        if failing := self.trial.failing():
            self.work.trouble("Not so of it as the kit wrote it: " + "; ".join(r.name for r in failing)[:600] + ".")
            # Made again from what was asked, it is read the same and written the same, and fails the same: it is as far as it
            # goes until the kit or the reading is mended. LIVE 7 December 2026 a hedgehog game read with nothing to collect was
            # made twice over, in 74 seconds where one making took 61, and could be scored in neither time.
            self.at_its_end = True
        await self.kept()
        return True

    async def built(self) -> None:
        """The program, a layer of its rules at a time: tests of the layer, its code, and what fails mended before the next."""
        self.begin_painting()
        if await self._checked_by_what_it_is_made_of():
            return
        layers = self.layers()
        for n, rules in enumerate(layers):
            rules = [rule for rule in rules if rule not in self.has]
            if not rules:
                continue
            if len(layers) > 1:
                self.work.happened("layer", part=n + 1, of=len(layers), rules=rules)
            await self.tested(rules)
            if not (self.parts.functions or self.parts.text.strip()):
                await self.coded(rules)
                self.has += rules
                await self.mended()
            else:
                await self.added_where_it_is_not(rules)
            await self.kept()
        await self.something_to_play_for()
        await self.with_what_was_painted()
        await self.worked_out_another_way()
        await self.finished()
        await self.tests_made_to_tell()
        await self.written_better()
        await self.her_own_that_do_not_hold_let_go()
        await self.looked_at_by_her()

    async def worked_out_another_way(self) -> None:
        """What its functions work out, held to the same worked out another way: by a slow sure method over many small inputs
        made by chance. LIVE 24 November 2026 an app at 20 of 20 was to settle up in the fewest payments, and its tests held
        it to settling up. A check that cannot be kept to by what she then writes is told, and not let through."""
        assert self.design is not None
        if self.design.kind not in {"app", "game"} or not self.design.functions:
            return
        if ANOTHER_WAY in self.parts.tests:
            # Gone on with, what still parts from the other way of working it out is worked out a third time. LIVE 29 November 2026 a
            # hedgehog game's contact parted from it for two days of going on, and nothing but mends of the whole was tried for it.
            await self.where_two_workings_part(self._workings_that_part())
            return
        self.work.step("Working out another way what its functions work out")
        got = await self.ask(f"Its functions:\n```js\n{self.parts.code()}\n```\n\nWhich of these work an answer out that has to be right: a sum, a best, a "
                             "fewest, an order, a path, whether a rule of play allows something? For up to three of them, say what has to be so of every "
                             "answer, and how that is worked out another way, by trying everything, so that the two can be held to each other. None, "
                             "where none does.", Anothers, EDITS_TOKENS + 900, given=self._given())
        checks = [c for c in (got.checks if isinstance(got, Anothers) else []) if c.function in self.parts.functions]
        if not checks:
            self.work.says("None of them works out an answer that can be.")
            return
        was = self.parts.tests
        self.parts.tests = "\n\n".join([was, *(another_way(c) for c in checks)]).strip()
        self.work.wrote("tests", "\n\n".join(another_way(c) for c in checks))
        await self.mended()
        await self.where_two_workings_part(checks)
        await self.kept()

    def _workings_that_part(self) -> list[Another]:
        """Of its checks worked out another way, those that fail, each with the function it calls."""
        held = dict(each_test_in(self.parts.tests)[1])
        out = []
        for r in self.trial.rules:
            called = re.search(r"""t\.call\(\s*["'`]([A-Za-z_$][\w$]*)["'`]""", held.get(r.name, "")) if r.name.endswith(ANOTHER_WAY) and not r.ok and not r.the_test else None
            if called and called.group(1) in self.parts.functions:
                out.append(Another(function=called.group(1), claims=r.name.removesuffix(ANOTHER_WAY), inputs="", surely="", holds=""))
        return out

    async def where_two_workings_part(self, checks: list[Another]) -> None:
        """Where a function and the other way of working its answer out still differ: a third, written without sight of
        either, and whichever two agree. Where no two do, what was asked does not settle it, and they are asked, with the
        case they differ on (as ClarifyGPT, Mu and others 2023, finds what a request leaves open)."""
        assert self.design is not None
        for check in checks:
            name = f"{check.claims.rstrip('.')}{ANOTHER_WAY}"
            parted = next((r for r in self.trial.rules if r.name == name and not r.ok and not r.the_test), None)
            said = next((line for line in self.design.functions if line.split("(", 1)[0].strip() == check.function), "")
            if parted is None or not said or check.function not in self.parts.functions:
                continue
            self.work.step(f"Working out {check.function} a third time, without sight of the other two")
            third = await self.write(f"Write this one of its functions, whole, as one JavaScript object in one block: `({{ {check.function}(...) {{ ... }} }})`.\n"
                                     f"{said}\nWhat is so of every answer it gives: {check.claims}", A_TEST + 500, warmth=0.6, given=self._given())
            found = patched({}, _code(third))[0].get(check.function)
            if not found:
                continue
            parts = self.parts.copy()
            parts.functions[check.function] = found
            trial = await self.tried(parts, quiet=True)
            agrees = next((r.ok for r in trial.rules if r.name == name), False)
            if agrees and self._wrong(trial) < self._wrong(self.trial):
                self.work.says(f"Two of three workings of {check.function} agree, and the program has the one they agree on.")
                self.parts, self.trial = parts, trial
                continue
            # Two workings written apart agree, and other tests fail with them: those may hold only of the program as it was, and
            # are read again with the two that agree in front of her. LIVE 29 November 2026 a hedgehog game's test put an apple
            # behind the hedgehog and expected it taken, which only its fault in measuring contact did.
            newly = [r for r in trial.rules if not r.ok and r.name not in {f.name for f in self.trial.failing()}]
            if agrees and newly:
                was_parts, was_trial = self.parts, self.trial
                self.parts, self.trial = parts, trial
                if await self._tests_read_again(newly):
                    again = await self.tried(what="Trying it, with those tests read again beside the two workings that agree")
                    if self._wrong(again) < self._wrong(was_trial):
                        self.work.says(f"Two of three workings of {check.function} agree, the tests that held only of the one that parted are "
                                       "put right, and the program has the one they agree on.")
                        self.trial = again
                        continue
                self.parts, self.trial = was_parts, was_trial
            before, tests = each_test_in(self.parts.tests)
            self.parts.tests = "\n\n".join([*([before.strip()] if before.strip() else []), *(f"{text};" for n, text in tests if n != name)])
            self.trial = await self.tried(quiet=True)
            self._known.discard(name)
            self.work.asks(f"{check.claims.rstrip('.')}: is that what you want of it? {_first_up(parted.why)}", "what it does now")


    async def added_where_it_is_not(self, rules: list[str], words: str = "") -> None:
        """More of its rules: nothing written where the program already holds to them, and nothing kept that leaves it worse
        than it was. LIVE 24 November 2026 a program at 18 of 18 had a rule built in that it already held to, and was at 14."""
        was, self._known = self.parts.copy(), set()
        before = await self.tried(what="Trying it with the tests of what is next")
        wrong = self._wrong(before)
        self.trial = before
        self.has += [rule for rule in rules if rule not in self.has]
        # A test that holds whatever happens says nothing of whether it does, and neither does one that is not there.
        shown = {r.name for r in before.rules if r.ok and r.name not in before.hollow}
        if rules and not words and not before.failing() and all(rule in shown for rule in rules):
            self.work.says("It does that already.")
            return
        await self.added(rules, words)
        known = set(self._known)
        await self.mended()
        self._known |= known
        if self._wrong(self.trial) > wrong:
            self.work.says(f"What was built in left it worse ({len(self.trial.failing())} things fail, and {len(before.failing())} did), so it is as it was before.")
            tests, cases = self.parts.tests, self.parts.cases
            self.parts = was
            self.parts.tests, self.parts.cases = tests, cases
            self.trial = await self.tried(what="Trying it as it was")

    async def gone_on_with(self) -> None:
        """A program as it was kept: what fails of it mended, and what of it was not built yet built. One kept as it was
        designed, before any of it was written, is built from its design. An app that keeps things is read again from what
        was asked and written whole by its kit, whatever was mended in it before."""
        if not (self.parts.functions or self.parts.text.strip()):
            await self.built()
            return
        if (kit := self._on_a_kit_of_its_own()) is not None and self.design is not None:
            again = await self._on_a_kit(self.design, kit_named("records") or kit if kit.of == "app" else kit)
            if again.course:
                self.design = again
            await self.built()
            return
        await self.asks_of_the_whole_let_go()
        if await self._as_far_as_it_goes():
            return
        await self.mended()
        await self.built()

    async def _as_far_as_it_goes(self) -> bool:
        """Whether it is as far as it goes as it is made, said where it is: it was gone on with before from just where it stands,
        nothing came of that, and writing it whole again, from everything tried for what fails, is not better either. Going on
        again would go round again. LIVE 29 November 2026 a hedgehog game was gone on with for two days, and each time a test was
        written, the mend tried the time before was tried, it was put back, and it was made again, 28 checks holding each time."""
        was = self.came_from
        if not was or was.get("code") != _sha(self.parts.code()) or int(was.get("again") or 0) < 1:
            return False
        # A program left by another engine is tried by this one as it was left, and gone on with where it fails otherwise: what
        # the engine can do now may be what it could not. Where it fails just as it did, what changed in the engine does not reach
        # what fails of it, and going on would go round again. LIVE 5 December 2026 every change to the engine reopened every
        # program left as far as it goes: Hedgehog Hill was gone on with 35 times in ten days, a dinner planner 36, each going on
        # costing her a quarter of an hour, and neither held one check more for it.
        self.trial = await self.tried(what="Trying it as it was left")
        failing = sorted(r.name for r in self.trial.failing())
        if not failing or failing != sorted(was.get("failing") or []):
            return False
        if was.get("rewritten") != was.get("code"):
            self._rewritten = str(was.get("code"))
            if await self._written_whole_again():
                return False
        self.at_its_end = True
        holds = len(self.trial.passing())
        tried = [f"{name}: {self._tried_for[name][-1]}" for name in failing if self._tried_for.get(name)]
        self.work.says(f"This is as far as I can take it as it is made: {holds} of its {holds + len(failing)} checks hold, going on with it "
                       "last time changed nothing, and writing it whole again was not better. Still not so: " + "; ".join(failing)[:600] + "."
                       + (" What I tried for them: " + " ".join(tried)[:700] if tried else ""))
        return True

    async def coded(self, rules: list[str]) -> None:
        design = self.design
        assert design is not None
        if design.course:
            # A game on a kit is written from its course, by the system: what more its rules ask is built in as any rule is.
            kit = next((k for name in design.pieces if (k := kit_named(name))), None) or kit_named("side")
            assert kit is not None
            self.parts.functions = kit.written(design.course)
            self.work.says(f"It is built on the {kit.name} kit, from its course: {kit.said(design.course)}.")
            self.work.wrote("rules", self.parts.code(), "javascript")
            return
        if design.kind in {"site", "tool"}:
            what = "its page" if design.kind == "site" else f"it, in {self.language().name}"
            self.work.step(f"Writing {what}")
            said = await self.write("Say in a sentence or two how you will do it, then write "
                                    f"{'the body of the page, whole' if design.kind == 'site' else 'the whole file'}, in one block.",
                                    CODE_TOKENS, given=self._given())
            # What she says of it is said where it is taken in, once.
            self._written(said, what)
            return
        first = "" if len(rules) == len(design.rules) else "Only these of its rules are built now:\n" + "\n".join(f"- {r}" for r in rules) + "\n\n"
        # What it is written to pass is in front of whoever writes it: the names its tests use for its controls and its state
        # are the names it is to have. Measured over three makings on 28 November 2026, nine tenths of their time went to
        # mending, much of it what was written with names its tests did not use, for the tests had been written and never shown.
        first += self._its_tests(rules)
        first += await self._how_to_build(rules)
        functions = "initial, update, score, over and hud" if design.kind == "game" else "initial and update"
        earlier = await asyncio.to_thread(functions_like, design.functions, self.folder.parent, kind=design.kind, but=self.folder)
        if earlier:
            self.work.says(f"Starting from {len(earlier)} functions of earlier programs whose checks held.")
            first += "Functions that worked in earlier programs of hers, to start from where they fit:\n```js\n" + ",\n\n".join(earlier) + "\n```\n\n"
        self.work.step("Writing its rules: how it begins and what each event does")
        said = await self.write(f"{first}Say in a sentence or two how you will do it, then write {functions}, as one JavaScript object in "
                                "one block: `({ ... })`. How it is shown is written after.", CODE_TOKENS, given=self._given())
        self._written(said, "rules")
        which = "draw" if design.kind == "game" else "view"
        self.work.step("Writing how it looks")
        said = await self.write(f"{first}Its rules are written:\n```js\n{self.parts.code()}\n```\n\n"
                                f"Say in a sentence how it will look, then write {which}, as one JavaScript object in one block: "
                                f"`({{ {which}(s, {'g' if which == 'draw' else 'ui'}) {{ ... }} }})`. It is to look finished.", CODE_TOKENS, given=self._given())
        self._written(said, "looks")

    async def added(self, rules: list[str], words: str = "") -> None:
        """More of its rules, built into the program as it stands."""
        design = self.design
        assert design is not None
        self.work.step("Building in: " + "; ".join(rules)[:160] if rules else "Changing it to what you said")
        told = (("\nTo be built in now:\n" + "\n".join(f"- {rule}" for rule in rules)) if rules else "") + (f"\nThey said: {words}" if words else "")
        told += f"\n{self._its_tests(rules)}" if rules else ""
        said = await self.write(f"It is written as:\n```\n{self.parts.code()}\n```\n{told}\n\n"
                                f"Say in a sentence or two what you change, then {self._how_to_change()}.", CODE_TOKENS, given=self._given())
        self._written(said, "what changed" if self.parts.functions else "it")

    def _its_tests(self, rules: list[str]) -> str:
        """The tests of these rules, as what is written is to pass them, with the labels they find its controls by; "" where
        there are none. MEASURED 29 November 2026 over her apps: eleven of the Spanish trainer's failing tests looked for a field
        called "Add Word Input" or "Word Input", and the field it showed was called by its placeholder."""
        from core.making.trying import labels_worked

        tests = _tests_named(self.parts.tests, [*rules, *(f"{rule}{AGAIN}" for rule in rules)]) if self.parts.tests else ""
        if not tests.strip():
            return ""
        labels = labels_worked(tests) if self.design is not None and self.design.kind == "app" else []
        return (f"Its tests, which it is to pass:\n```js\n{tests[-14000:]}\n```\n"
                + (f"They find its controls by these labels, which are what its buttons say and its fields are called (aria-label): {', '.join(labels)}\n" if labels else "")
                + "\n")

    def _how_to_change(self) -> str:
        design = self.design
        assert design is not None
        if design.kind == "tool" and self.language().name == "python" and self.parts.text:
            return "write the functions you change or add, each whole, in one block; what you leave out stays as it is"
        if design.kind in {"site", "tool"}:
            return f"write {'the whole body of the page' if design.kind == 'site' else 'the whole file'} again, changed, in one block"
        return ("write the functions you change or add, each whole, as one JavaScript object in one block: `({ ... })`. What you leave out "
                "stays as it is")

    def _written(self, said: str, name: str, parts: Parts | None = None) -> list[str]:
        """What was written, taken into the program; the names of what changed."""
        design, parts = self.design, parts or self.parts
        assert design is not None
        self.work.says(_prose(said))
        code = _code(said)
        if design.kind in {"site", "tool"}:
            if design.kind == "tool" and self.language().name == "python" and parts.text:
                parts.text, changed = python_patched(parts.text, "\n\n".join(_blocks(said)))
            else:
                changed = ["it"] if code and code != parts.text else []
                parts.text = code or parts.text
            if design.kind == "tool" and self.language().name == "python":
                design.pieces += [name for name in used_in(parts.text, "python") if name not in design.pieces]
            self.work.wrote(name, parts.text, "html" if design.kind == "site" else self.language().name)
            return changed
        changed = []
        for block in _blocks(said):
            parts.functions, new = patched(parts.functions, block)
            changed += [name for name in new if name not in changed]
        for piece in used_in(assembled(parts.functions)):
            if piece not in design.pieces and BEFORE + piece not in parts.functions:
                design.pieces.append(piece)
        if changed:
            self.work.wrote(", ".join(c.removeprefix(BEFORE) for c in changed[:8]),
                            ",\n\n".join(parts.functions[c] for c in changed))
        return changed

    # ── 4. trying and mending ────────────────────────────────────────

    async def tried(self, parts: Parts | None = None, what: str = "Trying it", *, quiet: bool = False) -> Trial:
        self._on_its_day()
        design, parts = self.design, parts or self.parts
        assert design is not None
        if design.course and design.kind in {"app", "game"}:
            design = await self._as_its_kit_has_it(design, parts)
            if parts is self.parts:
                self.design = design
        if design.kind == "tool":
            trial = await try_tool(self.whole(parts), self.language(), [Case.model_validate(c) for c in parts.cases])
        else:
            # A page tried once is tried once: the same program, tests and pictures give the same trial, its chance begun from the
            # same seeds. Bryan, 29 November 2026: "How can we computationally get same output for less thermal". A round of
            # mending tried the same page as it began, again after keeping it, and again putting back its best, a browser each time.
            painted = self._painted_now()
            html = site_of(design, parts.text, tests=parts.tests) if design.kind == "site" else page_of(
                design, parts.code(), tests=parts.tests, painted=painted)
            key = _sha(html)
            if key not in self._tried_already:
                self._tried_already[key] = await try_page(html, self.folder / "trial.html", self.browser)
            trial = dataclasses.replace(self._tried_already[key], generic=list(self._tried_already[key].generic), rules=list(self._tried_already[key].rules),
                                        hollow=list(self._tried_already[key].hollow), never_ran=list(self._tried_already[key].never_ran))
            if design.kind == "game" and design.course and not trial.breaks():
                trial.generic = await self._as_she_plays_it(design, trial.generic)
        if design.kind in {"app", "game"}:
            trial.generic.append(self._read_as_written(parts.code()))
        gone = {f"({does})" for does in await self._dead_controls_go(trial.failing())}
        trial.generic = [r for r in trial.generic if not any(r.name.endswith(does) for does in gone)]
        if trial.hollow:
            # A test that holds where nothing happens says nothing of what happens, and one that fails there may.
            keep = set(trial.hollow)
            trial.rules = [r for r in trial.rules if r.name not in keep or not r.ok]
        if self.preview_only and design.kind in {"app", "game"} and parts.tests and not trial.breaks():
            environment = _sha(json.dumps([design.model_dump(), parts.tests, painted], sort_keys=True))
            self._note_sandbox_run(trial, environment, _sha(parts.code()))
        for r in trial.rules:
            (self._held_by if r.ok else self._failed_by).setdefault(r.name, set()).add(parts.code())
        if not quiet:
            # What the first few failing tests ran is shown with them, as printed while debugging; the rest are told by why alone.
            shown = {r.name for r in trial.rules if r.trace and not r.ok}
            shown = set(sorted(shown)[:TRACES_SHOWN])
            self.work.tried(what, [{**r.evidence(), **({"trace": list(r.trace[:8])} if r.name in shown else {})}
                                   for r in [*trial.generic, *trial.rules]])
        return trial

    async def _as_she_plays_it(self, design: Design, generic: list[Result]) -> list[Result]:
        """The checks her own board player settles by playing a game made on the board kit, in place of the page's
        (core/making/played_by_her.py): in the seconds it has, the page's rival gets a few moves into a large board, and a
        game won only by playing well looks like one that cannot be won. The checks as the page found them where the game is
        on another kit or her player cannot hold it. A course is played once."""
        from core.making.kits import GAME, game_course, kit_for

        kit = kit_for(design)
        if kit is None or kit.name != GAME:
            return generic
        try:
            course = game_course(design.course)
        except ValueError as why:
            logger.debug("the course is not one the board engine takes, so her player does not play it: %s", why)
            return generic
        key = _sha(json.dumps(course, sort_keys=True))
        if key not in self._played_already:
            from core.making.played_by_her import SECONDS, played_by_her, results_of

            test = await asyncio.to_thread(played_by_her, course, seconds=SECONDS)
            if test.gaps:
                logger.info("her own player does not play %s as it was made: %s", design.name, "; ".join(test.gaps))
            self._played_already[key] = results_of(test, course)
        found = self._played_already[key]
        settled = {r.name for r in found}
        return [r for r in generic if r.name not in settled] + list(found)

    async def what_else_it_could_be(self, *, most: int | None, others: Sequence[dict[str, Any]] = (), record: Record | None = None,
                                    chance: random.Random | None = None, within_s: float | None = None,
                                    stop: Callable[[], bool] | None = None) -> list[tuple[Change, Trial]]:
        """What else the program made on a kit could be, each tried as it is (F26): what it is made of changed in one part, as
        its kit's shape and the other things she has made on the kit allow (core/making/what_else_it_could_be.py), and each
        tried on its page and, for a game, by her own player, until ``most`` are tried, ``within_s`` has gone or ``stop`` says
        to (somebody's work waits). Whether one
        holds is whether every check of any program on its kit holds. What came of each kind of change is kept in ``record``,
        or where none is given in what she keeps of what has worked, which then says which kinds she tries first. Nothing
        where it is not made on a kit."""
        from threading import Event

        from core.making.kits import made_of_function
        from core.making.what_else_it_could_be import KEPT_AS, variants_of

        design = self.design
        kit = next((k for name in design.pieces if (k := kit_named(name))), None) if design is not None and design.course else None
        name = made_of_function(kit, design.course) if kit is not None else None
        if kit is None or name is None:
            return []
        kept = get_kept() if record is None else None
        if kept is not None:
            record = await asyncio.to_thread(Record.as_counted, kept.counted)
        assert record is not None
        shape = kit.shaped() if kit.shaped else kit.shape
        deadline = None if within_s is None else time.monotonic() + within_s
        abandoned = Event()

        def time_left() -> float | None:
            return None if deadline is None else deadline - time.monotonic()

        def stop_preparing() -> bool:
            remaining = time_left()
            return abandoned.is_set() or (remaining is not None and remaining <= 0)

        if within_s is not None:
            self.work.step("Preparing program variants")
        try:
            changes = await asyncio.to_thread(
                variants_of, shape, design.course, others, most=most,
                chance=chance or random.Random(_sha(self.asked)), record=record, stop=stop_preparing,
            )
        finally:
            abandoned.set()
        out: list[tuple[Change, Trial]] = []
        for attempt, change in enumerate(changes, start=1):
            remaining = time_left()
            if (stop is not None and stop()) or (remaining is not None and remaining <= 0):
                break
            parts = self.parts.copy()
            parts.functions[name] = kit.written(change.course)[name]
            if within_s is not None:
                self.work.step(f"Testing program variant {attempt} of {len(changes)}")
            budget = asyncio.timeout(remaining)
            try:
                async with budget:
                    trial = await self.tried(parts, f"Trying what else it could be: {change.said()}", quiet=True)
            except TimeoutError:
                if not budget.expired():
                    raise
                self.work.step("Variant trial reached its time limit")
                break
            held = trial.generic_verdict()
            if held is not None:
                record.came_of(change.kind, held)
                if kept is not None:
                    await asyncio.to_thread(kept.tried, KEPT_AS.format(change.kind), kept=held)
            out.append((change, trial))
        if kept is not None and any(trial.generic_verdict() is not None for _, trial in out):
            await asyncio.to_thread(kept.keep)
        return out

    async def _as_its_kit_has_it(self, design: Design, parts: Parts) -> Design:
        """A program on a kit whose data her model changed, as that data now says: the kit takes the change, a field called
        something else is called so in every rule that read it, and the design follows, its state begun from it with one of
        each thing it keeps and an app's controls the kit's. The design as it was where nothing of its data changed, or the
        change cannot be taken. LIVE 5 December 2026: her model renamed a ride's fields in the engine's data, the design's
        example rides kept the old names, and the cycling log showed "undefined" where every check of an app had held."""
        from core.making.kits import (
            examples_of,
            made_of_as_changed,
            made_of_function,
            what_it_begins_as,
        )

        kit = next((k for name in design.pieces if (k := kit_named(name))), None)
        name = made_of_function(kit, design.course) if kit is not None else None
        if kit is None or name is None or parts.functions.get(name) in (None, kit.written(design.course)[name]):
            return design
        changed = made_of_as_changed(kit, design.course, parts.functions[name])
        if changed is None:
            return design
        data, names = changed
        parts.functions[name] = kit.written(data)[name]
        state = await what_it_begins_as(design.model_copy(update={"state": {}, "course": data}), parts.code(), self.browser)
        if not state:
            return design
        # Said of the program as it stands, and not of each way of changing it that is tried. LIVE 5 December 2026 it was said
        # twelve times in a minute of a reading log, once for each small edit tried. A change that is kept is said the next
        # time the program is tried, for its design is the one that follows it then.
        if names and parts is self.parts:
            self.work.says("What it is made of was changed: " + "; ".join(f"{a} is called {b}" for a, b in names.items())
                           + ", in every rule that read it too.")
        controls = [Control(**c) for c in kit.controls(data)] if kit.of == "app" else design.controls
        return design.model_copy(update={"course": data, "state": {**state, **examples_of(kit, data)}, "controls": controls})

    def _note_sandbox_run(self, trial: Trial, environment: str, candidate: str) -> None:
        checks = tuple(
            (result.name, verdict) for result in trial.rules
            if (verdict := result.verdict) is not None and not result.broke and result.name not in trial.hollow
        )
        if not checks or len({name for name, _ in checks}) != len(checks):
            return
        run = CheckRun(environment, candidate, checks)
        trial.observed_run = run
        if environment in self._play_baselines:
            return
        if len(self._play_baselines) >= 32:
            self._play_baselines.pop(next(iter(self._play_baselines)))
        self._play_baselines[environment] = run

    def _sandbox_progress(self) -> MatchedProgress | None:
        current = self.trial.observed_run
        if current is None or self.design is None:
            return None
        environment = _sha(json.dumps([self.design.model_dump(), self.parts.tests, self._painted_now()], sort_keys=True))
        if current.environment != environment or current.candidate != _sha(self.parts.code()):
            return None
        initial = self._play_baselines.get(current.environment)
        if initial is None:
            return None
        try:
            return MatchedProgress(initial, current)
        except ValueError:
            return None

    async def mended(self) -> None:
        """What fails, handed back with the code, as long as that gains; then a doubt of the tests that still fail."""
        # Imported here: its package takes a tenth of a second to import (MEASURED 29 November 2026), and nothing else in
        # this module needs it.
        from core.consciousness.her_model_state import her_state_asked_for
        from core.consciousness.her_model_state import kept as kept_with_what_came_of_it

        assert self.design is not None
        self.trial = await self.tried()
        self._known = set()
        nothing_gained = doubted = rewritten = 0
        put_right = False
        while self.trial.failing():
            failing = self.trial.failing()
            # A test that asks for what there is not is a test to be put right, and no fault of the program's.
            amiss = [r for r in failing if r.the_test]
            if amiss and self._tests_of_nothing_asked_let_go(amiss):
                self._known = set()
                self.trial = await self.tried(what="Trying it without the tests of nothing its design asks")
                continue
            if amiss and not put_right:
                put_right = True
                if await self._tests_read_again(amiss):
                    self._known = set()
                    self.trial = await self.tried(what="Trying it, with the tests put right")
                    continue
            if await self._left_over_taken_out():
                continue
            if await self._presses_put_right(failing):
                continue
            if await self._contradictions_read(failing):
                continue
            if nothing_gained >= (GAINED_NOTHING if any(not r.ok for r in self.trial.generic) else 1):
                if doubted or self.design.kind == "site" or not [r for r in self.trial.rules if not r.ok]:
                    # What mending a part at a time does not reach may be how the whole of it is made: written whole again, kept where
                    # less fails, before what still fails is left.
                    if rewritten < WHOLE_AGAIN:
                        rewritten += 1
                        if await self._written_whole_again():
                            nothing_gained, self._known = 0, set()
                            continue
                    break
                doubted = 1
                if await self._what_a_mend_broke_read(self.trial.failing()):
                    nothing_gained, doubted, self._known = 0, 0, set()
                    continue
                if await self._readings_settled([r for r in self.trial.rules if not r.ok]):
                    nothing_gained, doubted, self._known = 0, 0, set()
                    self.trial = await self.tried(what="Trying it, read as its design means")
                    continue
                if not await self._tests_read_again([r for r in self.trial.rules if not r.ok]):
                    break
                nothing_gained = 0
                self._known = set()
                self.trial = await self.tried(what="Trying it, with the tests read again")
                continue
            # What is so of any program is no test of hers that may be the one that is wrong: a mend that puts that right, and
            # something else, is found by searching before a second test of anything is written.
            if await self._a_searched_mend(failing, of_any_program=True):
                nothing_gained = 0
                continue
            if await self._tested_again(failing):
                continue
            if await self._the_ways_that_keep_most_first(failing):
                nothing_gained = 0
                continue
            # Her model's state as it wrote the mend is kept with whether the mend, as written, made less wrong: from that
            # record she may learn to read, in her model's own state, what will come of what it writes
            # (core/consciousness/her_model_state.py).
            began, first = time.monotonic(), self._first_to_mend(failing)
            with her_state_asked_for() as her_state:
                parts = await self._a_mend(failing, warm=0.2 + 0.3 * nothing_gained)
            way = "with her sources" if rule_of(first[0].name) in self._consulted_by and 0.2 + 0.3 * nothing_gained > 0.2 else "written by her model"
            if parts is None:
                nothing_gained += 1
                await self._attempted(way, failing, kept=False, began=began)
                continue
            trial = await self.tried(parts, "Trying the mend")
            before, after = self._wrong(self.trial), self._wrong(trial)
            await kept_with_what_came_of_it("a mend", her_state.get("state"), after < before, program=self.design.kind,
                                            failing_before=len(failing), failing_after=len(trial.failing()))
            if after >= before and (better := await self._the_best_of(parts, before)) is not None:
                parts, trial = better
                after = self._wrong(trial)
            await self._attempted(way, failing, kept=after < before, began=began, says=self._said_of_it,
                            broke=[r.name for r in trial.failing() if r.name not in {f.name for f in failing}])
            if way == "with her sources":
                await self._sources_came_to(first[0], kept=after < before)
            if after < before:
                self.work.says(f"Kept: {len(failing)} things failed before it and {len(trial.failing())} do now"
                               + (", and what was underneath them is put right." if len(trial.failing()) >= len(failing) else "."))
                self.parts, self.trial, nothing_gained = parts, trial, 0
                await self._remembered(failing, self._said_of_it, "written again")
                await self.kept()
            else:
                nothing_gained += 1
                self._note_near(parts, trial, self._said_of_it)
                self.work.says(f"Not kept: {len(failing)} things failed before it and {len(trial.failing())} after.")
                came = (f"{len(failing)} failed before it and {len(trial.failing())} after"
                        + (f", and these that held then failed: {', '.join(sorted(r.name for r in trial.failing() if r.name not in {f.name for f in failing}))[:240]}"
                           if any(r.name not in {f.name for f in failing} for r in trial.failing()) else ""))
                # Code that none of the tests it was for runs cannot mend them, whatever it says (core/making/investigating.py).
                unrun = not_run_by(self.parts.functions, parts.functions, trial.rules, [r.name for r in first])
                if unrun is not None:
                    changed, run = unrun
                    came += f"; it changed {', '.join(changed)}, and none of the tests it was for ran any of that: they ran {', '.join(run)}"
                    self.work.investigated("Did the code the mend changed run in the tests it was for?",
                                           "which of the program's own functions each of those tests ran, tried with the mend",
                                           f"No. It changed {', '.join(changed)}, and they ran only {', '.join(run)}. The next mend is told so.")
                for r in failing:
                    self._tried_for.setdefault(r.name, []).append(f"{self._said_of_it[:280]} (not kept: {came})")

    async def _the_ways_that_keep_most_first(self, failing: list[Result]) -> bool:
        """The ways of mending that cost little, the one that has kept most for the time it takes against this sort of failure
        first (core/making/what_has_worked.py); whether one was kept. Bryan, 29 November 2026: the mends kept and not kept are
        a chance to learn what works and what does not. MEASURED that day over her kept works: a search kept 21% of what it
        tried in 20 seconds, small edits 8% in 71, and her model's mends 11% in 85."""
        assert self.design is not None
        ways = {"searched": self._a_searched_mend, "her own": self._her_own_mend, "small edits": self._small_edits,
                "what its kit works out": self._worked_out_by_its_kit}
        for way in await asyncio.to_thread(get_kept().first_ways, self.design.kind, self._against(failing), list(ways)):
            began, looked = time.monotonic(), self._looked_for()
            kept = await ways[way](failing)
            # A way that had been tried on this code already (searched with these tests, or guessed at) did nothing, and is no try of it.
            if self._looked_for() != looked:
                await self._attempted(way, failing, kept=kept, began=began)
            if kept:
                return True
        return False

    def _looked_for(self) -> tuple[int, int, int]:
        """How many ways the program has been searched, looked at by her own Python, and guessed at: what grows when one of them is tried."""
        return len(self._searched), len(self._looked_at), len(self._guessed_at) + len(self._kit_worked_for)

    def _against(self, failing: list[Result]) -> str:
        """The sort of failure mended first: a check of any program by its name; any rule of its own as one."""
        first = self._first_to_mend(failing)
        return first[0].name if first and first[0] in self.trial.generic else "a rule of its own"

    def _read_as_written(self, code: str) -> Result:
        """What its code says as it is written, read from its tree without running it (core/making/wrong_as_written.py): once for
        each version of it."""
        key = _sha(code)
        if key not in self._as_written:
            found = taken_by_the_places_of_another(code)
            self._as_written[key] = Result(AS_WRITTEN, not found, "; ".join(found)[:600])
        return self._as_written[key]

    async def _attempted(self, way: str, failing: list[Result], *, kept: bool, began: float, says: str = "", broke: Iterable[str] = ()) -> None:
        """A way of mending tried, kept with how it went, for every program after (core/making/what_has_worked.py)."""
        first = self._first_to_mend(failing)
        if self.design is None or not first:
            return
        get_kept().attempted(kind=self.design.kind, way=way, against=self._against(failing), kept=kept, seconds=time.monotonic() - began,
                             why=f"{first[0].name}: {first[0].why}", says=says, broke=list(broke))
        await asyncio.to_thread(get_kept().keep)

    async def _sources_came_to(self, failing: Result, *, kept: bool) -> None:
        """Whether a mend written with what her sources said of a failure was kept: each question each source answered is kept
        with that, so that the questions that helped are asked again of failures like it."""
        consulted = self._consulted_by.get(rule_of(failing.name))
        if consulted is None or self.design is None:
            return
        for said in {(s.question, s.source): s for s in consulted.said}.values():
            get_kept().asked(kind=self.design.kind, why=f"{failing.name}: {failing.why}", question=said.question or "what would you advise",
                             source=said.source, helped=kept)
        await asyncio.to_thread(get_kept().keep)

    async def _readings_settled(self, failing: list[Result]) -> bool:
        """Where tests of its rules and the program read the design two ways, and mends of the program to the tests' way have not
        been kept, how the design is to be read is settled by a third reading of it, one reading for all of them, and written
        into the design, so that its tests and its code are written to it from then on; each test that reads it otherwise is
        written to it, and where it is the program, the mend is told so. Whether anything was settled. LIVE 29 November 2026
        Fence Dash's tests put the squirrel's top on the fence and its program its middle, and each was mended to the tests'
        reading, and not kept, for an hour. Settled a rule at a time, the readings said its y was its bottom edge for one rule and
        its middle for the next, and no program could be written to both."""
        design = self.design
        assert design is not None
        held = dict(each_test_in(self.parts.tests)[1])
        stuck: list[Result] = []
        for r in failing:
            if (r.name in held and f"read so: {rule_of(r.name)[:80]}" not in design.means and len(self._tried_for.get(r.name, [])) >= 2
                    and len(stuck) < AT_ONCE):
                stuck.append(r)
        if not stuck:
            return False
        self.work.step("Settling how its design is read: " + "; ".join(dict.fromkeys(rule_of(r.name) for r in stuck))[:160])
        ran = list(dict.fromkeys(name for r in stuck for name in r.ran if name in self.parts.functions and name != "initial"))
        code = "\n\n".join(self.parts.functions[name] for name in ran[:5]) or self.parts.code()[-6000:]
        told = "\n\n".join(f"Test {n}, of the rule \u201c{rule_of(r.name)}\u201d:\n```js\n{held[r.name]}\n```\nIt fails: {r.why[:600]}\n"
                            f"Mends of the program to its way, not kept: {'; '.join(self._tried_for.get(r.name, [])[-2:])[:400]}" for n, r in enumerate(stuck, 1))
        got = await self.ask(f"{design.said()}\n\n{told}\n\nThe program, where these tests ran it:\n```js\n{code}\n```\n\nThese tests and the program read "
                             "the design two ways. How is the design to be read, one way for all of them?", Settled, 700)
        if not isinstance(got, Settled) or not got.reading.strip():
            return False
        reading = " ".join(got.reading.split())[:400]
        for r in stuck:
            design.means[f"read so: {rule_of(r.name)[:80]}"] = reading
        reads = list(got.tests_that_read_it_so) + [True] * (len(stuck) - len(got.tests_that_read_it_so))
        otherwise = [r for r, so in zip(stuck, reads, strict=False) if not so]
        self.work.says(f"How its design is read, settled: {reading}" + (f" {len(otherwise)} of its tests are written to that." if otherwise else "")
                       + (" The program is mended to that." if not got.the_program_reads_it_so else ""))
        settled = False
        for result in otherwise:
            said = await self.write(f"{_HOW_TESTS[design.kind]}\n\nA test of one rule:\n```js\n{held[result.name]}\n```\nThe design means: {reading}\n"
                                    "The test reads it otherwise. Write the test again, to what the design means, in one block.", A_TEST, given=self._given())
            new = each_test_in(_code(said))[1] if "```" in said else []
            if new and new[0][1] != held[result.name]:
                before, tests = each_test_in(self.parts.tests)
                held[result.name] = _named(new[0][1], result.name)
                self.parts.tests = "\n\n".join([*([before.strip()] if before.strip() else []), *(f"{text};" for _n, text in tests if _n != result.name),
                                                  f"{held[result.name]};"])
                self.corrected.add(result.name)
                settled = True
        if not got.the_program_reads_it_so:
            for result in stuck:
                self._diagnosed[result.name] = f"The design means: {reading[:500]}"
            settled = True
        return settled

    async def _written_whole_again(self) -> bool:
        """The program written whole again, its rules and then how it looks, from its design, its tests and what still fails of
        it; kept where less fails. Whether it was."""
        design = self.design
        assert design is not None
        if design.kind not in {"app", "game"} or not self.parts.functions:
            return False
        failing = self.trial.failing()
        self.work.step("Writing it whole again, from its design, its tests and what still fails")
        told = "\n".join(f"- {r.name}: {r.why[:300]}" for r in failing[:12])
        found = [f"- {r.name}: {self._diagnosed[r.name]}" for r in failing[:12] if r.name in self._diagnosed]
        told += "\nWhat you read the fault to be before, a view that nothing has checked:\n" + "\n".join(found) if found else ""
        tried = [f"- {r.name}: {attempt}" for r in failing[:12] for attempt in self._tried_for.get(r.name, [])[-2:]]
        told += "\nMends tried for these, and not kept:\n" + "\n".join(tried) if tried else ""
        tests = f"\nIts tests:\n```js\n{self.parts.tests[-14000:]}\n```\n" if self.parts.tests else ""
        functions = "initial, update, score, over and hud" if design.kind == "game" else "initial and update"
        which = "draw" if design.kind == "game" else "view"
        parts = self.parts.copy()
        said = await self.write(f"It is written as:\n```\n{self.parts.code()}\n```\n{tests}\nTrying it, these fail, and mending it a part at a time has "
                                f"not put them right:\n{told}\n\nSay in a few sentences what is wrong in how it is made, then write {functions} again, "
                                "with every function they call, as one JavaScript object in one block: `({ ... })`.", CODE_TOKENS, warmth=0.4, given=self._given())
        if not self._written(said, "its rules, written again", parts):
            return False
        said = await self.write(f"Its rules are written again:\n```js\n{parts.code()}\n```\n{tests}\nWhat failed:\n{told}\n\nSay in a sentence how it "
                                f"will look, then write {which} again, with every function it calls, as one JavaScript object in one block: "
                                f"`({{ {which}(s, {'g' if which == 'draw' else 'ui'}) {{ ... }} }})`. It is to look finished.", CODE_TOKENS, warmth=0.4, given=self._given())
        self._written(said, "how it looks, written again", parts)
        trial = await self.tried(parts, "Trying it written again")
        if self._wrong(trial) < self._wrong(self.trial):
            self.work.says(f"Kept: written again, {len(trial.failing())} things fail, and {len(failing)} did.")
            self.parts, self.trial = parts, trial
            await self.kept()
            return True
        self.work.says(f"Not kept: written again, {len(trial.failing())} things fail, and {len(failing)} did.")
        return False

    def _wrong(self, trial: Trial) -> tuple[int, float]:
        """How wrong a trial shows it, beside every check that any trial of it has got as far as."""
        self._known |= {r.name for r in [*trial.generic, *trial.rules]}
        return _how_wrong(trial, self._known)

    async def _tested_again(self, failing: list[Result]) -> bool:
        """A second test of each rule whose test fails, written apart from the first; whether there are any new. Where it
        holds, one of the two is wrong, and the first is read again before anything is mended to it. Where it fails too, the
        program is what is wrong, and a mend has to make both hold: much that is no mend at all will fit one test."""
        assert self.design is not None
        # A rule is tested again once, however often it is gone on with: LIVE 29 November 2026 a hedgehog game had four second
        # tests of one rule, one written each time it was gone on with, and every one failed as the first did.
        twice = self._twice | {rule_of(name) for name, _text in each_test_in(self.parts.tests)[1] if name.endswith(AGAIN)}
        rules = [r.name for r in failing if r in self.trial.rules and not r.the_test and not r.name.endswith((AGAIN, ANOTHER_WAY)) and r.name not in twice][:A_FEW_RULES]
        if self.design.kind not in {"app", "game"} or not rules:
            return False
        self._twice |= set(rules)
        self.work.step("Testing again, another way, what fails")
        said = await self.write(f"{_HOW_TESTS[self.design.kind]}\n\nWrite a test for each of these rules, as JavaScript, the tests alone and nothing of the "
                                "program:\n" + "\n".join(f"- {rule}" for rule in rules), min(TEST_TOKENS, 200 + 320 * len(rules)), warmth=0.7, given=self._given())
        first = dict(each_test_in(self.parts.tests)[1])
        new = []
        for (name, text), rule in zip(each_test_in(_code(said))[1], rules, strict=False):
            rule = name if name in rules else rule
            if " ".join(text.split()) != " ".join(first.get(rule, "").split()):
                new.append(_named(text, f"{rule}{AGAIN}"))
        if not new:
            return False
        was = self.parts.tests
        self.parts.tests = "\n\n".join([was, *(f"{text};" for text in new)])
        self.work.wrote("tests", "\n\n".join(new))
        trial = await self.tried(what="Trying it, with those tests too")
        # One that asks for what there is not says nothing of the program.
        odd = {r.name for r in trial.rules if r.name.endswith(AGAIN) and not r.ok and r.the_test}
        if odd:
            before, tests = each_test_in(self.parts.tests)
            self.parts.tests = "\n\n".join([*([before.strip()] if before.strip() else []), *(f"{text};" for name, text in tests if name not in odd)])
            trial.rules = [r for r in trial.rules if r.name not in odd]
        self._known = set()
        self.trial = trial
        holds = {rule_of(r.name) for r in trial.rules if r.ok and r.name.endswith(AGAIN)}
        parted = [r for r in trial.rules if not r.ok and r.name in holds]
        if parted:
            self.work.says("Two tests of the same rule part: one holds and one fails. The one that fails is read again before anything is mended to it: " + "; ".join(r.name for r in parted)[:300])
            if await self._tests_read_again(parted):
                self._known = set()
                self.trial = await self.tried(what="Trying it, with the tests put right")
        return True

    async def _a_searched_mend(self, failing: list[Result], *, of_any_program: bool = False) -> bool:
        """A mend found by searching, thousands of ways tried against its tests without her model; whether one was kept.
        ``of_any_program`` is for one that puts right something that is so of any program."""
        assert self.design is not None
        anywhere = {r.name for r in self.trial.generic if not r.ok and r.name in CHECKS_SEARCHED}
        if of_any_program and not anywhere:
            return False
        code = self.parts.code()
        python = self.design.kind == "tool" and self.language().name == "python"
        if not (python or self.design.kind in {"app", "game"}):
            return False

        browser_version = getattr(self.browser.browser if self.preview_only else self.browser, "version", "")

        def search_inputs() -> tuple[dict[str, float], str]:
            pays = {sort: get_kept().pays(sort) for sort in SORTS}
            # A learned change in ordering can change the finite set generated.
            # The candidate input includes the check's evidence, not just its name.
            document = [
                engine(), browser_version, self.preview_only, self.design.model_dump(mode="json"),
                self.whole(self.parts) if python else code,
                list(self.parts.functions), self.parts.tests, self.parts.cases,
                [dataclasses.asdict(result) for result in failing],
                [dataclasses.asdict(result) for result in self.trial.rules] if python else [],
                pays,
            ]
            return pays, hashlib.sha256(json.dumps(document, ensure_ascii=False).encode()).hexdigest()

        pays, signature = await asyncio.to_thread(search_inputs)
        attempt = signature, of_any_program
        if (attempt in self._searched or signature == self._exhausted_search
                or (not python and browser_version and signature == self.came_from.get("exhausted_search"))):
            return False
        self._searched.add(attempt)
        self.work.step("Searching the ways it could be changed, each tried against its tests")
        if python:
            found = await self._searched_as_python(code, pays)
        else:
            found = await search(self.design, code, self.parts.tests, failing, self.browser, self.folder / "searched.html",
                                 functions=list(self.parts.functions), pays=pays)
        if found.exhausted_without_mending:
            # Both callers searched the same candidates. Their acceptance
            # rules differ only if some change actually mended a check.
            if not python:
                self._exhausted_search = signature
        likely = [m for m in found.mends if could_be_believed(m)]
        if found.tried:
            self.work.says(f"Tried {found.says()}, without her model: {len(found.mends)} make something hold that failed"
                           + (f", and {len(likely)} of them leave the rest as it was." if found.mends else "."))
        before, had = self._wrong(self.trial), {r.name for r in failing}
        # What fails of a check of any program, more of it than did: a mend of one thing is not to be another of the same.
        amiss = {r.name: r.got for r in self.trial.generic if not r.ok}
        better: list[tuple[tuple[int, float], Parts, Trial, Any]] = []
        for mend in sorted(likely, key=lambda m: not is_believed(m, found))[:BELIEVED]:
            parts = self._with_code(made_python(code, mend.way) if python else made_with(code, mend.way))
            if parts is None:
                continue
            trial = await self.tried(parts, quiet=True)
            wrong, now = self._wrong(trial), {r.name for r in trial.failing()}
            # What two things bear out: two tests of the rule, or two things that failed and now hold.
            borne_out = is_believed(mend, found) or len({rule_of(name) for name in had - now}) > 1
            if of_any_program and not anywhere & (had - now):
                continue
            if any(not r.ok and r.got < amiss.get(r.name, r.got) for r in trial.generic):
                continue
            if wrong < before and not now - had and borne_out:
                better.append((wrong, parts, trial, mend))
            else:
                get_kept().tried(mend.way.sort, kept=False)
        # The best of them by what its checks show. What only fits its tests is told by a check that fails with it, a check of any
        # program or what its code as written says (core/making/wrong_as_written.py), and never by her model's word: Bryan, 30
        # November 2026, "The model shouldnt be directing any of this. And it shouldn't be the authority or deciding factor".
        best = min(better, key=lambda b: b[0]) if better else None
        if best is None:
            # What makes a rule that failed hold by every test of it and breaks what held is put by, to be read with what it broke.
            for mend in sorted((m for m in found.mends if m.breaks and m.way.sort != FORCED and not python),
                               key=lambda m: (not is_believed(m, found), len(m.breaks), -len(m.mends)))[:NEAR_TRIED]:
                parts = self._with_code(made_with(code, mend.way))
                if parts is not None:
                    self._note_near(parts, await self.tried(parts, quiet=True), mend.way.says)
            return False
        _how, self.parts, trial, mend = best
        get_kept().tried(mend.way.sort, kept=True)
        await self._remembered(failing, mend.way.says, mend.way.sort)
        self.work.says(f"Kept a mend she found by searching: {mend.way.says}. {len(failing)} things failed before it and {len(trial.failing())} do now.")
        self.trial = trial
        self.work.tried("Trying it with that", [{"name": r.name, "ok": r.ok, "why": r.why} for r in [*trial.generic, *trial.rules]])
        await self.kept()
        return True

    async def _searched_as_python(self, code: str, pays: dict[str, float]) -> Any:
        """A search of a tool in Python: of what was written of it, with the pieces it calls on above it and not changed."""
        from core.making.searching import Found

        cases = [Case.model_validate(c) for c in self.parts.cases]
        whole = self.whole(self.parts)
        if not whole.endswith(code):
            return Found()  # its pieces stand in the middle of it, and what is above them cannot be told from what is below
        lines = await lines_each_ran(whole, self.language(), cases)
        above = whole[: len(whole) - len(code)]
        found = await search_python(whole, cases, self.trial.rules, lines, above=above.count("\n"), pays=pays)
        found.mends = [dataclasses.replace(m, way=dataclasses.replace(m.way, start=m.way.start - len(above), end=m.way.end - len(above)))
                       for m in found.mends if m.way.start >= len(above)]
        return found

    async def _her_own_mend(self, failing: list[Result]) -> bool:
        """A mend she writes without her model, where one leaves less that fails; whether one was kept. Once for each state
        the program is in: what her own Python has to say of it does not change until it does."""
        assert self.design is not None
        code = self.parts.code()
        if self.design.kind == "site" or code in self._looked_at:
            return False
        self._looked_at.add(code)
        before, began, tried = self._wrong(self.trial), time.monotonic(), 0
        best: tuple[tuple[int, float], Parts, Trial, str, str] | None = None
        async for sort, says, parts in self._mends_of_her_own(failing):
            if tried == 0:
                self.work.step("Trying the mends her own Python writes, before her model is asked")
            tried += 1
            trial = await self.tried(parts, quiet=True)
            wrong = self._wrong(trial)
            # What was made to fit one case at a suspicious line may fit nothing else: it counts where it mends what broke, or more than one.
            fits = not sort.startswith(("template:", "ingredient:")) or len(failing) - len(trial.failing()) > 1 or any("Traceback" in r.why for r in failing)
            if wrong < (best[0] if best else before) and fits and not {r.name for r in trial.failing()} - {r.name for r in failing}:
                best = (wrong, parts, trial, says, sort)
            else:
                get_kept().tried(sort, kept=False)
            if time.monotonic() - began > OWN_S or (best is not None and not best[2].failing()):
                break
        if best is None:
            if tried:
                self.work.says(f"None of {tried} mends of her own left less wrong.")
            return False
        _wrong, self.parts, trial, says, sort = best
        get_kept().tried(sort, kept=True)
        await self._remembered(failing, says, sort)
        self.work.says(f"Kept a mend of her own, written without her model: {says}. {len(failing)} things failed before it and {len(trial.failing())} do now.")
        self.trial = trial
        self.work.tried("Trying it with that", [{"name": r.name, "ok": r.ok, "why": r.why} for r in [*trial.generic, *trial.rules]])
        await self.kept()
        return True

    async def _worked_out_by_its_kit(self, failing: list[Result]) -> bool:
        """An app that keeps things, tried on the engine (which keeps them as the records kit does) with each thing the engine
        can work out of what it keeps added to what it is made of (core/making/what_an_app_works_out.py ``workings``), and with
        nothing added, its program as the kit writes it from what it is made of. Whichever leaves least wrong is kept, where that
        is less than now; whether one was. Her model writes none of it.

        What is worked out is kept only where, of everything the engine can work out of what it keeps (what it works out already
        among them), it is what the words of a rule whose test it makes hold bear out most, and as much as her entailment reader
        holds anything to: a test that looks for a number holds of anything that shows it. Replayed on her kept cycling log, 5 and
        6 December 2026, the total of last month and then the total of all rides held a test of the total of last week that
        reckoned its two rides wrongly, and her reader bore all rides out of the previous week at +0.93, last week at +0.98.

        LIVE 5 December 2026 a reading log asked for "how many pages I've read this month" was built on the records kit, for her
        reader did not bear the total of this month out of so few words, and nothing it was made of could hold it. Her model's
        mends wrote the kit's view and figures over by hand."""
        from core.making import what_an_app_works_out as works_out
        from core.making.kits import ENGINE_APP, RECORDS, examples_of, what_it_begins_as

        design = self.design
        assert design is not None
        kit = next((k for name in design.pieces if (k := kit_named(name))), None)
        if kit is None or kit.name not in {RECORDS, ENGINE_APP.name} or not (design.course or {}).get("kinds") or self.browser is None:
            return False
        key = _sha(self.parts.code() + self.parts.tests)
        if key in self._kit_worked_for:
            return False
        self._kit_worked_for.add(key)
        kinds = [{"name": k["name"], "many": k["many"], "fields": [{"name": f["name"], "kind": f["kind"]} for f in k["fields"]]}
                 for k in design.course["kinds"]]
        self.work.step("Trying what the engine can work out of what it keeps, each against its tests")
        own = set(kit.written(design.course))
        tried: list[tuple[works_out.Working | None, Design, Parts, Trial]] = []
        for working in [None, *works_out.workings(kinds)]:
            data = works_out.with_working(design.course, working)
            if data is None:
                continue
            parts = self.parts.copy()
            parts.functions = {**{n: code for n, code in parts.functions.items() if n not in own}, **ENGINE_APP.written(data)}
            on_it = design.model_copy(update={"pieces": [ENGINE_APP.name], "used": ENGINE_APP.played, "course": data, "state": {}})
            begun = await what_it_begins_as(on_it, parts.code(), self.browser)
            if not begun:
                continue
            on_it = on_it.model_copy(update={"state": {**begun, **examples_of(ENGINE_APP, data)},
                                             "controls": [Control(**c) for c in ENGINE_APP.controls(data)]})
            self.design = on_it
            try:
                trial = await self.tried(parts, quiet=True)
            finally:
                self.design = design
            tried.append((working, on_it, parts, trial))
        # Weighed once every way has been tried, each beside every check any of them got as far as.
        wrong = [self._wrong(trial) for *_rest, trial in tried]
        before = self._wrong(self.trial)
        was_failing = {r.name for r in self.trial.rules if not r.ok}

        def now_held(trial: Trial) -> set[str]:
            # A test that sets a state and looks at what is shown holds where nothing happens, and is had as hollow where it holds.
            return {rule_of(name) for name in {*(r.name for r in trial.rules if r.ok), *trial.hollow} if name in was_failing}

        # Each rule a working makes hold is read against everything the engine can work out of what it keeps, what it works out
        # already among them: the working is the rule's only where it is what the rule bears out most.
        everything = works_out.workings(kinds)
        rules = {rule for working, *_rest, trial in tried if working is not None for rule in now_held(trial)}
        borne = await asyncio.to_thread(works_out.borne_by, dict.fromkeys(rules, everything)) if rules else {}
        most = {rule: max(borne[(rule, w.said)] for w in everything) for rule in rules} if borne else {}

        def bears(i: int) -> float:
            working = tried[i][0]
            if working is None:
                return 1.0
            return max((b for rule in now_held(tried[i][3]) if (b := borne.get((rule, working.said), -1.0)) >= most[rule]), default=-1.0) if borne else -1.0

        held = [i for i in range(len(tried)) if bears(i) >= works_out.HELD_AT_LEAST]
        best = min(held, key=lambda i: (wrong[i], -bears(i)), default=None)
        if best is None or wrong[best] >= before:
            unborne = sum(1 for i in range(len(tried)) if wrong[i] < before and i not in held)
            self.work.says(f"Tried {len(tried)} ways of it on the engine, with what it can work out of what it keeps and with nothing added: none left "
                           "less wrong" + (f" that what its rules say bears out ({unborne} did, of what no rule it held says)" if unborne else "")
                           + (", and her reader could not read whether its rules say it" if borne is None else "") + ".")
            return False
        working, on_it, parts, trial = tried[best]
        self.design, self.parts, self.trial = on_it, parts, trial
        self.work.happened("design", design=on_it.model_dump())
        self.work.says((f"It works out {working.said} as well" if working is not None else "It is written whole by its kit again, from what it is made of")
                       + f", on the engine: {len(failing)} things failed before and {len(trial.failing())} do now.")
        await self.kept()
        return True

    async def _small_edits(self, failing: list[Result]) -> bool:
        """Small edits her model thinks could be it, each a guess that is tried by itself and in twos; whether one was kept.
        A guess is a few words of hers and a second of the machine's, where a function written again is a minute or two."""
        from core.self_modification.code_that_looks_wrong import applied
        from core.self_modification.edits_her_model_proposes import (
            ProposedEdits,
            edits_from_proposals,
        )
        from core.self_modification.repairing_by_behaviour import _pairs

        assert self.design is not None
        code = self.parts.code()
        if self.design.kind == "site" or code in self._guessed_at:
            return False
        self._guessed_at.add(code)
        first = self._first_to_mend(failing)
        told = "\n".join(f"- {r.name}: {r.why}" for r in first)
        never = "\nWhile it was played, none of this of it ever ran:\n" + "\n".join(f"- {t}" for t in self.trial.never_ran) if self.trial.never_ran else ""
        never += _where_it_is_told(self.trial)
        numbered = "\n".join(f"{n:04d}: {line}" for n, line in enumerate(code.splitlines(), start=1))
        self.work.step("Asking what small edits could be it, and trying each")
        got = await self.ask(f"The program, its lines numbered:\n{numbered}\n\nTrying it, these fail:\n{told}{never}\n\nGive up to eight small edits, "
                             "each of which could by itself make one of these come right: the number of a line, the exact text there (old), and what "
                             "is to stand in its place (new). An empty old puts new before that line. They are guesses and each will be tried.",
                             ProposedEdits, EDITS_TOKENS, given=self._given())
        if not isinstance(got, ProposedEdits):
            return False
        guesses = [(s, s.edits) for s in edits_from_proposals(code, got)]
        before, best = self._wrong(self.trial), None
        began = time.monotonic()
        for suspicion, edits in [*guesses, *_pairs(guesses)]:
            if time.monotonic() - began > OWN_S or (best is not None and not best[2].failing()):
                break
            parts = self._with_code(applied(code, edits))
            if parts is None:
                continue
            trial = await self.tried(parts, quiet=True)
            wrong = self._wrong(trial)
            if wrong < (best[0] if best else before):
                best = (wrong, parts, trial, suspicion.why)
        if best is None:
            self.work.says(f"None of {len(guesses)} small edits left less wrong.")
            return False
        _wrong, self.parts, trial, why = best
        await self._remembered(failing, why, "small edit")
        self.work.says(f"Kept a small edit: {why} {len(failing)} things failed before it and {len(trial.failing())} do now.")
        self.trial = trial
        self.work.tried("Trying it with that", [{"name": r.name, "ok": r.ok, "why": r.why} for r in [*trial.generic, *trial.rules]])
        await self.kept()
        return True

    @staticmethod
    def _what_pays_first(mends: Iterable[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
        """Her own mends, the sorts that have been kept oftenest first, and otherwise in the order they come."""
        return sorted(mends, key=lambda mend: -get_kept().pays(mend[0]))

    async def _remembered(self, failing: list[Result], says: str, sort: str) -> None:
        """A mend that was kept, for the next program a failure like it is met in."""
        assert self.design is not None
        worst = max(failing, key=lambda r: _how_much_is_wrong([r]))
        get_kept().mended(kind=self.design.kind, failing=[r.name for r in failing], why=f"{worst.name}: {worst.why}", says=says, sort=sort)
        await asyncio.to_thread(get_kept().keep)

    def _with_code(self, code: str) -> Parts | None:
        """The program with its code as it is written here; None where that is not the same functions."""
        assert self.design is not None
        parts = self.parts.copy()
        if self.design.kind in {"tool", "site"}:
            parts.text = code
            return parts
        parts.functions = patched({}, code)[0]
        return parts if set(self.parts.functions) <= set(parts.functions) else None

    async def _mends_of_her_own(self, failing: list[Result]) -> AsyncIterator[tuple[str, str, Parts]]:
        assert self.design is not None
        if self.design.kind != "tool":
            code = assembled(self.parts.functions)
            for sort, says, changed in await asyncio.to_thread(lambda: self._what_pays_first(islice(own.of_its_shapes(code, ".js"), own.MOST))):
                parts = self._with_code(changed)
                if parts is not None:
                    yield sort, says, parts
            return
        language = self.language()
        if language.name != "python":
            return
        text = self.parts.text
        told = "\n".join(r.why for r in failing)
        shapes = await asyncio.to_thread(lambda: self._what_pays_first(islice(chain(own.missing_imports(text, told), own.of_its_shapes(text, ".py")), own.MOST)))
        for sort, says, changed in shapes:
            parts = self.parts.copy()
            parts.text = changed
            yield sort, says, parts
        cases = [Case.model_validate(c) for c in self.parts.cases]
        ok = [r.ok for r in self.trial.rules]
        if len(ok) != len(cases) or all(ok):
            return
        whole = self.whole(self.parts)
        lines = await lines_each_ran(whole, language, cases)
        # What stands above what was written of it, the pieces it calls on, is not what is wrong with it.
        above = whole[: whole.rfind(text[-200:])].count("\n") - text[: max(0, len(text) - 200)].count("\n") if whole != text else 0
        ranked = own.ran({str(i): ran for i, ran in enumerate(lines) if not ok[i]}, {str(i): ran for i, ran in enumerate(lines) if ok[i]}, after=above)
        error = next((m.group(1) for r in failing if (m := re.search(r"\b([A-Z][A-Za-z]+(?:Error|Exception))\b", r.why))), "")
        bundled = whole[: len(whole) - len(text)] if whole.endswith(text) else ""
        for sort, says, changed in await asyncio.to_thread(lambda: list(islice(own.of_its_lines(whole, ranked[:12], error), own.MOST))):
            if bundled and not changed.startswith(bundled):
                continue
            parts = self.parts.copy()
            parts.text = changed[len(bundled):] if bundled else changed
            if whole != text and not bundled:
                continue  # its pieces stand in the middle of it, and what is above them cannot be told from what is below
            yield sort, says, parts

    async def _the_best_of(self, mend: Parts, before: tuple[int, float]) -> tuple[Parts, Trial] | None:
        """A mend that gained nothing whole, taken apart: each function of it on its own over what gains, and the whole of it
        without each. A trial takes seconds where a mend takes a minute or two of her model's."""
        changed = [name for name, text in mend.functions.items() if self.parts.functions.get(name) != text]
        if not changed:
            return None
        if not 2 <= len(changed) <= 7:
            return await self._the_best_lines_of(mend, changed, before)
        self.work.says("Trying that mend a part at a time.")
        best: tuple[Parts, Trial] | None = None
        over = self.parts
        for name in changed:
            parts = over.copy()
            parts.functions[name] = mend.functions[name]
            trial = await self.tried(parts, quiet=True)
            if (wrong := self._wrong(trial)) < before:
                best, before, over = (parts, trial), wrong, parts
        for name in changed if len(changed) > 2 else ():
            parts = mend.copy()
            if name in self.parts.functions:
                parts.functions[name] = self.parts.functions[name]
            else:
                del parts.functions[name]
            trial = await self.tried(parts, quiet=True)
            if (wrong := self._wrong(trial)) < before:
                best, before = (parts, trial), wrong
        if best is not None:
            took = [name.removeprefix(BEFORE) for name in changed if best[0].functions.get(name) == mend.functions[name]]
            self.work.tried("Trying the part of it that gains: " + ", ".join(took)[:120],
                            [{"name": r.name, "ok": r.ok, "why": r.why} for r in [*best[1].generic, *best[1].rules]])
            return best
        return await self._the_best_lines_of(mend, changed, before)

    async def _the_best_lines_of(self, mend: Parts, changed: list[str], before: tuple[int, float]) -> tuple[Parts, Trial] | None:
        """A mend that gained nothing whole or a function at a time, taken apart by the places in each function it changed: each
        place taken where, with those taken before it, it leaves less wrong. MEASURED 29 November 2026 over her kept works: 182 of
        205 mends her model wrote were not kept, and 138 of those left more failing than before, most often by rewriting a whole
        function to change a few lines of it. Each trial takes seconds; the change that was right is often in there."""
        likeliest = dict(where_the_fault_is(self.trial))
        places = [(name, place) for name in sorted(changed, key=lambda n: -likeliest.get(n, 0.0)) if name in self.parts.functions
                  for place in _places_changed(self.parts.functions[name], mend.functions[name])]
        new = [name for name in changed if name not in self.parts.functions]
        if not places or len(places) > LINES_AT_A_TIME:
            return None
        self.work.says(f"Trying that mend a change at a time: {len(places)} places it changed.")
        taken: dict[str, list[tuple[int, int, list[str]]]] = {}
        best: tuple[Parts, Trial] | None = None
        for name, place in places:
            parts = (best[0] if best else self.parts).copy()
            for added in new:  # what is new to it is had with whatever calls it
                parts.functions.setdefault(added, mend.functions[added])
            parts.functions[name] = _with_places(self.parts.functions[name], [*taken.get(name, []), place])
            trial = await self.tried(parts, quiet=True)
            if (wrong := self._wrong(trial)) < before:
                best, before = (parts, trial), wrong
                taken.setdefault(name, []).append(place)
        # Where no place gains by itself, each is left out of the whole of it in turn: one place that breaks what the rest put right.
        for left in (places if best is None and len(places) > 1 else []):
            parts = mend.copy()
            for name in {n for n, _p in places}:
                parts.functions[name] = _with_places(self.parts.functions[name], [p for n, p in places if n == name and (n, p) != left])
            trial = await self.tried(parts, quiet=True)
            if (wrong := self._wrong(trial)) < before:
                best, before = (parts, trial), wrong
                taken = {"all but one": [p for _n, p in places if (_n, p) != left]}
        if best is not None:
            self.work.tried(f"Trying the places of it that gain: {sum(len(v) for v in taken.values())} of {len(places)}",
                            [{"name": r.name, "ok": r.ok, "why": r.why} for r in [*best[1].generic, *best[1].rules]])
        return best

    async def finished(self) -> None:
        """What a person would see is not finished (one thing over another, words cut off or hard to read, a window that
        scrolls sideways), measured in the page, and what using it as a person does shows, mended once, where that leaves less of
        it and breaks nothing. A game is only used: what it draws is not laid out as a page is."""
        assert self.design is not None
        if self.design.kind not in {"app", "site", "game"} or not self.parts.code().strip():
            return
        html = await asyncio.to_thread(self.page)
        before = await self._unfinished(self.parts, html=html)
        self.work.tried("How finished it looks", [{"name": found, "ok": False} for found in before] or [
            {"name": r.name, "ok": r.ok, "why": r.why} for r in self._in_page[_sha(html)]])
        if before:
            parts = await self._a_mend([Result(found, False, "seen in its window") for found in before], warm=0.2)
            if parts is not None:
                trial, after = await self.tried(parts, "Trying it with that mended"), await self._unfinished(parts)
                if len(after) < len(before) and self._wrong(trial) <= self._wrong(self.trial):
                    self.work.says(f"Kept: {len(before)} things looked unfinished and {len(after)} do now.")
                    self.parts, self.trial, before = parts, trial, after

    async def on_its_page(self, html: str) -> list[Result]:
        """What is seen of it as it stands on its own page, seen again where it changed after it was finished: what a build ends
        with is what was used. LIVE 6 December 2026 a plant keeper was used on its page at 03:21 and mended after it, and what
        it would have been kept as had not been used. If its page cannot be used, that check is still open."""
        assert self.design is not None
        if self.design.kind not in {"app", "site", "game"} or not self.parts.code().strip():
            return []
        digest = _sha(html)
        if digest not in self._in_page:
            try:
                await self._unfinished(self.parts, html=html)
            except Exception as why:  # noqa: BLE001 - the browser it is used in, not the program, failed; what it is kept as stands
                logger.warning("%s could not be used on its page: %s", self.design.name, why, exc_info=True)
                detail = f"It could not be used on its page as it ends ({type(why).__name__})."
                self.work.trouble(detail)
                result = Result("it was checked on its final page", False, detail, measured=False)
                self.work.tried("How finished it looks, as it ends", [result.evidence()])
                return [result]
            self.work.tried("How finished it looks, as it ends", [r.evidence() for r in self._in_page[digest]])
        return list(self._in_page[digest])

    async def _screens(self, design: Design | None = None) -> list[Any]:
        """What it looks like, as her eyes see it; ``design`` is it with another look, where it is not the one it has."""
        from core.making.her_view import as_she_saw_it, looked_at
        from core.making.pictures import as_data

        design = design or self.design
        assert design is not None
        pictures = await asyncio.to_thread(as_data, self.folder, design)
        return await as_she_saw_it(await looked_at(design, self.parts.code(), self.parts.tests, self.browser, pictures=pictures), self.eyes)

    def her_own(self) -> set[str]:
        """The rules of it that nobody asked for: those its design was given as what anybody would expect of a program of its kind,
        in no words of whoever asked (``Rule.of`` empty), and what her model would have changed of it as she looked at it, in a
        program made before 5 December 2026. Her model chose each of them; what anybody would expect of any finished program is
        her own checks of it.

        LIVE 5 December 2026 a cycling log circled for over an hour on "A week is defined as starting on Monday and ending on
        Sunday" and on keeping rides "in local storage", which nobody had asked for, while its own checks held 23 of 24."""
        design = self.design
        mine = {rule.says for rule in design.rules if not rule.of} if design is not None else set()
        return mine | {str(c).strip() for c in self.last_view.get("would_change") or []}

    async def _what_adds(self, asks: list[str], design: Design) -> list[str]:
        """Of what they asked, what the design made no rule of and that asks for something its rules do not already make so,
        with what it did make rules of. A design leaves out of its rules what is not a thing to be so of the program: LIVE 28
        November 2026 "could you finish it, so that everything in it works" was put in as a rule of two programs in their own
        words all the same, and the check written for it failed in both."""
        from core.understanding.carriers.finding import quoted_in

        left = [ask for ask in asks if not any(rule.of and (quoted_in(ask, rule.of) or quoted_in(rule.of, ask)) for rule in design.rules)]
        if not left:
            return asks
        read = await self.ask("A program's rules:\n" + "\n".join(f"- {rule.says}" for rule in design.rules)
                              + "\n\nAsked of it, with no rule of its own:\n" + "\n".join(f"{n}. {ask}" for n, ask in enumerate(left, 1))
                              + "\n\nFor each thing asked, in order: does it ask for something about the program that is not so already when "
                              "every one of its rules holds?", Adds, 200)
        adds = list(read.adds) if isinstance(read, Adds) else []
        if len(adds) != len(left):
            return asks  # not read: what was asked stays, as before
        whole = [ask for ask, more in zip(left, adds, strict=True) if not more]
        if whole:
            self.work.says("What is asked of all of it is what every check holding is, and no rule of its own: " + "; ".join(whole)[:400] + ".")
        return [ask for ask in asks if ask not in whole]

    async def asks_of_the_whole_let_go(self) -> None:
        """Rules a program was given in the words of what was asked, where what was asked is of the whole of it: let go of with
        their tests (_what_adds). A program made before 28 November 2026 may have one."""
        design = self.design
        if design is None:
            return
        verbatim = [rule.says for rule in design.rules if rule.of and rule.of == rule.says]
        if not verbatim:
            return
        others = design.model_copy(update={"rules": [rule for rule in design.rules if rule.says not in verbatim]})
        kept = set(await self._what_adds(verbatim, others))
        says = {said for said in verbatim if said not in kept}
        if not says:
            return
        before, found = each_test_in(self.parts.tests)
        self.parts.tests = "\n\n".join([*([before.strip()] if before.strip() else []), *(f"{text};" for name, text in found if rule_of(name) not in says)]).strip()
        design.rules = [rule for rule in design.rules if rule.says not in says]
        self.has = [rule for rule in self.has if rule not in says]
        self.trial = await self.tried(what="Trying it without rules for what was asked of all of it")
        await self.kept()

    async def her_own_that_do_not_hold_let_go(self) -> None:
        """What nobody asked of it (``her_own``) and does not hold once it has been mended, let go of, with its tests: what was asked
        and what any finished program is holds, and what her model chose to add to it is had only where it holds too. LIVE 28 November
        2026 a vocabulary trainer was held to "Fix the rendering bug where 'Add a New Word' and 'Start Quiz' buttons appear
        twice", which her eyes had seen and was not so, and it could never be done."""
        design = self.design
        if design is None:
            return
        failing = {rule_of(r.name) for r in self.trial.failing()}
        gone = [rule for rule in design.rules if rule.says in self.her_own() and rule.says in failing]
        if not gone:
            return
        says = {rule.says for rule in gone}
        before, found = each_test_in(self.parts.tests)
        self.parts.tests = "\n\n".join([*([before.strip()] if before.strip() else []), *(f"{text};" for name, text in found if rule_of(name) not in says)]).strip()
        design.rules = [rule for rule in design.rules if rule.says not in says]
        self.has = [rule for rule in self.has if rule not in says]
        self.work.says("What nobody asked of it and could not be made to hold, I let go: " + "; ".join(sorted(says))[:600] + ".")
        self.trial = await self.tried(what="Trying it without what I let go")
        await self.kept()

    async def looked_at_by_her(self) -> None:
        """Her own view of what she made: what she thinks of it as it looks and what works in it, in her words; and the words it
        opens with, said otherwise where she would say them otherwise, kept where every check that held still holds. What is changed
        of it and how it looks are not her model's to choose (core/making/her_view.py): what is measured to be unfinished is
        mended in ``finished``, and a program with no look of its own is given one by what is measured."""
        from core.making.her_view import her_view_of

        design = self.design
        if self.eyes is None or self.viewed or design is None or design.kind not in {"app", "site", "game"} or not self.parts.code().strip() or self.trial.breaks():
            return
        self.viewed = True
        code = hashlib.sha256(self.parts.code().encode("utf-8")).hexdigest()[:16]
        if self.last_view.get("code") == code:
            # LIVE 28 November 2026 she looked again, minutes after, at a dinner planner she had looked at, for its request was tried again.
            return
        self.work.step("Looking at it as somebody using it would")
        before = await self._screens()
        if not before:
            self.work.says("My eyes could not see it this time, so it is as it is.")
            return
        if not design.look.ground and design.kind in {"app", "site"}:
            before = await self._a_look_of_its_own(before)
        # She looks at it as somebody using it, not by its tests: what still fails is the mending's. LIVE 28 November 2026, given
        # them, she said each failing test again and did not see that no book could be added.
        finish = next((r for r in self.trial.generic if r.name == "nothing in it overlaps, is cut off or is hard to read"), None)
        measured = "" if finish is None else "nothing overlaps, is cut off or is hard to read" if finish.ok else finish.why
        view = await her_view_of(before, asked=self.asked, design=design, ask=self.ask, write=self.write, how=self.thinking, before=self.last_view,
                                 measured=measured)
        if view is None:
            return
        # The words it opens with are its design's, said otherwise where she would say them otherwise: no rule of its code makes them.
        # LIVE 29 November 2026 she would have put a hedgehog game's start in "four short, punchy beats", and that was built as a
        # rule of its drawing, which draws no start.
        about = " ".join(view.about.split()) if view.about.strip() and view.about.strip() != design.about.strip() else ""
        self.last_view = {"code": code, "thinks": view.thinks, **({"about": about} if about else {}), "came": "" if about else "nothing to change"}
        self.work.happened("her_view", thinks=view.thinks, works=view.works, looked_at=[s.caption for s in before],
                           saw=[{"caption": s.caption, "seen": s.seen[:900]} for s in before])
        if not about:
            return
        was = (self.parts.copy(), self.trial, design.model_copy(deep=True), list(self.has))
        design.about = about[:300]
        self.work.says(f"I would have it open with: {design.about}")
        self.trial = await self.tried(what="Trying it with the words I would have it open with")
        # They are had where nothing fails that did not, and her model is not asked whether it now reads better. Bryan, 30 November
        # 2026: "The model shouldnt be directing any of this. And it shouldn't be the authority or deciding factor."
        if {r.name for r in self.trial.failing()} - {r.name for r in was[1].failing()}:
            self.parts, self.trial, self.design, self.has = was
            self.last_view["came"] = "the words she would have it open with failed something, and were taken back"
            self.work.tried("As it was before", [{"name": r.name, "ok": r.ok, "why": r.why} for r in [*self.trial.generic, *self.trial.rules]])
            self.work.happened("her_view", thinks="", verdict="as it was")
            self.work.says("Something failed with the words I would have it open with, so it opens as it did.")
            await self.kept()
            return
        self.last_view["came"] = "built, and kept, for every check that held still holds"
        self.work.happened("her_view", thinks="", verdict="kept")
        # What she looked at is the code as it stands now.
        self.last_view["code"] = hashlib.sha256(self.parts.code().encode("utf-8")).hexdigest()[:16]
        await self.kept()

    async def _a_look_of_its_own(self, before: list[Any]) -> list[Any]:
        """A look of its own for a program that has none, chosen by what can be measured: of looks made as unlike each other as
        they can be, the one least like the one it has and the looks of her other programs, that every check it held still holds
        with (each colour of it stands out as the standard asks: core/making/design.py, tokens_of); the screens of what it is now.
        Bryan, 28 November 2026: "they dont all have to be generic ai looking builds"; and 30 November, her model is never the
        deciding factor. It chose among them before, by comparing screens two at a time, 11 of a dinner planner's 31 minutes."""
        from core.making.design import described, diverse_looks
        from core.making.her_view import CHANGES

        design = self.design
        assert design is not None
        mine, had = design.look, {r.name for r in self.trial.failing()}
        others = await asyncio.to_thread(_looks_of_her_others, self.folder)
        for look in diverse_looks(design.look, design.name, CHANGES - 1, apart_from=others):
            design.look = look.model_copy(update={"palette": mine.palette, "scene": mine.scene})
            trial = await self.tried(quiet=True)
            if {r.name for r in trial.failing()} <= had:
                self.trial = trial
                self.work.says(f"A look of its own, the least like the one it had and her other programs' that every check still holds with: "
                               f"{described(look)}.")
                self.work.happened("her_view", thinks=f"A look of its own: {described(look)}", verdict="kept")
                await self.kept()
                return await self._screens() or before
        design.look = mine
        return before

    async def _unfinished(self, parts: Parts, *, html: str | None = None) -> list[str]:
        from core.making.experiment_browser import ExperimentBrowser, open_trial
        from core.rebuilding.her_build_writes import governed
        from core.rebuilding.how_finished_it_is import what_is_unfinished
        from core.rebuilding.used_as_a_person_uses_it import a_webkit

        assert self.design is not None
        path = self.folder / "looked_at.html"
        if html is None:
            html = await asyncio.to_thread(self._page_for, parts)
        from core.runtime.task_ownership import drain_owned_awaitable

        try:
            write = await drain_owned_awaitable(
                asyncio.to_thread(governed, "write_text", path, html),
                name="WorkTrialPageWrite", owner="making.maker", allow_during_shutdown=True,
            )
            write.task.result()
            if write.cancellation is not None:
                raise write.cancellation
            open_document = functools.partial(
                open_trial, self.browser, source="making.maker.unfinished", timeout_ms=10_000,
            )
            # Her apps open in WebKit, and they are used there as well (core/rebuilding/a_mac_app_shell.swift).
            root = self.browser.root if self.preview_only else None
            game = self.design.kind == "game"
            async with a_webkit((lambda webkit: ExperimentBrowser(webkit, root)) if root is not None else None) as webkit:
                seen = await what_is_unfinished(path, browser=self.browser, open_document=open_document, used_for=USED_S, webkit=webkit, measured=not game)
            found = [*seen.found, *(f"the page says: {error}" for error in seen.errors)][:12]
            looks = [f for f in found if f not in seen.in_use]
            checks = [] if game and not looks else [Result(LOOKS, not looks, "; ".join(looks)[:400])]
            if seen.used or seen.in_use or seen.unchecked_use:
                details = seen.in_use + seen.unchecked_use
                complete = not seen.unchecked_use
                checks.append(Result(IN_USE, complete and not seen.in_use,
                                     ("; ".join(details) or "used: " + "; ".join(seen.used))[:400],
                                     measured=complete or bool(seen.in_use)))
            self._in_page[_sha(html)] = checks
            return found
        finally:
            deletion = await drain_owned_awaitable(
                asyncio.to_thread(governed, "delete_file", path),
                name="WorkTrialPageDelete", owner="making.maker", allow_during_shutdown=True,
            )
            deletion.task.result()
            if deletion.cancellation is not None:
                raise deletion.cancellation

    async def _a_mend(self, failing: list[Result], *, warm: float) -> Parts | None:
        design = self.design
        assert design is not None
        first = self._first_to_mend(failing)
        told = "\n".join(f"- {r.name}: {r.why}" for r in first)
        # What the first of them ran, function by function, as a person debugging it would print it (core/making/frame.js).
        traced = next((r for r in first if r.trace), None)
        if traced is not None:
            told += f"\nAs “{traced.name}” ran, the program's own functions were given and gave:\n" + "\n".join(f"- {line}" for line in traced.trace)
        cause = self._cause_of(first)
        if cause:
            told += f"\nWhat these fail by is one thing, found by trying them: {cause}."
            if tuple(r.name for r in first) not in self._causes_said:
                self._causes_said.add(tuple(r.name for r in first))
                self.work.investigated(f"Do any of the {len(failing)} tests that fail go wrong the same way?",
                                       "what each test read and saw, and where each stopped, as it was tried",
                                       f"{len(first)} do: {cause}. They are mended together, and the rest after.")
        self.work.step(f"Mending it: {first[0].name}" + (f", and {len(first) - 1} more that go wrong the same way" if cause
                                                         else f", and {len(failing) - 1} more" if len(failing) > 1 else ""))
        named = _tests_named(self.parts.tests, [r.name for r in first])
        tests = f"\nThe tests of them:\n```js\n{named}\n```\n" if named else ""
        told += _where_it_is_told(self.trial)
        if self.trial.never_ran and any(r in self.trial.generic for r in first):
            told += "\nWhile it was played, none of this of it ever ran:\n" + "\n".join(f"- {text}" for text in self.trial.never_ran)
        # Where she found the fault, and what was tried and did not mend it.
        found = [f"- {r.name}: {self._diagnosed[r.name]}" for r in first if r.name in self._diagnosed]
        told += "\nWhat you read the fault to be before, a view that nothing has checked:\n" + "\n".join(found) if found else ""
        tried = [f"- {r.name}: {attempt}" for r in first for attempt in self._tried_for.get(r.name, [])[-3:]]
        told += "\nTried for these already, and not kept:\n" + "\n".join(tried) if tried else ""
        worked = await asyncio.to_thread(get_kept().like, design.kind, f"{first[0].name}: {first[0].why}")
        told += "\nWhat mended failures like these before:\n" + "\n".join(f"- {m}" for m in worked) if worked else ""
        # And what was tried for failures like them, in any program, and made things worse or no better.
        wrong = await asyncio.to_thread(get_kept().went_wrong_like, design.kind, f"{first[0].name}: {first[0].why}")
        told += "\nTried for failures like these before, and not kept:\n" + "\n".join(f"- {m}" for m in wrong) if wrong else ""
        if warm > 0.2 and rule_of(first[0].name) not in self._consulted_on:
            told += await self._what_her_sources_say_of(first[0])
            # What she does next is write the mend, and the work says so: the step of asking was over when they answered.
            self.work.step(f"Mending it, with what her sources said: {first[0].name}" + (f", and {len(failing) - 1} more" if len(failing) > 1 else ""))
        elif warm > 0.2:
            told += self._consulted_on[rule_of(first[0].name)]
        said = await self.write(f"It is written as:\n```\n{self.parts.code()}\n```\n{tests}\n"
                                f"Trying it, these fail:\n{told}\n\nSay in a sentence or two what is wrong and what you change, then "
                                f"{self._how_to_change()}.", MEND_TOKENS, warmth=min(0.8, warm), given=self._given())
        parts = self.parts.copy()
        self._said_of_it = _prose(said)
        if not self._written(said, "the mend", parts):
            self.work.trouble("The mend changed nothing.")
            for r in first:  # asked to mend it and finding nothing to change is a second witness for the program
                self._failed_by.setdefault(r.name, set()).add("nothing to change")
            return None
        return parts

    def _tests_of_nothing_asked_let_go(self, amiss: list[Result]) -> bool:
        """The tests that ask for what there is not and are of no rule its design has, let go: nothing asked of it now is what
        they test, and so there is nothing to put them right to. A test that works out what a function gives another way is of
        that function, and stays. LIVE 5 December 2026 a lighthouse game held three tests of a hedgehog and its puddles,
        written from words of another game filed with its request, after its design was made again without them."""
        design = self.design
        if design is None or design.kind not in {"app", "game"}:
            return False
        rules = {_bare(rule.says) for rule in design.rules}
        gone = {r.name for r in amiss if not r.name.endswith(ANOTHER_WAY) and _bare(rule_of(r.name)) not in rules}
        if not gone:
            return False
        before, found = each_test_in(self.parts.tests)
        self.parts.tests = "\n\n".join([*([before.strip()] if before.strip() else []), *(f"{text};" for name, text in found if name not in gone)]).strip()
        self.work.says("Tests of nothing its design asks, and asking for what it has not, I let go: " + "; ".join(sorted(gone))[:600] + ".")
        return True

    async def _presses_put_right(self, failing: list[Result]) -> bool:
        """A test that fails, and holds where it presses another control shown beside the last one it pressed
        (core/making/frame.js, pressedAnother), is put right so, where neither what was asked nor the rule it tests names the
        control it pressed: the program does what the rule says by a control of its own, and which control does it was the
        test's to guess. Each one put right is kept where it then holds and nothing that held fails.

        LIVE 7 December 2026 a plant tracker's tests filled in its form and pressed "Add Plant", which opened it, where "Save"
        put the plant in. Each of four mends of the program rewrote 142 lines and left the same tests failing."""
        assert self.design is not None
        before, found = each_test_in(self.parts.tests)
        texts, changed = dict(found), {}
        for r in failing:
            got = _PRESSED_ANOTHER.search(r.why)
            if r.the_test or got is None or r.name not in texts:
                continue
            other, pressed = got.group(1), got.group(2)
            if (r.name, pressed, other) in self._presses_tried or _names(f"{self.asked} {rule_of(r.name)}", pressed):
                continue
            self._presses_tried.add((r.name, pressed, other))
            presses = list(re.finditer(r"(?<![\w$])click\(\s*([`'\"])" + re.escape(pressed) + r"\1\s*\)", texts[r.name]))
            if len(presses) == 1:
                at = presses[0]
                changed[r.name] = f"{texts[r.name][:at.start()]}click({json.dumps(other)}){texts[r.name][at.end():]}"
        if not changed:
            return False

        def with_(names: set[str]) -> Parts:
            tests = [*([before.strip()] if before.strip() else []), *(f"{changed[n] if n in names else t};" for n, t in found)]
            return Parts(dict(self.parts.functions), self.parts.text, "\n\n".join(tests).strip(), list(self.parts.cases))

        trial = await self.tried(with_(set(changed)), "Trying its tests pressing the control that does what they ask")
        now, held = {r.name for r in trial.passing()}, {r.name for r in self.trial.passing()}
        right = {n for n in changed if n in now}
        if not right or held - now:
            return False
        if right != set(changed):
            trial = await self.tried(with_(right), "Trying it with those that hold so")
            if held - {r.name for r in trial.passing()}:
                return False
        self.parts, self.trial = with_(right), trial
        pressing = {r.name: (got.group(2), got.group(1)) for r in failing if r.name in right and (got := _PRESSED_ANOTHER.search(r.why))}
        self.work.investigated(
            "Do these tests press the control that does what their rule says?",
            "each tried again pressing the control shown beside the one it pressed: "
            + "; ".join(f"{name}, “{other}” in place of “{was}”" for name, (was, other) in sorted(pressing.items()))[:600],
            f"{len(right)} hold so, and nothing that held fails. Nothing asked names what they pressed, so which control does it "
            "was the test's to guess: they are put right to press it.")
        return True

    async def _contradictions_read(self, failing: list[Result]) -> bool:
        """Two tests that no version tried has held together, where a version held each and failed the other, shown in her
        work; and where the versions that hold one hold more of the other tests, the other is read again, if it fails now. A
        test read again is corrected only where trying it bears that out (_tests_read_again). LIVE 7 December 2026 a plant
        tracker's tests asked for a date as the day it was put in, and as the day before, which is how the program showed it."""
        names = {r.name for r in failing}
        found = [c for c in contradicting(self._held_by, self._failed_by, names) if (c.one, c.other) not in self._contradictions_seen]
        for c in found:
            self._contradictions_seen.add((c.one, c.other))
            versions = f"{c.one_only} held “{c.one}” and failed “{c.other}”, {c.other_only} the reverse, and none held both"
            self.work.investigated(f"Can one program hold both “{c.one}” and “{c.other}”?", f"every version of it tried: {versions}",
                                   f"The versions that hold “{c.right}” hold {max(c.one_agrees, c.other_agrees)} of the other tests, and those that "
                                   f"hold “{c.wrong()}” {min(c.one_agrees, c.other_agrees)}, so “{c.wrong()}” is read again, and no mend is "
                                   "written toward it." if c.right else
                                   "No. The versions that hold each hold as many of the other tests, so nothing tried says which is wrong.")
        wrong = [r for r in failing if any(r.name == c.wrong() for c in found)]
        if wrong and await self._tests_read_again(wrong):
            self._known = set()
            self.trial = await self.tried(what="Trying it, with a test that contradicted another read again")
            return True
        return False

    async def _left_over_taken_out(self) -> bool:
        """What nothing it does reaches, taken out where that leaves every check that held holding and less wrong: no mend of her
        model's is needed for it. One where a test that fails finds what it wants written, and nothing ran, was meant to be used,
        and stays. LIVE 5 December 2026 nothing reached a watchlist's render; sixteen mends said they took it out, and none could,
        since a mend writes what it changes and what it leaves out stays."""
        meant = {name for r in self.trial.rules if not r.ok for name in r.untried}
        names = [n for n in _left_over(self.trial) if n in self.parts.functions and n not in meant and n not in self._kept_in]
        if not names:
            return False
        parts = self.parts.copy()
        for name in names:
            parts.functions.pop(name)
        trial = await self.tried(parts, "Trying it without what nothing it does reaches")
        held = {r.name for r in self.trial.passing()}
        if any(r.name in held for r in trial.failing()) or self._wrong(trial) > self._wrong(self.trial) or any(n in names for n in _left_over(trial)):
            self._kept_in |= set(names)
            return False
        self.parts, self.trial = parts, trial
        self.work.says("Taken out, since nothing it does reaches " + ("them" if len(names) > 1 else "it") + ": " + ", ".join(names) + ".")
        return True

    def _first_to_mend(self, failing: list[Result]) -> list[Result]:
        """What is mended first: what most stands on, and a few of them, for a mend is small where what it mends is; a check of
        any program by itself, before the rules, for it says where it is wrong and what to do. LIVE 29 November 2026 a picture
        never painted was mended with five tests of a rule the program read another way, and the mend made both worse."""
        first = sorted(failing, key=lambda r: -_how_much_is_wrong([r]))
        of_any = [r for r in first if r in self.trial.generic]
        if of_any:
            return of_any[:AT_ONCE]
        # A test that the versions holding most of the rest fail is read again, and no mend is written toward it.
        wrong = self._contradicted()
        first = [r for r in first if r.name not in wrong] or first
        # Where tests went wrong the same way, that cause is mended alone (core/making/investigating.py). LIVE 7 December 2026
        # a plant tracker's mends were each told of five failures of three causes; each rewrote 142 lines and mended none.
        cause = next(iter(causes(first)), None)
        if cause is not None and len(cause.tests) > 1:
            return [r for r in first if r.name in set(cause.tests)][:AT_ONCE]
        return first[:AT_ONCE]

    def _contradicted(self) -> dict[str, str]:
        """Each test read as wrong where it and another have never held together, with the test it contradicts."""
        return {c.wrong(): c.right for c in contradicting(self._held_by, self._failed_by) if c.right}

    def _cause_of(self, first: list[Result]) -> str:
        """What the tests mended together were found to share, in words; "" where nothing shows they share anything."""
        names = {r.name for r in first}
        return next((c.says for c in causes(self.trial.failing()) if c.says and set(c.tests) & names == names), "")

    async def _dead_controls_go(self, failing: list[Result]) -> list[str]:
        """A key that does nothing while it is played, and is for what the window does (to begin, go on, leave), is not a
        control of the program's own."""
        design = self.design
        assert design is not None
        controls, rules = tuple(design.controls), [rule.says for rule in design.rules]
        dead = [c for c in controls if any(not r.ok and r.why.startswith("pressing it changes nothing")
                                          and r.name.endswith(f"({c.does})") for r in failing)]
        if not dead:
            return []
        descriptions = [(control.input, control.does) for control in controls]
        its_own = await asyncio.to_thread(_the_windows_own, [c.does for c in dead], rules)
        if (self.design is not design or tuple(design.controls) != controls
                or [(control.input, control.does) for control in controls] != descriptions
                or [rule.says for rule in design.rules] != rules):
            return []
        gone = [c for c, own in zip(dead, its_own, strict=True) if own or c.input in {"Enter", "Escape", "p", "m", "r"}]
        if gone and len(gone) < len(controls):
            self._known = {name for name in self._known if not any(name.endswith(f"({c.does})") for c in gone)}
            design.controls = [c for c in controls if c not in gone]
            self.work.says("The window does this already, so it is no control of the program's: " + "; ".join(c.does for c in gone) + ".")
            return [c.does for c in gone]
        return []

    def _to_be_doubted(self, failing: list[Result]) -> list[Result]:
        """Of the tests that fail, those that may be what is wrong: what asks for what there is not, what the other test of its
        rule, written apart from it, holds where it fails, and what no version of the program has held to, of two or more tried.
        One that some version held to can be held to, and is the program's (CodeT, Chen and others 2023;
        core/rebuilding/what_versions_agree_on.py). Which of the two tests of a rule was written first says nothing of which is
        right: LIVE 5 December 2026 a hedgehog game's first test of its rolling held, its second asked for the 500 of the
        design's example, and that one was never doubted, for only a first test was."""
        holds = {r.name for r in self.trial.rules if r.ok}
        wrong = self._contradicted()
        return [r for r in failing if r.the_test or _twin(r.name) in holds or r.name in wrong
                or (not self._held_by.get(r.name) and len(self._failed_by.get(r.name, ())) >= 2)]

    def tests_of_another_shape(self, before: Design | None) -> list[str]:
        """The rules whose tests set or read what the state has no longer, or has as another kind of thing, those tests taken
        out: they are of the design as it was, and are written again to the design as it is. LIVE 24 November 2026 an expense
        came to be for several people, every test of the app put one in that was for one, and the change was taken back for
        the tests it broke."""
        assert self.design is not None
        if before is None or self.design.kind not in {"app", "game"} or before.kind != self.design.kind:
            return []
        was, now = shape_of(before.state), shape_of(self.design.state)
        other = {name for name, kinds in was.items() if now.get(name) != kinds}
        if not other:
            return []
        first, tests = each_test_in(self.parts.tests)
        gone = [name for name, text in tests if any(re.search(rf"(?:\.|[{{,]\s*[\"']?){re.escape(n)}(?![\w$])", text) for n in other)]
        if gone:
            self.parts.tests = "\n\n".join([*([first.strip()] if first.strip() else []), *(f"{text};" for name, text in tests if name not in gone)])
            self.work.says(f"The state has another shape now ({', '.join(sorted(other)[:6])}), so {len(gone)} tests of it as it was are written again.")
            for name in gone:
                self._held_by.pop(name, None)
                self._failed_by.pop(name, None)
            self._twice -= {rule_of(name) for name in gone}
        rules = {rule.says for rule in self.design.rules}
        return [rule for rule in dict.fromkeys(rule_of(name) for name in gone) if rule in rules]

    async def _tests_read_again(self, failing: list[Result]) -> bool:
        """The tests that still fail, read again against the rule each is of: kept, corrected, or taken out with its reason."""
        assert self.design is not None
        self.work.step("Reading the tests that still fail again, for whether the test is what is wrong")
        told = "\n".join(f"- {r.name}: {r.why}" for r in failing[:8])
        if self.design.kind == "tool":
            cases = [c for c in self.parts.cases if any(r.name.startswith(str(c["rule"])) for r in failing)]
            got = await self.ask(f"These cases fail:\n{json.dumps(cases)}\nas:\n{told}\n\nThe program:\n```\n"
                                 f"{self.parts.text}\n```\n\nWork out by the rules alone what each should print, and give the cases that were "
                                 "wrong, corrected.", Cases, TEST_TOKENS, given=self._given())
            if not isinstance(got, Cases) or not got.cases:
                return False
            rules = {c.rule for c in got.cases}
            self.parts.cases = [c for c in self.parts.cases if c["rule"] not in rules] + [c.model_dump() for c in got.cases]
            return True
        before, tests = each_test_in(self.parts.tests)
        held = dict(tests)
        # What each test that fails was doubted on (_to_be_doubted): it asked for what there is not, or the other test of its rule holds.
        holds = {r.name for r in self.trial.rules if r.ok}
        contradicts = self._contradicted()
        proposed: dict[str, str] = {}
        grounds: dict[str, str] = {}
        read: dict[str, str] = {}
        # Whether the test or the program is wrong is read with the program in front of her: what a name in its state means is in
        # how it is used. LIVE 28 November 2026 a test took the field an answer is typed in for the answer, and the program was blamed.
        # Given once, before every test read, so her model reads it once.
        given = f"{self._given()}\n\nThe program as it stands:\n```js\n{self.parts.code()}\n```"
        code = hashlib.sha256(self.parts.code().encode("utf-8")).hexdigest()
        for result in self._to_be_doubted(failing)[:AT_ONCE]:
            if result.name not in held:
                continue
            # A test read as right against the program as it is says the same read again: 33 readings in three makings of 28
            # November 2026, a minute each, kept nothing.
            read_as = hashlib.sha256(f"{held[result.name]}\n{code}".encode("utf-8")).hexdigest()
            if read_as in self._read_as_right:
                continue
            said = await self._a_test_read(result, held, self.trial, given)
            new = each_test_in(_code(said))[1] if "```" in said else []
            if not new:
                self._diagnosed[result.name] = _prose(said)[:600]
            if not (new and new[0][1] != held[result.name]):
                self._read_as_right.add(read_as)
            if new and new[0][1] != held[result.name]:
                proposed[result.name] = _named(new[0][1], result.name)
                grounds[result.name] = ("asks for what there is not" if result.the_test else "its other test holds" if _twin(result.name) in holds
                                        else f"contradicts {contradicts[result.name]}" if result.name in contradicts else "")
                read[result.name] = read_as
        if not proposed:
            return False
        # A corrected test is taken only where trying it bears out what it was doubted on: one that asked for what there is not
        # asks for what there is, and one whose second test, written apart, holds holds as that one does. Her model's word that a
        # test is wrong is advice, and where nothing exact bears it out the test stands. Bryan, 30 November 2026: the model is
        # never "the authority or deciding factor".
        trying = {**held, **proposed}
        written = "\n\n".join([*([before.strip()] if before.strip() else []), *(f"{text};" for text in trying.values())])
        now = {r.name: r for r in (await self.tried(Parts(dict(self.parts.functions), self.parts.text, written, list(self.parts.cases)), quiet=True)).rules}
        # One that contradicted another is taken where it holds with that other, on the program as it stands.
        taken = [name for name, ground in grounds.items() if (r := now.get(name)) is not None
                 and ((ground == "asks for what there is not" and not r.the_test) or (ground == "its other test holds" and r.ok)
                      or (ground.startswith("contradicts ") and r.ok and (o := now.get(contradicts[name])) is not None and o.ok))]
        left = [name for name in proposed if name not in taken]
        for name in left:
            self._read_as_right.add(read[name])
        if left:
            self.work.says("Not taken: tests her model would write again, for nothing tried bears out that they are wrong: " + "; ".join(left)[:300])
        if not taken:
            return False
        for name in taken:
            held[name] = proposed[name]
            self.corrected.add(name)
            self._held_by.pop(name, None)
            self._failed_by.pop(name, None)
        self.parts.tests = "\n\n".join([*([before.strip()] if before.strip() else []), *(f"{text};" for text in held.values())])
        self.work.wrote("tests", self.parts.tests)
        return True

    async def _a_test_read(self, result: Result, held: dict[str, str], trial: Trial, given: str, *, change: str = "") -> str:
        """What her model says of one test that fails, read against its rule and the program: which of them is wrong and why, and
        the test corrected where it is the test. ``change`` is told first: a change to the program that the test fails with."""
        assert self.design is not None
        twin = _twin(result.name)
        other = held.get(twin, "")
        holds = any(r.ok and r.name == twin for r in trial.rules)
        beside = f"Another test of the same rule {'holds' if holds else 'fails too'}:\n```js\n{other}\n```\n" if other else ""
        said = await self.write(f"{_HOW_TESTS[self.design.kind]}\n\n{change}A test of one rule:\n```js\n{held[result.name]}\n```\n"
                                f"It fails: {result.why}\n{beside}\nBy the rule and what the state means, is the test wrong, or is it the program? In a sentence "
                                "say which and why. Where it is the test, then write it corrected, in one block; where it is the program, write no "
                                "code.", A_TEST, given=given)
        self.work.says(_prose(said))
        return said

    def _note_near(self, parts: Parts, trial: Trial, says: str) -> None:
        """A mend that makes a rule that failed hold by every test of it, and breaks tests that held, kept aside: what it broke may
        have held only because of what it puts right (_what_a_mend_broke_read). One that breaks a check of any program, or stops
        it running, is no such mend."""
        if self._near_mend(self.trial, trial):
            self._near[_sha(parts.code())] = (parts.copy(), says)

    @staticmethod
    def _near_mend(was: Trial, trial: Trial) -> tuple[set[str], list[Result]] | None:
        """The rules a change makes hold by every test of them, which failed, and the tests of rules it breaks that held; None
        where it makes no rule hold whole, breaks none, or breaks what is so of any program."""
        had, now = {r.name for r in was.failing()}, {r.name for r in trial.failing()}
        rules = {r.name for r in trial.rules}
        whole = {rule_of(name) for name in had - now if name in rules} - {rule_of(name) for name in now}
        broke = [r for r in trial.rules if not r.ok and r.name not in had]
        if not whole or not broke or trial.breaks() or {r.name for r in was.generic if r.ok} & now:
            return None
        return whole, broke

    async def _what_a_mend_broke_read(self, failing: list[Result]) -> bool:
        """A mend kept aside for what it broke, read with what it broke: each test it broke read again with the change in front
        of her, for whether that test held only because of what the change puts right. Kept, with those tests corrected, where
        the whole of it is then less wrong than it was, and less wrong than with the tests corrected and the change not made:
        the change has to be what puts it right, and not the tests alone. One test of them read as right says the change is
        wrong, and the rest of them are not read.

        LIVE 30 November 2026 a squirrel game stood at 38 of its 40 checks through three rounds of mending. It set the squirrel
        down on the fence at `y = fence.y - height`, its top, and had it land where `y + height / 2 >= fence.y`, its middle; so it
        fell from the fence every frame. A search found the mend, both tests of running along the fence held with it, and it
        was put by for breaking three: one laid a gap and left the plank under the squirrel, and two set it on the fence and
        said it was not on the ground. They had held because it fell everywhere. Her model wrote the mend three times, each
        time reading the fault as gravity applied when it should not be."""
        if self.design is None or self.design.kind not in {"app", "game"} or not self._near:
            return False
        began, before = time.monotonic(), self._wrong(self.trial)
        head, tests = each_test_in(self.parts.tests)
        held = dict(tests)
        near: list[tuple[int, int, Parts, Trial, str, set[str], list[Result]]] = []
        for parts, says in self._near.values():
            parts = Parts(dict(parts.functions), parts.text, self.parts.tests, list(self.parts.cases))
            key = _sha(f"{parts.code()}\n{parts.tests}")
            if key in self._near_read:
                continue
            self._near_read.add(key)
            trial = await self.tried(parts, quiet=True)
            found = self._near_mend(self.trial, trial)
            if found is not None and all(r.name in held for r in found[1]):
                near.append((-len(found[0]), len(found[1]), parts, trial, says, *found))
        self._near = {}
        read = False
        for _whole, _broke, parts, trial, says, whole, broke in sorted(near, key=lambda n: n[:2])[:NEAR_TRIED]:
            if len(broke) > AT_ONCE:
                continue
            read = True
            changed = [name for name in parts.functions if parts.functions.get(name) != self.parts.functions.get(name)]
            change = (f"A change to the program makes what failed of {'; '.join(sorted(whole))} hold, by every test of it: {says[:300]}\n\n"
                      "Before:\n```js\n" + "\n\n".join(self.parts.functions.get(name, "") for name in changed) + "\n```\n\nAfter:\n```js\n"
                      + "\n\n".join(parts.functions[name] for name in changed) + "\n```\n\nWith the change, this test, which held before it, fails.\n\n")
            given = f"{self._given()}\n\nThe program as it stands with that change:\n```js\n{parts.code()}\n```"
            corrected = dict(held)
            for result in broke:
                said = await self._a_test_read(result, corrected, trial, given, change=change)
                new = each_test_in(_code(said))[1] if "```" in said else []
                if not (new and new[0][1] != held[result.name]):
                    break
                corrected[result.name] = _named(new[0][1], result.name)
            else:
                written = "\n\n".join([*([head.strip()] if head.strip() else []), *(f"{text};" for text in corrected.values())])
                with_it = await self.tried(Parts(dict(parts.functions), parts.text, written, list(parts.cases)), quiet=True)
                without = await self.tried(Parts(dict(self.parts.functions), self.parts.text, written, list(self.parts.cases)), quiet=True)
                still = [r.name for r in with_it.rules if not r.ok and r.name in {b.name for b in broke}]
                if self._wrong(with_it) < before and self._wrong(with_it) < self._wrong(without) and not still:
                    for result in broke:
                        self.corrected.add(result.name)
                        self._held_by.pop(result.name, None)
                        self._failed_by.pop(result.name, None)
                    self.parts, self.trial = Parts(dict(parts.functions), parts.text, written, list(parts.cases)), with_it
                    self.work.wrote("tests", written)
                    self.work.says(f"Kept a mend that broke tests that held, with those tests read again: {says[:240]}. Of the tests it broke, "
                                   f"each held only because of what it puts right: {'; '.join(r.name for r in broke)[:300]}. "
                                   f"{len(failing)} things failed before it and {len(with_it.failing())} do now.")
                    self.work.tried("Trying it with that", [{"name": r.name, "ok": r.ok, "why": r.why} for r in [*with_it.generic, *with_it.rules]])
                    await self._remembered(failing, says, WHAT_IT_BROKE)
                    await self._attempted(WHAT_IT_BROKE, failing, kept=True, began=began)
                    await self.kept()
                    return True
                self.work.says(f"Not kept: a mend that broke tests that held, with those tests read again, leaves {len(with_it.failing())} things "
                               f"failing, and {len(without.failing())} without it.")
        if read:
            await self._attempted(WHAT_IT_BROKE, failing, kept=False, began=began)
        return False

    # ── 5. finished ──────────────────────────────────────────────────

    def whole(self, parts: Parts) -> str:
        """A tool as one file: the pieces it calls on, above what was written of it."""
        assert self.design is not None
        if self.language().name != "python":
            return parts.text
        used = [name for name in self.design.pieces if name in used_in(parts.text, "python")]
        if not used:
            return parts.text
        first = re.match(r"(?:#![^\n]*\n)?(?:from __future__[^\n]*\n)?", parts.text)
        at = first.end() if first else 0
        return f"{parts.text[:at]}{bundle(used, 'python')}\n\n\n{parts.text[at:]}"

    def page(self) -> str:
        return self._page_for(self.parts)

    def _page_for(self, parts: Parts) -> str:
        assert self.design is not None
        if self.design.kind == "site":
            return site_of(self.design, parts.text)
        from core.making.pictures import as_data

        return page_of(self.design, parts.code(), pictures=as_data(self.folder, self.design))

    def _note_its_best(self) -> None:
        """The program as it stands kept as its best by its tests, where it is no worse than the best they have shown."""
        if not self.parts.code().strip() or not [*self.trial.generic, *self.trial.rules]:
            return
        held = self._best.get(self.parts.tests)
        if held is None or not _worse(self.trial, held[1]):
            self._best[self.parts.tests] = (self.parts.copy(), self.trial)

    async def put_back_its_best(self) -> bool:
        """The program put back as it was at its best, where it ends worse than that; whether it was.

        LIVE 28 November 2026, asked to finish a vocabulary trainer that held 48 of its 50 checks, the code for the new rules
        was added and kept a layer at a time, and the work was stopped with 34 of its 59 checks holding, which is how it
        was left. A version tried by other tests than the program's own now is tried by those before it is weighed: what
        was written before a rule was asked for does not have that rule, and may still be the better program to leave."""
        if self.design is None or not self._best:
            return False
        now, found = self.trial, None
        for tests, (parts, trial) in list(self._best.items()):
            if parts.code() == self.parts.code():
                continue
            if tests != self.parts.tests:
                parts = Parts(dict(parts.functions), parts.text, self.parts.tests, list(self.parts.cases))
                trial = await self.tried(parts, "Trying it as it was at its best", quiet=True)
            if _worse(now, trial) and (found is None or _worse(found[1], trial)):
                found = (parts, trial)
        if found is None:
            return False

        def holding(trial: Trial) -> int:
            return sum(1 for r in [*trial.generic, *trial.rules] if r.ok)

        self.work.says(f"Put back as it was at its best: {holding(found[1])} of its "
                       f"{len([*found[1].generic, *found[1].rules])} checks hold that way, where {holding(now)} did.")
        self.parts, self.trial = found
        await self.kept()
        return True

    async def kept(self, *, under: Path | None = None, page_html: str | None = None,
                   page_checks: list[Result] | None = None) -> Path:
        """The program, whole, in its folder, with what it was made from beside it."""
        from core.runtime.task_ownership import drain_owned_awaitable

        completion = await drain_owned_awaitable(
            self._keep_checkpoint(under, page_html, page_checks), name="WorkProgramCheckpoint",
            owner="making.maker", allow_during_shutdown=True,
        )
        path = completion.task.result()
        if completion.cancellation is not None:
            raise completion.cancellation
        return path

    async def _keep_checkpoint(self, under: Path | None, page_html: str | None,
                               page_checks: list[Result] | None) -> Path:
        from core.rebuilding.her_build_writes import governed

        assert self.design is not None
        if under is not None:
            self.folder = await asyncio.to_thread(_a_folder, under, self.design.name)
        self._note_its_best()
        design = self.design
        if design.kind == "tool":
            path = self.folder / self.language().file
            await asyncio.to_thread(governed, "write_text", path, self.whole(self.parts))
        else:
            path = self.folder / "index.html"
            # What runs is not put out by what does not: a change on its way that breaks it is gone on with, and is not what is opened.
            if self.trial.breaks() and await asyncio.to_thread(path.is_file):
                logger.info("%s does not run as it stands (%s); what ran before it is what is opened.", design.name, ", ".join(r.name for r in self.trial.breaks()))
            else:
                if page_html is None:
                    page_html = await asyncio.to_thread(self.page)
                if page_checks is None:
                    page_checks = self._in_page.get(_sha(page_html), [])
                await asyncio.to_thread(governed, "write_text", path, page_html)
        code, came, failing = _sha(self.parts.code()), self.came_from, sorted(r.name for r in self.trial.failing())
        # How many times in a row it was gone on with and came out as it went in: the same code, failing the same checks. Counted
        # across changes to the engine that makes it, where they change nothing of what fails (_as_far_as_it_goes).
        stood = {"code": code, "failing": failing, "engine": engine(),
                 "again": int(came.get("again") or 0) + 1 if came.get("code") == code and sorted(came.get("failing") or []) == failing else 0,
                 "rewritten": self._rewritten or str(came.get("rewritten") or ""),
                 "exhausted_search": self._exhausted_search or str(came.get("exhausted_search") or "")}
        tried = [*self.trial.generic, *(page_checks or ()), *self.trial.rules]
        record = {"title": design.name, "accent": design.look.accent, "asked": self.asked, "design": design.model_dump(),
                  "parts": {"functions": self.parts.functions, "text": self.parts.text, "tests": self.parts.tests,
                            "cases": self.parts.cases}, "built": self.has, **({"her_view": self.last_view} if self.last_view else {}),
                  "check_engine": stood["engine"],
                  "tried": [r.evidence() for r in tried],
                  # What mending it has found and tried, and where it stood, kept with it: going on with it begins from them.
                  "mending": {"diagnosed": self._diagnosed, "tried": {name: tries[-3:] for name, tries in self._tried_for.items()}, "stood": stood}}
        await asyncio.to_thread(governed, "write_text", self.folder / "program.json", json.dumps(record, indent=1, ensure_ascii=False))
        self.work.kept(sum(r.verdict is True for r in tried), len(tried),
                       unchecked=sum(r.verdict is None for r in tried))
        if self.when_kept is not None:
            self.when_kept(path)
        return path

    def made(self, path: Path, why_not: str = "", *, page_checks: tuple[Result, ...] = ()) -> Made:
        assert self.design is not None
        return Made(
            self.design, self.parts, self.folder, path, self.trial, time.monotonic() - self.began,
            why_not, frozenset(self.corrected), self.at_its_end, self._sandbox_progress(), page_checks,
        )


def shape_of(state: Any) -> dict[str, tuple[str, ...]]:
    """Every name a state has, at any depth, with the kinds of thing it holds."""
    found: dict[str, set[str]] = {}

    def kind(value: Any) -> str:
        if isinstance(value, list):
            held = sorted({kind(item) for item in value})
            return f"list of {held[0]}" if len(held) == 1 else "list"
        return "truth" if isinstance(value, bool) else "number" if isinstance(value, (int, float)) else "words" if isinstance(value, str) else "thing" if isinstance(value, dict) else "nothing"

    def of(value: Any) -> None:
        for name, held in value.items() if isinstance(value, dict) else ():
            found.setdefault(str(name), set()).add(kind(held))
            of(held)
        for item in value if isinstance(value, list) else ():
            of(item)

    of(state)
    return {name: tuple(sorted(kinds)) for name, kinds in found.items()}


def _twin(name: str) -> str:
    """The name of the other test of a test's rule, written apart from it."""
    return rule_of(name) if name.endswith(AGAIN) else f"{name}{AGAIN}"


#: What trying a failing test with another control pressed in place of its last one says, where it then holds
#: (core/making/frame.js, pressedAnother): the other control, and the one it pressed.
_PRESSED_ANOTHER = re.compile(r"it holds where it presses “(.+?)” in place of “(.+?)”, which was shown beside it")


def _names(words: str, label: str) -> bool:
    """Whether some words name a control by its label, as a whole: "Add" is not named by "added"."""
    return re.search(rf"(?<!\w){re.escape(label.strip().lower())}(?!\w)", words.lower()) is not None


def _bare(says: str) -> str:
    """A rule as a test is named by it: the stop at its end left off."""
    return says.strip().rstrip(".").strip()


def _left_over(trial: Trial) -> list[str]:
    """The functions the check of any program that each is reached finds nothing reaches, as it names them."""
    found = next((r for r in trial.generic if r.name == LEFT_OVER and not r.ok), None)
    return [name.strip() for name in found.why.split(":", 1)[0].split(",")] if found is not None else []


def where_the_fault_is(trial: Trial) -> list[tuple[str, float]]:
    """The program's own functions by how likely the fault is in each, from which of them the tests of its rules ran: those the
    tests that fail ran and those that hold did not, first. Ochiai's measure (Abreu, Zoeteweij and van Gemund 2007, the best of
    the measures they compared for finding where a fault lies from what ran): what of the failing tests ran it, over the root
    of all that fail times all that ran it. Nothing where no test that fails ran anything of it."""
    ran = [r for r in trial.rules if r.ran and not r.the_test]
    failed = [r for r in ran if not r.ok]
    if not failed:
        return []
    out = []
    for name in {name for r in failed for name in r.ran}:
        ef = sum(1 for r in failed if name in r.ran)
        ep = sum(1 for r in ran if r.ok and name in r.ran)
        out.append((name, ef / math.sqrt(len(failed) * (ef + ep))))
    return sorted(out, key=lambda one: (-one[1], one[0]))


def _where_it_is_told(trial: Trial) -> str:
    """Where the fault likeliest is, as whoever mends it is told: the functions its failing tests ran that its holding tests did
    not, the likeliest first, and only those likelier than the rest of them are."""
    found = where_the_fault_is(trial)
    if not found:
        return ""
    top = found[0][1]
    likely = [(name, score) for name, score in found if score >= top - 1e-9 or score > sum(s for _n, s in found) / len(found)][:4]
    return ("\nWhere the fault likeliest is, by which of its functions the failing tests ran and the tests that hold did not: "
            + ", ".join(f"{name.removeprefix(BEFORE)} ({score:.2f})" for name, score in likely) + ".")


def _places_changed(old: str, new: str) -> list[tuple[int, int, list[str]]]:
    """Where a function was changed: each run of its lines replaced, as (first line, line after the last, the lines put there)."""
    import difflib

    a, b = old.splitlines(), new.splitlines()
    return [(i1, i2, b[j1:j2]) for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if tag != "equal"]


def _with_places(old: str, places: list[tuple[int, int, list[str]]]) -> str:
    """A function with some of the places it was changed in changed, and the rest as it was."""
    lines, out, at = old.splitlines(), [], 0
    for first, after, put in sorted(places, key=lambda p: (p[0], p[1])):
        out += lines[at:first] + put
        at = after
    return "\n".join(out + lines[at:])


def _named(test: str, name: str) -> str:
    """A test under this name."""
    return re.sub(r"test\s*\(\s*([\"'`])(?:\\.|(?!\1).)*\1", lambda _m: f"test({json.dumps(name)}", test, count=1, flags=re.S)


def _how_much_is_wrong(failing: list[Result]) -> float:
    """What fails, by how much stands on it: a program that breaks hides whatever is behind that, so putting it right counts
    for more than the rules it uncovers count against it."""
    def weight(result: Result) -> float:
        if result.name in CANNOT_DO_WITHOUT or result.name.startswith(("it runs without breaking", "it has its functions")):
            return 12.0
        if result.name.startswith("it can be ") or result.name in {"time passes in it", "it is not over before it can be played"}:
            return 4.0
        if result.why.startswith("pressing it changes nothing"):
            return 1.0
        # A button that does nothing is what a person finds first, and says least of what is wrong in its own words.
        if result.name == "every control does something":
            return 6.0
        # A test that got as far as what it expects is nearer than one the program broke in, and one that did more of what it
        # does before it failed is nearer than one that did less.
        return (3.0 if result.broke else 2.0) - 0.5 * result.got / (abs(result.got) + 4.0)

    # A rule that is tested twice is one rule, and is not had until both hold.
    most: dict[str, float] = {}
    for result in failing:
        most[rule_of(result.name)] = max(most.get(rule_of(result.name), 0.0), weight(result))
    return sum(most.values())


#: How far a program got, by what of it fails: one that cannot be read is tried for nothing else, so it fails at one thing.
_GOT_AS_FAR = {"it can be read": 3, "it has its functions": 3, "it can be tried": 3, "it comes to an end": 3, "it builds": 3, "it begins": 2,
               "it is shown": 1, "it is drawn": 1}


def _worse(trial: Trial, than: Trial) -> bool:
    """Whether one trial shows a program worse than another does, by every check either was tried by."""
    known = {r.name for r in [*trial.generic, *trial.rules, *than.generic, *than.rules]}
    return _how_wrong(trial, known) > _how_wrong(than, known)


def _how_wrong(trial: Trial, known: set[str]) -> tuple[int, float]:
    """How wrong a program is, to be compared: how far it got first, and then what fails of it, with what it did not get as
    far as counted as failing. LIVE 24 November 2026 an edit that left a program unreadable was kept as the better of the
    two, for it failed at one thing where the other failed at eleven."""
    failing = trial.failing()
    stuck = max((_GOT_AS_FAR.get(r.name, 1 if r.name.startswith("it runs without breaking") else 0) for r in failing), default=0)
    # A test that holds whatever happens is left out of a trial once it holds, which is not a check it no longer gets as far as.
    here = {r.name for r in [*trial.generic, *trial.rules]} | set(trial.hollow)
    return stuck, _how_much_is_wrong(failing) + 3.0 * len(known - here)


#: What the window a program runs in does by itself.
_THE_WINDOW_DOES = ("pause the game and resume it", "start the game or restart it after it ends", "quit the game", "turn the sound on or off")
#: And what it has, as a rule of a program would say it.
_THE_WINDOW_HAS = {
    "game": ("There is a start screen with a title and how to play", "The game can be paused and gone on with",
             "When it ends a screen says how it went and offers to play again", "The score and the best score are shown on the screen",
             "The controls are listed for the player", "The sound can be turned off"),
    "app": ("Everything is saved and is still there when the app is opened again", "What was done can be undone",
            "The layout works on a narrow and a wide window"),
}


def _the_windows_own(does: list[str], rules: list[str], window_does: tuple[str, ...] = _THE_WINDOW_DOES) -> list[bool]:
    """Whether each of these is nearer what the window does by itself than any rule of the program is, by her encoder."""
    from core.cognition.evidence_relevance import vectors_if_ready

    vectors = vectors_if_ready([*does, *window_does, *rules]) if does else []
    if not vectors or len(vectors) != len(does) + len(window_does) + len(rules):
        return [False] * len(does)
    import numpy as np

    v = np.asarray(vectors, dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    mine, window, ruled = v[: len(does)], v[len(does): len(does) + len(window_does)], v[len(does) + len(window_does):]
    return [bool((window @ m).max() > ((ruled @ m).max() if len(rules) else 0.0)) for m in mine]


def _tests_named(tests: str, names: list[str]) -> str:
    """The tests of these names, as they are written."""
    return "\n".join(text for name, text in each_test_in(tests)[1] if name in names)


_HOW_TESTS = {
    "game": """A test is test("the rule, as it is written", t => { ... }). t begins at initial(). t.s is the state, to be read and set. t.tick(seconds) lets time pass, t.press(key), t.hold(key, seconds), t.point(x, y, seconds), t.click(x, y), t.send(event). t.score, t.over, t.won. t.draw() gives what is drawn, as [{what: "circle", args: [...]}] in the pen's own names; t.sees(text) is whether those words are drawn or counted above it. t.expect(so, "why not"). Set the state to where the rule bears, let the least happen, and expect what the rule says, and only that: where it gives no amount, any sensible amount holds.""",
    "app": """A test is test("the rule, as it is written", t => { ... }). t begins at initial(). t.s is the state, to be read and set. t.click(label), t.type(label, text), t.choose(label, value), t.enter(label) work the controls shown, by their labels. t.tick(seconds) lets time pass, t.press(key), t.send(event). t.sees(text) is whether it is shown, t.within(heading).sees(text) whether it is shown in the part that heading begins, t.comesBefore(a, b) whether one thing is shown before another. t.expect(so, "why not"). What a rule says is seen is judged by what is shown, and not by how the state keeps it. Expect what the rule says, and only that: where it gives no words, form or amount, any sensible ones hold.""",
    "site": """A test is test("the rule, as it is written", () => { ... }) and runs in the page. see(text) fails where the text is not shown, one(selector), all(selector), press(text) presses the link or button that says it, expect(so, "why not").""",
}


async def _run(maker: _Maker, first: Callable[[], Awaitable[None]]) -> Made | None:
    """The steps in order, gone back to the design whenever somebody speaks to the work."""
    work = maker.work
    stage: Callable[[], Awaitable[None]] = first
    while True:
        try:
            await stage()
            if work.somebody_spoke():
                raise PutDown("somebody spoke to it")
            break
        except PutDown:
            if work.stopped:
                await _its_best_put_back(maker)
                raise
            words = work.heard()
            maker.asked = "\n".join([maker.asked, *words])
            stage = maker_again(maker)
        except (HerModelIsAwayError, WorkGenerationExhausted):
            # Keep the last checked program before Work records why the draft stopped.
            if maker.design is not None and maker.parts.code().strip():
                await _its_best_put_back(maker)
            if maker.design is not None:
                await maker.kept()
            raise
        except Exception as why:  # noqa: BLE001 - a step that broke off leaves the program as it stood before it
            if maker.design is None or not (maker.trial.passing() and maker.parts.code().strip()):
                raise
            logger.warning("A step of making %s broke off: %s", maker.design.name, why, exc_info=True)
            work.trouble(f"That step broke off ({type(why).__name__}: {str(why)[:200]}); the program is kept as it stood before it.")
            break
    if maker.design is None:
        return None
    await _its_best_put_back(maker)
    await maker.painted()
    html = await asyncio.to_thread(maker.page) if maker.design.kind != "tool" else None
    on_its_page = await maker.on_its_page(html) if html is not None else []
    path = await maker.kept(page_html=html, page_checks=on_its_page)
    checks = [*maker.trial.generic, *on_its_page, *maker.trial.rules]
    finished = bool(checks) and all(r.verdict is True for r in checks)
    if finished:
        # Said where it is so, and only then: what was asked is done, and the work stops here.
        work.says(f"Finished: all {len(checks)} of its checks hold.")
    if finished or maker.at_its_end:
        from core.making.which_kit import came_of_the_kit

        # What came of the kit it was built on, or of writing it by hand, is told to her mind once the build has ended.
        came_of_the_kit(maker._kit_heard, finished)
        maker._kit_heard = None
    return maker.made(path, page_checks=tuple(on_its_page))


async def _its_best_put_back(maker: _Maker) -> None:
    """``maker.put_back_its_best()``, where a failure to is said and the program is left as it stands."""
    try:
        await maker.put_back_its_best()
    except (OSError, RuntimeError, TimeoutError, ValueError) as why:
        record_degradation("making", why, severity="warning", action="the program was left as it stood, not put back at its best")


def _made_of_things(design: Design) -> list[str]:
    """What a program on a kit is made of that can be painted, in the order it was said: who is played in a game of figures
    and things, then what it meets; the things an app keeps."""
    course = design.course or {}
    if design.kind == "game":
        player = str((course.get("player") or {}).get("picture") or "")
        said = ([player] if player != "player" else []) + [str(t.get("name") or "") for t in course.get("things") or []]
    else:
        said = [str(k.get("name") or "") for k in course.get("kinds") or []]
    return list(dict.fromkeys(word.strip().lower() for word in said if word.strip()))


def maker_again(maker: _Maker) -> Callable[[], Awaitable[None]]:
    """From the design again, with what was said; what was written is written over only where the rules changed."""
    async def again() -> None:
        before = maker.design
        rules = [rule.says for rule in before.rules] if before is not None else []
        await maker.designed(before)
        if maker.design is None:
            return
        if maker._on_a_kit_of_its_own() is not None:
            # An app that keeps things, or a game on the world engine, is read again from all that was asked, and written whole by its kit.
            await maker.built()
            return
        new = [rule.says for rule in maker.design.rules if rule.says not in rules]
        new += [rule for rule in maker.tests_of_another_shape(before) if rule not in new]
        same_kind = before is not None and before.kind == maker.design.kind
        if before is None or not same_kind or not (maker.parts.functions or maker.parts.text):
            maker.parts, maker.has = Parts(), []
            await maker.built()
            return
        if maker.design.course and maker.design.course != before.course:
            from core.making.kits import made_of_function

            old_kit = next((kit for name in before.pieces if (kit := kit_named(name))), None)
            new_kit = next((kit for name in maker.design.pieces if (kit := kit_named(name))), None)
            if new_kit is not None:
                old_code = old_kit.written(before.course) if old_kit is not None and before.course else {}
                new_code = new_kit.written(maker.design.course)
                data = made_of_function(new_kit, maker.design.course)
                for name, function in old_code.items():
                    if name not in new_code and maker.parts.functions.get(name) == function:
                        maker.parts.functions.pop(name)
                for name, function in new_code.items():
                    if (name == data or old_kit is not new_kit or name not in maker.parts.functions
                            or maker.parts.functions[name] == old_code.get(name)):
                        maker.parts.functions[name] = function
        for at in range(0, max(1, len(new)), A_LAYER):
            layer = new[at:at + A_LAYER]
            if layer:
                await maker.tested(layer)
            await maker.added_where_it_is_not(layer, maker.asked.splitlines()[-1] if at == 0 else "")
            await maker.kept()
        await maker.built()

    return again


async def make(asked: str, *, ask: Asks, write: Writes, work: Work, where: Path, browser: Any,
               when_kept: Callable[[Path], None] | None = None, paints: Any = None, eyes: Any = None,
               thinking: dict[str, Any] | None = None, confirmed_kind: str | None = None) -> Made | None:
    """Make what was asked for, in a folder of its own under ``where``; None where no design of it could be had.
    ``when_kept`` receives the path after each retained checkpoint. ``eyes`` are hers, to look at what she made with
    (core/making/her_view.py); without them she does not."""
    maker = _Maker(asked, ask=ask, write=write, work=work, folder=where, browser=browser)
    maker.when_kept, maker.paints, maker.eyes, maker.thinking = when_kept, paints, eyes, thinking or {}
    maker.confirmed_kind = confirmed_kind

    async def first() -> None:
        if await maker.designed() is None:
            return
        # Kept as soon as it is designed: what cuts the work short from here leaves the design to go on from, and not nothing.
        await maker.kept(under=where)
        await maker.built()

    return await _run(maker, first)


async def change(folder: Path, asked: str, *, ask: Asks, write: Writes, work: Work, browser: Any, paints: Any = None, eyes: Any = None,
                 thinking: dict[str, Any] | None = None) -> Made | None:
    """Change a program made before to what is asked of it now, its tests kept and held to."""
    design, parts, was_asked = await asyncio.to_thread(parts_of, folder)
    maker = _Maker(f"{was_asked}\n{asked}", ask=ask, write=write, work=work, folder=folder, browser=browser)
    if maker.preview_only and design.kind == "tool":
        return None
    maker.design, maker.parts, maker.paints, maker.eyes, maker.thinking = design, parts, paints, eyes, thinking or {}
    maker.has = await asyncio.to_thread(_built_of, folder, design)
    maker.last_view = await asyncio.to_thread(_her_view_of, folder)
    maker._diagnosed, maker._tried_for, maker.came_from = await asyncio.to_thread(_mending_of, folder)
    return await _run(maker, maker_again(maker))


async def mend(folder: Path, *, ask: Asks, write: Writes, work: Work, browser: Any, paints: Any = None, eyes: Any = None,
               thinking: dict[str, Any] | None = None) -> Made | None:
    """Go on with a program made before where something of it still fails."""
    design, parts, was_asked = await asyncio.to_thread(parts_of, folder)
    maker = _Maker(was_asked, ask=ask, write=write, work=work, folder=folder, browser=browser)
    if maker.preview_only and design.kind == "tool":
        return None
    maker.design, maker.parts, maker.paints, maker.eyes, maker.thinking = with_an_icon(design), parts, paints, eyes, thinking or {}
    maker.has = await asyncio.to_thread(_built_of, folder, design)
    maker.last_view = await asyncio.to_thread(_her_view_of, folder)
    maker._diagnosed, maker._tried_for, maker.came_from = await asyncio.to_thread(_mending_of, folder)
    return await _run(maker, maker.gone_on_with)


#: Where what else a program could be, as it was tried, is kept beside it.
WHAT_ELSE = "what_else.json"


async def _settle_variant_record(write: Awaitable[None]) -> None:
    from core.runtime.task_ownership import drain_owned_awaitable

    completion = await drain_owned_awaitable(
        write, name="WorkVariantRecordWrite", owner="making.maker", allow_during_shutdown=True,
    )
    completion.task.result()
    if completion.cancellation is not None:
        raise completion.cancellation


async def what_else(folder: Path, *, work: Work, browser: Any, most: int | None, within_s: float | None = None,
                    stop: Callable[[], bool] | None = None) -> list[tuple[Change, Trial]]:
    """What else a program she made could be, each tried as it is (F26, ``_Maker.what_else_it_could_be``), beside the other
    programs she made on the same kit; and every change tried kept beside it, whether it held and what failed, in
    ``what_else.json``. What she made stays as it was. Nothing is asked of her model."""
    from core.rebuilding.her_build_writes import governed

    async def nothing_asked(*_args: Any, **_how: Any) -> Any:
        raise RuntimeError("trying what else a program could be asks nothing of her model")

    design, parts, was_asked = await asyncio.to_thread(parts_of, folder)
    maker = _Maker(was_asked, ask=nothing_asked, write=nothing_asked, work=work, folder=folder, browser=browser)
    maker.design, maker.parts = with_an_icon(design), parts
    others = await asyncio.to_thread(_made_beside_on_its_kit, folder, design)
    tried = await maker.what_else_it_could_be(most=most, others=others, within_s=within_s, stop=stop)
    if tried:
        rows = []
        for change, trial in tried:
            verdict = trial.generic_verdict()
            rows.append({"said": change.said(), "kind": change.kind, "at": list(change.at), "course": change.course,
                         "far_from_hers": change.far_from_hers, "far_from_any": change.far_from_any,
                         "held": verdict is True, "measured": verdict is not None,
                         "failing": [r.name for r in trial.generic if r.verdict is False]})
        await _settle_variant_record(asyncio.to_thread(
            governed, "write_text", Path(folder) / WHAT_ELSE,
            json.dumps({"at": time.time(), "tried": rows}, indent=1, ensure_ascii=False),
        ))
    return tried


async def taken_up(folder: Path, course: dict[str, Any], *, work: Work, browser: Any) -> Trial | None:
    """A change to a program she made, taken up as the program (F26): what it is made of written into it as ``course`` and
    tried, and kept only where every check of any program on its kit holds; what she made stays as it was where it does not.
    The trial, or None where the program is not made on a kit. Her model is asked nothing."""
    from core.making.kits import made_of_function

    async def nothing_asked(*_args: Any, **_how: Any) -> Any:
        raise RuntimeError("taking up a change asks nothing of her model")

    design, parts, was_asked = await asyncio.to_thread(parts_of, folder)
    kit = next((k for name in design.pieces if (k := kit_named(name))), None) if design.course else None
    name = made_of_function(kit, design.course) if kit is not None else None
    if kit is None or name is None:
        return None
    maker = _Maker(was_asked, ask=nothing_asked, write=nothing_asked, work=work, folder=folder, browser=browser)
    maker.design, maker.parts = with_an_icon(design), parts.copy()
    maker.has = await asyncio.to_thread(_built_of, folder, design)
    maker.last_view = await asyncio.to_thread(_her_view_of, folder)
    maker._diagnosed, maker._tried_for, maker.came_from = await asyncio.to_thread(_mending_of, folder)
    maker.parts.functions[name] = kit.written(course)[name]
    trial = await maker.tried(what="Taking up what else it could be")
    if work.stopped or work.state == "held":
        return None
    if trial.generic_verdict() is True:
        maker.trial = trial
        await maker.kept()
        await _settle_variant_record(asyncio.to_thread(_marked_taken_up, Path(folder), course))
    return trial


def _marked_taken_up(folder: Path, course: dict[str, Any]) -> None:
    """The change taken up, marked so among what else the program could be, with when."""
    from core.rebuilding.her_build_writes import governed

    path = folder / WHAT_ELSE
    try:
        kept = json.loads(path.read_text("utf-8"))
    # not a failure: a change taken up that was never kept beside it has nothing to be marked in.
    except (OSError, ValueError):
        return
    for row in kept.get("tried") or []:
        if row.get("course") == course:
            row["taken_up"] = time.time()
    governed("write_text", path, json.dumps(kept, indent=1, ensure_ascii=False))


def _made_beside_on_its_kit(folder: Path, design: Design) -> list[dict[str, Any]]:
    """What the other programs kept beside this one, made on the same kit, are made of."""
    kits = {k.name for name in design.pieces if (k := kit_named(name))}
    out: list[dict[str, Any]] = []
    for other in sorted(Path(folder).parent.glob("*/program.json")):
        if other.parent == Path(folder):
            continue
        try:
            theirs = Design.model_validate(json.loads(other.read_text("utf-8"))["design"])
        except (OSError, ValueError, KeyError):
            continue
        if theirs.course and kits & {k.name for name in theirs.pieces if (k := kit_named(name))}:
            out.append(theirs.course)
    return out


def parts_of(folder: Path) -> tuple[Design, Parts, str]:
    """A program made before: its design, its parts, and what was asked for."""
    kept = json.loads((Path(folder) / "program.json").read_text("utf-8"))
    return Design.model_validate(kept["design"]), Parts(**kept["parts"]), str(kept.get("asked") or "")


def _her_view_of(folder: Path) -> dict[str, Any]:
    """What she thought of a program when she last looked at it, as it is kept with it; {} where she has not looked."""
    try:
        view = json.loads((Path(folder) / "program.json").read_text("utf-8")).get("her_view")
    # not a failure: a program kept without her view is one she has not looked at.
    except (OSError, ValueError):
        return {}
    return dict(view) if isinstance(view, dict) else {}


def _waiting_for_her_model(call: Callable[..., Awaitable[Any]], work: Work) -> Callable[..., Awaitable[Any]]:
    """An ask of her model that waits where it is for her model to be back, as long as carrying a request out would wait for it
    (core/understanding/carrying_out.py), and only then gives the work up. Bryan, 29 November 2026: "Why are projects and tasks
    canceled when her model runs out when it's not even the one doing a lot of this work?" One ask that found her model away
    gave up the whole try, and the request began again from nothing: its design, what her sources said, all of it, made again."""
    async def asked(*args: Any, **how: Any) -> Any:
        from core.runtime.shutdown_coordinator import is_shutdown_requested
        from core.understanding.carrying_out import AWAY_S, AWAY_TRIES

        for away in range(1, AWAY_TRIES + 1):
            try:
                return await call(*args, **how)
            except HerModelIsAwayError as why:
                if is_shutdown_requested() or away == AWAY_TRIES:
                    raise
                work.waits(f"her model, which is away ({str(why)[:80]}); the work stays where it is")
                logger.info("A step of making waits where it is for her model (%s), %d of %d.", why, away, AWAY_TRIES)
                await asyncio.sleep(AWAY_S * away)
                work.waits("")
        return await call(*args, **how)

    return asked


def _mending_of(folder: Path) -> tuple[dict[str, str], dict[str, list[str]], dict[str, Any]]:
    """What mending a program found and tried, and where it stood when it was last left, as they are kept with it; nothing
    where it was kept without them."""
    try:
        mending = json.loads((Path(folder) / "program.json").read_text("utf-8")).get("mending")
    # not a failure: a program kept before 29 November 2026 has none of this kept with it.
    except (OSError, ValueError):
        return {}, {}, {}
    if not isinstance(mending, dict):
        return {}, {}, {}
    diagnosed = {str(k): str(v) for k, v in (mending.get("diagnosed") or {}).items()}
    tried = {str(k): [str(x) for x in v] for k, v in (mending.get("tried") or {}).items() if isinstance(v, list)}
    stood = mending.get("stood") if isinstance(mending.get("stood"), dict) else {}
    return diagnosed, tried, dict(stood)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@functools.lru_cache(maxsize=1)
def engine() -> str:
    """Which making engine this is: what every file of it says, its pieces with them. A program as far as it goes by one is not
    as far as it goes by another, which may make it what the first could not."""
    here = Path(__file__).resolve().parent
    files = sorted([*here.glob("*.py"), *here.glob("frame.*"), *(here / "pieces").glob("*")])
    return _sha("\n".join(f"{path.name}:{path.read_text(encoding='utf-8', errors='replace')}" for path in files if path.is_file()))


def at_its_end(folder: Path) -> bool:
    """Whether a program was last left as far as it goes as this engine makes it: gone on with from where it stood more than
    once, and nothing came of it. Her own time does not go on with it again (core/agency/what_she_could_do.py). One left so by
    another engine is gone on with once more, and that once is a trial of it as it was left (_as_far_as_it_goes)."""
    _diagnosed, _tried, stood = _mending_of(folder)
    return bool(stood) and stood.get("engine") == engine() and int(stood.get("again") or 0) >= 2


def _built_of(folder: Path, design: Design) -> list[str]:
    """Which of its rules have been built: all of them, where that was not kept."""
    built = json.loads((Path(folder) / "program.json").read_text("utf-8")).get("built")
    return [str(rule) for rule in built] if isinstance(built, list) else [rule.says for rule in design.rules]


def _looks_of_her_others(folder: Path | None) -> list[Look]:
    """The looks of the other programs she has made, beside this one in the folder where she keeps them."""
    if folder is None:
        return []
    out: list[Look] = []
    for kept in sorted(Path(folder).parent.glob("*/program.json")):
        if kept.parent == Path(folder):
            continue
        try:
            look = json.loads(kept.read_text("utf-8")).get("design", {}).get("look")
            if isinstance(look, dict) and look.get("ground"):
                out.append(Look.model_validate(look))
        except (OSError, ValueError, AttributeError) as why:
            logger.info("The look of %s was not read: %s", kept.parent.name, why)
    return out


def _a_folder(where: Path, name: str) -> Path:
    from core.rebuilding.her_build_writes import governed

    base = Path(where) / (re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "program")
    folder, n = base, 1
    while folder.exists() and any(folder.iterdir()):
        n += 1
        folder = base.with_name(f"{base.name}-{n}")
    governed("ensure_directory", folder)
    return folder
