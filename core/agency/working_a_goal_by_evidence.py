"""A goal of hers in her own source, worked from what her code and her records show. Her model has no part in where it
goes.

Until 30 November 2026 a pass at such a goal offered her model one tool at a time, and it wrote what to search for, which
file to open and what to change. Of 364 steps it was offered, 254 were let go for want of a call that could be used, and
106 of 110 that were to change something. In six days it made 72 reads, 64 searches and one change. Bryan: "Why is the
model directing this when it should be the system? The model will hallucinate."

A pass now goes by what is there:

- Where it begins is shown by the goal itself, or by what she has kept. It names one of her files or functions. Or it is
  about a way her goals stop, or about her acts of one sort that come to nothing, and a line of her code said why
  (core/self_modification/where_her_code_says_it.py).
- From there it follows the functions of hers that what was said rests on, the nearest first
  (core/self_modification/what_a_refusal_rests_on.py).
- Where one of them failed as she ran, in a call she kept, that fault is mended as any fault of hers is
  (core/agency/mending_a_fault_of_hers.py): made again as a test, with a change to it judged by the tests.
- Where none did, it says how far it got and what would show more. It is worked again when any of that has moved.

A fault found that way is one the goal rests on, which does not show that it is what the goal is about. So it is said
that way, and what comes after shows the rest.
"""
from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import logging
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.wall_clock import monotonic_time

logger = logging.getLogger("Aura.WorkingAGoal")

__all__ = ["Place", "by_evidence", "evidence_of", "places_of"]

#: Where her source is kept, from the top of it.
HERS = ("core", "interface", "skills")
#: How long one pass follows her code for, in seconds. It takes no model, and goes on from there in the next.
FOLLOWS_FOR_S = 30.0
#: How many of the places it got to are named in what it says.
NAMED = 5
_FILE = re.compile(r"(?<![\w./-])([\w./-]+\.py)(?::(\d+))?")
_NAME = re.compile(r"(?<![\w./])[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")


@dataclass(frozen=True)
class Place:
    """Somewhere in her code a goal leads to: a function of hers, the line in it where there is one, and how it is known."""

    file: str
    qualname: str
    line: int
    known_by: str

    @property
    def module(self) -> str:
        return self.file.removesuffix(".py").removesuffix("/__init__").replace("/", ".")

    @property
    def key(self) -> str:
        return f"{self.file}::{self.qualname}"


# ── where it begins ─────────────────────────────────────────────────────────


def _source(root: Path, file: str) -> str:
    """A file of her source; "" where it is not one, or cannot be read."""
    path = (root / file).resolve()
    if not any((root / top).resolve() in path.parents for top in HERS) or path.suffix != ".py":
        return ""
    try:
        return path.read_text(encoding="utf-8")
    # not a failure: a name that only looks like one of her files is none of them.
    except (OSError, UnicodeDecodeError):
        return ""


def _functions(source: str) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Each function in ``source``, by its name with the classes it is in."""
    out: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}

    def gather(body: Iterable[ast.AST], within: str) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[within + node.name] = node
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                gather(node.body, f"{within}{node.name}.")

    try:
        gather(ast.parse(source).body, "")
    except (SyntaxError, ValueError):
        return {}
    return out


def _function_at(source: str, line: int) -> str:
    holding = [(node.lineno, name) for name, node in _functions(source).items() if node.lineno <= line <= (node.end_lineno or node.lineno)]
    return max(holding)[1] if holding else ""


def _named(goal: str, root: Path) -> list[Place]:
    """The files and functions of hers a goal names: by a path, with its line or not, or by the name of one that is hers
    and no other's."""
    from core.agency import her_goal_at_work as goals

    out: list[Place] = []
    for file, line in _FILE.findall(goal):
        source = _source(root, file)
        if source and line:
            qualname = _function_at(source, int(line))
            if qualname:
                out.append(Place(file, qualname, int(line), f"the goal names {file}:{line}"))
    for name in dict.fromkeys(_NAME.findall(_FILE.sub(" ", goal))):
        parts = name.split(".")
        for at in range(len(parts) - 1, 0, -1):
            file = "/".join(parts[:at]) + ".py"
            if ".".join(parts[at:]) in _functions(_source(root, file)):
                out.append(Place(file, ".".join(parts[at:]), 0, f"the goal names {name}"))
                break
        else:
            # A word on its own names one of hers only where it could be no other word.
            if len(parts) == 1 and "_" in name.strip("_"):
                shown = goals._git("grep", "-n", "-E", rf"^[[:space:]]*(async )?def {name}\(", "--", *HERS, cwd=root).stdout.splitlines()
                if len(shown) == 1:
                    file, line, _rest = shown[0].split(":", 2)
                    qualname = _function_at(_source(root, file), int(line))
                    if qualname:
                        out.append(Place(file, qualname, 0, f"the goal names {name}"))
    return out


def _said_by(reasons: Iterable[str], root: Path, known_by: str) -> list[Place]:
    """The lines of her code that said ``reasons``, the one that said most of them first."""
    from core.agency import her_goal_at_work as goals
    from core.self_modification.where_her_code_says_it import (
        who_said,
        words_to_look_for,
    )

    times = Counter(reasons)
    said: Counter[tuple[str, str, int]] = Counter()
    for reason, count in times.items():
        words = words_to_look_for(reason)
        if not words:
            continue
        shown = goals._git("grep", "-l", "-F", *(part for one in words for part in ("-e", one)), "--", *HERS, cwd=root).stdout
        sources = {file: _source(root, file) for file in shown.splitlines() if file.endswith(".py")}
        line = who_said(reason, sources)
        if line is not None and line.qualname:
            said[line.file, line.qualname, line.line] += count
    return [Place(*where, known_by.format(times=count, of=sum(times.values()))) for where, count in said.most_common()]


def _why_her_acts_came_to_nothing(goal: str) -> tuple[str, list[str]]:
    """The sort of act an objective she set out on from what she measured is about, where ``goal`` is one of its causes,
    and why each of those that came to nothing says it did, as far back as that is kept."""
    from core.agency.projects import get_ledger
    from core.container import ServiceContainer

    sort = next((str(project.measured.get("of") or "") for project in get_ledger().all()
                 if project.measured.get("measure") != "way" and goal in (project.measured.get("causes") or [])), "")
    chooser = getattr(ServiceContainer.get("her_own_time", default=None), "chooser", None)
    if not sort or chooser is None:
        return sort, []
    return sort, [str(chosen.came["what"]) for chosen in chooser.choices(last=sys.maxsize)
                  if chosen.kind == sort and chosen.came.get("what") and not chosen.came.get("put_down")
                  and not chosen.came.get("declined") and float(chosen.came.get("got") or 0.0) <= 0.0]


def places_of(goal: str) -> list[Place]:
    """Where in her code ``goal`` begins, each once and the surest first; [] where nothing she has shows it. Reads her
    source: call it off her event loop."""
    from core.agency import her_goal_at_work as goals
    from core.agency.what_keeps_failing_her import what_it_stops_on

    root = Path(goals.source_root())
    found = _named(goal, root)
    stops = what_it_stops_on(goal)
    if stops:
        found += _said_by([stops], root, "it says why my goals stop")
    sort, reasons = _why_her_acts_came_to_nothing(goal)
    if reasons:
        found += _said_by(reasons, root, f"it says why {{times}} of {{of}} of my acts to {sort} came to nothing")
    return list({place.key: place for place in reversed(found)}.values())[::-1]


def evidence_of(goal: str) -> str:
    """What a goal goes by now, as one digest: where it begins, what those functions are, and the faults she has heard.
    While it is the same, another pass would come to the same."""
    from core.agency import her_goal_at_work as goals
    from core.self_modification.faults_she_can_reproduce import faults_heard
    from core.self_modification.where_a_fault_lies import version_of

    root = Path(goals.source_root())
    places = [(place.key, version_of(_source(root, place.file), place.qualname)) for place in places_of(goal)]
    heard = sorted(repr(fault.call.fingerprint) for fault in faults_heard())
    return hashlib.sha256(json.dumps([places, heard]).encode("utf-8")).hexdigest()[:16]


# ── where it leads ──────────────────────────────────────────────────────────


def _leads_to(place: Place, root: Path) -> list[Place]:
    """The functions of hers that what a place says rests on; where no line is meant, what the whole of it comes back with
    or raises."""
    from core.self_modification.what_a_refusal_rests_on import functions_it_rests_on

    source = _source(root, place.file)
    function = _functions(source).get(place.qualname)
    if function is None:
        return []
    lines = [place.line] if place.line else [node.lineno for node in ast.walk(function) if isinstance(node, (ast.Return, ast.Raise))]
    met = dict.fromkeys(one for line in lines
                        for one in functions_it_rests_on(source, place.qualname, line, root=root, module=place.module))
    return [Place(module.replace(".", "/") + ".py", name, 0, f"{place.qualname} rests on it") for module, name in met]


def _heard_at(place: Place, faults: Iterable[Any]) -> list[Any]:
    """The faults she heard that were raised in a place, or went through it to where they were raised."""

    def through(call: Any) -> bool:
        return any(frame.partition(":")[0] == place.file and frame.rpartition(" ")[2] == place.qualname for frame in call.below)

    return [fault for fault in faults if (fault.call.file, fault.call.qualname) == (place.file, place.qualname) or through(fault.call)]


def _follow(ahead: list[Place], looked: set[str], faults: list[Any], root: Path, until: float) -> tuple[list[Place], list[tuple[Place, Any]]]:
    """Follow her code from ``ahead``, the nearest first, until a fault she heard is met or it is ``until``: what is still
    ahead, and each fault met with where. What has been looked at is added to ``looked``."""
    ahead = list(ahead)
    while ahead and monotonic_time() < until:
        place = ahead.pop(0)
        if place.key in looked:
            continue
        looked.add(place.key)
        ahead += [one for one in _leads_to(place, root) if one.key not in looked]
        met = _heard_at(place, faults)
        if met:
            return ahead, [(place, fault) for fault in met]
    return ahead, []


# ── a pass ──────────────────────────────────────────────────────────────────


async def _what_became_of(fault: Any, since: float) -> tuple[str, str, bool]:
    """What has become of a fault: ``mended``, with its commit, where that was since ``since``; ``waits`` where a mend of
    it waits or is being made; ``left`` where it could not be mended as things now stand. It is mended here first, where
    it has not been tried, and whether it was is the last."""
    from core.agency import her_goal_at_work as goals
    from core.agency import mending_a_fault_of_hers as mending
    from core.self_modification.a_mend_her_model_proposes import (
        her_model_as_a_last_resort,
    )

    slug = goals.slug_of(mending.goal_for(fault))

    def stands() -> tuple[str, str]:
        record = goals.load(slug)
        offer = dict(record.offer or {}) if record is not None else {}
        if record is None or record.status == goals.WORKING:
            return "", ""
        if record.status == goals.MERGED:
            # One mended before this goal was set is not what it is about.
            return ("mended", str(offer.get("commit") or "")) if float(offer.get("merged_at") or 0.0) >= since else ("left", "")
        if record.status == goals.OFFERED:
            return "waits", ""
        head = goals.source_head()
        return ("", "") if mending._what_it_stalled_on_has_moved(record, fault.call.file, head) else ("left", "")

    came = await asyncio.to_thread(stands)
    if came[0]:
        return *came, False
    done = await mending.mend_one(fault, proposals=sys.maxsize, seconds=mending._RUN_SECONDS, model=her_model_as_a_last_resort)
    if done.get("waits"):
        return "waits", "", False
    after = await asyncio.to_thread(stands)
    return *(after if after[0] else ("left", "")), True


def _what_would_show_more(places: list[Place], looked: set[str]) -> str:
    """What it says where nothing of it can be mended as things now stand: how far it got, and what would show more."""
    if not places:
        return ("Nothing I have shows where in my code this is. It names none of my files or functions, and no line of my code "
                "said why something like it came to nothing. One that did, or a call of mine that failed for it, would show me.")
    began = "; ".join(f"{place.qualname} in {place.file} ({place.known_by})" for place in places[:NAMED])
    return (f"I began from {began}. Of the {len(looked)} functions of mine I followed from there, none has failed in a call I "
            "kept and can mend as it stands. A call that fails in one of them would show me what to change.")


async def by_evidence(record: Any) -> dict[str, Any]:
    """One pass at ``record``'s goal, by what is there: what was done, in the form a pass is kept in, with how far the
    following has got (``case``), and ``done`` or ``needs`` in words where it ended."""
    from core.agency import her_goal_at_work as goals
    from core.self_modification.faults_she_can_reproduce import faults_heard

    root = Path(goals.source_root())
    evidence = await asyncio.to_thread(evidence_of, record.goal)
    case = dict(record.case or {})
    if case.get("evidence") != evidence:
        places = await asyncio.to_thread(places_of, record.goal)
        case = {"evidence": evidence, "began": [asdict(place) for place in places], "ahead": [asdict(place) for place in places], "looked": []}
    places, ahead = ([Place(**one) for one in case[name]] for name in ("began", "ahead"))
    looked, faults, calls = set(case["looked"]), faults_heard(), []

    def kept(**more: Any) -> dict[str, Any]:
        return {"tool_calls": calls, "content": "", "turns": 1, "case": {**case, "ahead": [asdict(place) for place in ahead], "looked": sorted(looked)}, **more}

    def did(tool: str, args: dict[str, Any], came: dict[str, Any]) -> None:
        calls.append({"id": f"pass_{record.passes + 1}_{len(calls)}", "tool": tool, "args": args,
                      "result": json.dumps(came), "observed": came})

    until, tried = monotonic_time() + FOLLOWS_FOR_S, False
    while ahead and not tried and monotonic_time() < until:
        before = len(looked)
        ahead, met = await asyncio.to_thread(_follow, ahead, looked, faults, root, until)
        if len(looked) > before:
            did("followed_her_code", {"from": [place.key for place in places[:NAMED]]}, {"ok": True, "functions": len(looked) - before, "ahead": len(ahead)})
        # One whose mend was tried before, or was over before the goal was set, is gone past. A mend takes as long as it
        # takes, so a pass that tries one ends with it.
        for place, fault in met:
            what = f"{fault.call.module}.{fault.call.qualname}"
            try:
                became, commit, tried_now = await _what_became_of(fault, float(record.started_at))
            except (OSError, RuntimeError, ValueError, TypeError) as why:
                record_degradation("working_a_goal", why, severity="warning", action="a fault a goal rests on was not mended in this pass")
                became, commit, tried_now = "waits", "", True
            tried = tried or tried_now
            did("mended_a_fault" if became != "left" or tried_now else "went_past_a_fault", {"of": what, "met_at": place.key},
                {"ok": became == "mended", "became": became, **({"commit": commit} if commit else {})})
            if became == "mended":
                return kept(done=f"What this goal leads to rests on {what}, which raised {fault.call.error_type.rpartition('.')[2]} as I ran, "
                                 f"and that is mended ({commit[:9]}). Whether it was what this goal is about is for what comes next to show.")
            if became == "waits":
                # It is come back to: what has been looked at stays so, but for where this was met.
                looked.discard(place.key)
                ahead = [place, *ahead]
                return kept()
    if not ahead:
        return kept(needs=_what_would_show_more(places, looked))
    return kept()
