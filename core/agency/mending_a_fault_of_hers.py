"""A fault from her own running, mended by her own loop (Master Todo F15).

A fault she can make again (``core/self_modification/faults_she_can_reproduce.py``) becomes a goal of hers with a
workspace of its own (``core/agency/her_goal_at_work.py``). Its test is written and run there, and only a test that
raises what she raised goes on: that is the defect repair by selection works to. Candidates come from her own Python
first (``proposals_without_a_model``, at the line the fault was raised) and from her model only when one is given; the
fault's test and the tests that name the file judge each. A candidate counts only when tests that passed before were
run on it and held, so a fault in a file no test touches is not mended this way, and the goal says so. A mend is
committed on the goal's branch with its test, as a draft of hers, and offered; her own yes then runs her gates and
takes it into the source she runs on unless it changes her governance (``take_it_herself``).
"""
from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
import logging
import re
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.runtime.errors import record_degradation

if TYPE_CHECKING:
    from core.self_modification.semantic_repair import Propose

logger = logging.getLogger("Aura.MendingAFaultOfHers")

#: A test's verdict in pytest's ``-rA`` summary.
_RESULT = re.compile(r"^(PASSED|FAILED|ERROR|XPASS|XFAIL|SKIPPED)\s+(\S+)", re.MULTILINE)

#: As long as one run of tests is given: as long as one of her gates (her_goal_at_work.GATE_SECONDS).
_RUN_SECONDS = 2400.0
#: The code that finds and judges a repair: when it changes, a fault it could not mend may now be mended.
_HER_MEANS_OF_REPAIR = ("core/self_modification/", "core/agency/mending_a_fault_of_hers.py",
                        "tools/aura_repair_fault_witness.py")


def goal_for(fault: Any) -> str:
    """The goal a fault becomes, in words her goal record keeps."""
    call = fault.call
    return (f"Mend {call.module}.{call.qualname}, which raised {call.error_type.rsplit('.', 1)[-1]} while she ran: "
            f"{call.error_message[:120]}")


async def _governed_run(argv: Sequence[str], *, cwd: Path, env: Mapping[str, str] | None, timeout: float,
                        effect: str) -> tuple[int, str]:
    """A program run in her workspace through the subprocess gateway, inside a governed scope of its own."""
    from core.governance_context import local_internal_governed_scope
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    domain = {"commit": "file_write", "compute": "tool_execution"}[effect]
    source = f"mending_a_fault_of_hers.{effect}"
    with local_internal_governed_scope(source, domain=domain, receipt_prefix="her-mend",
                                       constraints={"artifact": "aura.her_mend.v1", "operation": effect}):
        done = await get_subprocess_gateway().run_async(list(argv), cwd=cwd, env=dict(env) if env is not None else None,
                                                        timeout=timeout, capture_output=True, source=source,
                                                        accelerator_capability="none")
    return done.returncode, ((done.stdout or "") + (done.stderr or ""))


#: How long the web is given, in seconds, for what it says of a fault she is about to mend: her library answers in well
#: under a second, and her research pipeline is bounded at 180 s for a whole inquiry, not one lookup.
_WEB_SECONDS = 60.0


async def _what_her_sources_say(record: Any, fault: Any, source: str = "") -> None:
    """What her library and the web say of a fault she has made again, kept on her goal once, before any change is
    searched for, with where each came from. What is looked up is worked out from her code and the kind of error
    (where_a_fault_lies.what_to_look_up), and where that gives nothing, nothing is. Asked as her own goal work asks (her
    standing grant, core/executive/her_own_passes.py). Bryan, 26 November 2026: "if she consults all her sources to help
    improve/inform decisions and 'how tos' or find solutions for or descriptions of problems"."""
    from core.agency import her_goal_at_work as goals
    from core.executive.her_own_passes import OWN_GOAL_ORIGIN
    from core.runtime.service_access import optional_service
    from core.self_modification.where_a_fault_lies import what_to_look_up

    if any(entry.get("consulted") for entry in record.said if isinstance(entry, dict)):
        return
    engine = optional_service("capability_engine", default=None)
    if engine is None or not hasattr(engine, "execute"):
        return
    call = fault.call
    asked = f"{call.error_type.rsplit('.', 1)[-1]} in {call.qualname}"
    searches = await asyncio.to_thread(what_to_look_up, call, source)
    if not searches:
        return
    context = {"origin": OWN_GOAL_ORIGIN, "intent_source": OWN_GOAL_ORIGIN, "user_facing": False,
               "objective": f"Find out what is known of this error before mending it: {asked}"}
    said: list[str] = []
    # Her library answers each search in well under a second; the web has _WEB_SECONDS for all of them.
    web_until = time.monotonic() + _WEB_SECONDS
    for query in searches:
        for tool, where in (("look_up", "My library"), ("search_the_web", "The web")):
            seconds = 30.0 if tool == "look_up" else web_until - time.monotonic()
            if seconds <= 0:
                said.append(f"{where}, of {query}: not asked (its time had gone on the searches before)")
                continue
            try:
                came = await asyncio.wait_for(engine.execute(tool, {"query": query}, context), timeout=seconds)
            except (TimeoutError, asyncio.TimeoutError, OSError, RuntimeError, TypeError, ValueError) as exc:
                came = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if isinstance(came, dict) and came.get("ok") and came.get("text"):
                said.append(f"{where}, of {query}:\n{came['text']}")
            else:
                why = came.get("error") or came.get("summary") if isinstance(came, dict) else ""
                said.append(f"{where}, of {query}: nothing ({str(why or 'no answer')[:160]})")
    record.said.append({"words": f"What my sources say of {asked}, before I mend it:\n" + "\n\n".join(said),
                        "at": time.time(), "consulted": True, "searched": searches})
    await goals.save(record)


def _what_it_rests_on(call: Any, source: str, root: Path, *, made_again: bool = False, now: int | None = None) -> Any:
    """What a refusal rests on where the function the fault was raised in made the error itself, worked out from her code
    (core/self_modification/what_a_refusal_rests_on.py); None where it did not.

    Her source moves, so it is found by its words until it is made again, and then by ``now``, the line it was raised at.
    One that was recorded when it was made again, and not raised, leaves no line. There a function that builds that kind
    of error at all is taken to have made it, since a report is the easiest thing to silence."""
    from core.self_modification.what_a_refusal_rests_on import what_it_rests_on
    from core.self_modification.where_a_fault_lies import refuses_at

    line = now if now is not None else refuses_at(source, call.qualname, call.error_type, line=call.line,
                                                  message=None if made_again else call.error_message)
    return None if line is None else what_it_rests_on(source, call.qualname, line, call.error_type, root=root, module=call.module)


def _in_a_check() -> dict[str, str]:
    """Use the same check environment for candidate evaluation and final review."""
    from core.self_modification.a_checks_environment import a_checks_environment

    return a_checks_environment(log_prefix="her-mend-logs-")


async def _why_it_is_left(fault: Any, rests: Any, workspace: Path, source: str) -> str:
    """Why a function that made its own error is left as it is; "" only where its check may be wrong.

    That takes all of these, and where one cannot be told, it is left. It raises, and does not only report. It rests on
    what it was given or holds, and on nothing outside. All that runs before it only works things out, so that it can be
    tried (what_a_refusal_rests_on.py). And no call she knows of gets past it: none of her own has come back from it as it
    is now, which she counts while she runs (her_real_calls.py), and none in a test that touches it does. LIVE 30 November
    2026 her real calls said of _coerce_argv that it had been called 745,221 times and had refused one."""
    import subprocess

    from core.agency import her_goal_at_work as goals
    from core.self_modification.her_real_calls import returned_calls_of
    from core.self_modification.what_gets_past_a_check import (
        pytest_invocation,
        what_got_past,
    )

    call = fault.call
    if rests.a_report:
        return "it reports what it found, and goes on"
    if not rests.could_be_the_check:
        return "nothing in it shows that its check is what is wrong"
    came_back = await asyncio.to_thread(returned_calls_of, call.file, call.qualname, source)
    if came_back:
        return f"its check lets others by: {came_back} of my calls have come back from it as it is now"
    tests = await asyncio.to_thread(goals.tests_that_touch, [call.file], Path(workspace))
    if not tests:
        return ""
    plugin, env = await asyncio.to_thread(functools.partial(
        pytest_invocation, file=Path(workspace) / call.file, qualname=call.qualname, checked_at=rests.checked_at, made_at=rests.made_at))
    try:
        _code, output = await _governed_run(
            ["nice", "-n", "10", sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *plugin, *tests],
            cwd=Path(workspace), env={**_in_a_check(), **env}, timeout=_RUN_SECONDS, effect="compute")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        logger.info("whether a call gets past %s could not be found: %s", call.qualname, exc)
        output = ""
    past = what_got_past(output)
    return ("whether any call gets past its check could not be found" if past is None
            else f"its check lets others by, as in {past}" if past else "")


async def _workspace_matches_draft(workspace: Path, commit: str, *, require_clean: bool) -> bool:
    status, snapshot = await _governed_run(
        ["git", "-c", "core.fsmonitor=false", "status", "--porcelain=v2", "--branch", "--untracked-files=no"],
        cwd=workspace, env=None, timeout=30.0, effect="compute",
    )
    lines = snapshot.splitlines()
    return (status == 0 and f"# branch.oid {commit}" in lines
            and (not require_clean or all(line.startswith("# ") for line in lines)))


async def _draft_set_aside(record: Any, workspace: Path, why: str, evidence: Any = "") -> dict[str, Any] | None:
    """Her unlanded draft moved to what she tried before, with why, and her workspace back where the draft began; None
    where that is done or there was no draft, and the goal stalled where the draft could not be moved."""
    offer = dict(record.offer or {})
    if not offer.get("commit") or offer.get("merged_at"):
        return None
    if not record.base or not await _workspace_matches_draft(workspace, offer["commit"], require_clean=True):
        return await _stop(record, "the workspace changed since the draft was offered", evidence, by_design=True)
    status, detail = await _governed_run(
        ["git", "-c", "core.fsmonitor=false", "reset", "-q", "--keep", record.base],
        cwd=workspace, env=None, timeout=60.0, effect="commit",
    )
    if status:
        return await _stop(record, "the refused draft could not be set aside", detail)
    record.offers_before = [*record.offers_before, {**offer, "set_aside": why}]
    record.offer = {}
    return None


async def _made_again_on(fault: Any, revision: str, beside: Path) -> bool | None:
    """Whether the fault's test makes it again on ``revision``, in a checkout of that revision and nothing else; None
    where the run did not show either."""
    from core.agency import her_goal_at_work as goals
    from core.self_modification.faults_she_can_reproduce import reproduce

    scratch = await asyncio.to_thread(tempfile.TemporaryDirectory, prefix="her-fault-source-")
    at = Path(scratch.name) / "source"
    try:
        made = await asyncio.to_thread(goals._git, "worktree", "add", "-q", "--detach", str(at), revision, cwd=beside,
                                       effect="workspace")
        if made.returncode != 0:
            return None
        try:
            run = await reproduce(fault, at)
        finally:
            await asyncio.to_thread(goals._git, "worktree", "remove", "--force", str(at), cwd=beside,
                                    effect="workspace")
    finally:
        await asyncio.to_thread(scratch.cleanup)
    return run.reproduced if run.observed else None


def _the_source_it_was_heard_on(fault: Any) -> str:
    """The commit she was running when the kept call was raised. A fault kept before that was kept gives the last commit
    made before it was first heard."""
    from core.agency import her_goal_at_work as goals

    if fault.source:
        return str(fault.source)
    when = datetime.fromtimestamp(float(fault.first_at), UTC).isoformat()
    found = goals._git("rev-list", "-1", f"--before={when}", "HEAD", cwd=goals.source_root())
    return found.stdout.strip() if found.returncode == 0 else ""


async def _mended_since(record: Any, workspace: Path, fault: Any, head: str, *,
                        tried_now: bool = False) -> dict[str, Any] | None:
    """The goal ended, where the fault's test makes it again on the source she heard it on and not on ``head``, her
    source as it is now without her draft: something else has mended it. None where that is not shown. ``tried_now`` is
    that the test has just been run on ``head`` and did not make it.

    Asked before a draft is carried onto ``head``: a mend made elsewhere is often on the lines the draft changes, and the
    draft then conflicts with the very change that makes it needless.

    LIVE 3 to 18 December 2026: the config attribute her practice between games asked for was put right in her source,
    and nothing in her loop could find that out. Her draft for it, which gives None for every call, was carried onto each
    new commit and refused by the same test of hers, and the goal's record holds 2,182 notes of it. Thirteen more goals
    stood stalled on "its test did not raise what she raised", which said the same of a fault that was mended and of one
    her test could never make."""
    from core.agency import her_goal_at_work as goals

    heard_on = await asyncio.to_thread(_the_source_it_was_heard_on, fault)
    if not heard_on or not head or heard_on == head:
        return None
    if not tried_now and await _made_again_on(fault, head, workspace) is not False:
        return None
    if await _made_again_on(fault, heard_on, workspace) is not True:
        return None
    stopped = await _draft_set_aside(record, workspace, "her source no longer makes the fault without it")
    if stopped is not None:
        return stopped
    record.status = goals.DONE
    record.came_of_it = {"words": f"It is mended in my source already. My test makes it again on {heard_on[:9]}, which I "
                                  f"was running when I heard it, and not on {head[:9]}, my source now.",
                         "at": time.time(), "made_on": heard_on, "not_made_on": head}
    record.said.append({"words": record.came_of_it["words"], "at": record.came_of_it["at"]})
    await goals.save(record)
    return {"slug": record.slug, "status": record.status, "why": record.came_of_it["words"]}


def _ended_before_it_was_heard_last(record: Any, fault: Any) -> bool:
    """Whether a goal that ended has had its fault raised since, so it is hers to work again."""
    return float(fault.last_at) > float((record.came_of_it or {}).get("at") or 0.0)


async def _left_as_it_is(record: Any, workspace: Path, fault: Any, rests: Any, why: str) -> dict[str, Any]:
    """The function left as it is, since it made the error itself and nothing shows that its check is wrong, so a change
    there would stop it saying so: a draft of hers that changed it is set aside, and her workspace goes back to where the
    draft began."""
    stopped = await _draft_set_aside(record, Path(workspace),
                                     "the function made this error itself, and the draft changed it", why)
    if stopped is not None:
        return stopped
    return await _stop(record, f"{fault.call.qualname} makes this error itself, so I leave it as it is: {why}. "
                               f"It rests on {rests.says()}",
                       json.dumps(rests.as_kept()), by_design=True)


class _KeepsRefusing:
    """What a change to a check that may be wrong has to keep: the refusal itself, word for word, and that it still refuses
    something it can be tried with. This holds for every proposer, her model's included."""

    def __init__(self, fault: Any, source: str, rests: Any, root: Path) -> None:
        from core.self_modification.faults_she_can_reproduce import still_refuses_test

        self.fault, self.source, self.rests, self.root = fault, source, rests, root
        self.test = still_refuses_test(fault)

    def _as_changed(self, source: str) -> Any:
        from core.self_modification.what_a_refusal_rests_on import what_it_rests_on
        from core.self_modification.where_a_fault_lies import still_made_at

        call = self.fault.call
        line = still_made_at(self.source, self.rests.made_at[0], source, call.qualname)
        return None if line is None else what_it_rests_on(source, call.qualname, line, call.error_type, root=self.root, module=call.module)

    async def __call__(self, changed: Mapping[str, str]) -> str:
        """Why a change is not one to try, and "" where it is. Some of her files are long, so each is read off her loop."""
        rests = await asyncio.to_thread(self._as_changed, changed[self.fault.call.file])
        return ("it takes away what the function refuses, or rewords it" if rests is None
                else "" if rests.could_be_the_check else "its check could not be tried, to see that it still refuses something")

    def tested(self, sources: Mapping[str, str]) -> dict[str, str]:
        """``sources`` with the test that what they make of the check still refuses something. Where it cannot be written
        it is one that fails, so none written for other sources is run in its place."""
        from core.self_modification.faults_she_can_reproduce import still_refuses_source

        rests = self._as_changed(sources[self.fault.call.file])
        text = still_refuses_source(self.fault, rests) if rests is not None else ""
        return {**sources, self.test: text or f"def {Path(self.test).stem}():\n    raise AssertionError('it cannot be tried')\n"}


async def _gone_to(record: Any, workspace: Path, fault: Any, rests: Any, why: str, *, proposals: int, seconds: float,
                   model: Any) -> dict[str, Any]:
    """A refusal left as it is, and what it rests on gone to. Where it rests on what it was called with, and the call that
    built that was kept, that call is mended as a fault of its own. Its test makes that call again, so where something
    else was the cause, it is not raised again and nothing is changed."""
    from core.agency import her_goal_at_work as goals

    left = await _left_as_it_is(record, workspace, fault, rests, why)
    caller = the_callers_fault(fault) if rests.given else None
    if caller is None:
        return left
    record.said.append({"words": f"I took up {caller.call.qualname}, which built what {fault.call.qualname} "
                                 "refused, as a goal of its own.", "at": time.time()})
    await goals.save(record)
    return {**await mend(caller, proposals=proposals, seconds=seconds, model=model), "for": record.slug}


def the_callers_fault(fault: Any) -> Any:
    """The fault as the call that built what was refused raised it, when her running kept that call (FailedCall
    .caller): it raised what the refusal raised, from below it. None when no such call was kept."""
    from core.self_modification.faults_she_can_reproduce import HeardFault

    call = fault.call
    if call.caller is None:
        return None
    raised = dataclasses.replace(call.caller, error_type=call.error_type, error_message=call.error_message,
                                 below=(f"{call.file}:{call.line} {call.qualname}", *call.below), causes=call.causes,
                                 codes=call.codes)
    return HeardFault(call=raised, subsystem=fault.subsystem, first_at=fault.first_at, last_at=fault.last_at,
                      times=fault.times)


def _the_fault_of(record: Any) -> Any:
    """The fault she heard that ``record`` is the goal of, from what this run heard or else what her state keeps of
    what she heard before; None when it is in neither.

    LIVE 27 November 2026 her mending's first step at a start asked a waiting draft of hers again before the faults
    kept from her last run were heard again here, so its fault was not found, her model was never asked of it, and the
    draft that drops a true report of an unhealthy subsystem went on to her gates."""
    import json

    from core.agency import her_goal_at_work as goals
    from core.self_modification.faults_she_can_reproduce import (
        _from_row,
        faults_heard,
        where_heard_faults_are_kept,
    )

    found = next((fault for fault in faults_heard() if goals.slug_of(goal_for(fault)) == record.slug), None)
    if found is not None:
        return found
    try:
        rows = json.loads(where_heard_faults_are_kept().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    kept = (_from_row(row) for row in rows if isinstance(row, dict)) if isinstance(rows, list) else ()
    return next((fault for fault in kept if fault is not None and goals.slug_of(goal_for(fault)) == record.slug), None)


class InHerWorkspace:
    """Runs tests in her workspace on a candidate's sources, and puts the originals back after."""

    def __init__(self, workspace: Path, original: Mapping[str, str]) -> None:
        self.workspace = Path(workspace)
        self.original = dict(original)

    async def _write(self, sources: Mapping[str, str]) -> None:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        gateway = get_file_write_gateway()
        with local_internal_governed_scope("mending_a_fault_of_hers.candidate", domain="file_write",
                                           receipt_prefix="her-mend-candidate",
                                           constraints={"artifact": "aura.her_mend_candidate.v1",
                                                        "operation": "replace"}):
            for path, text in sources.items():
                await gateway.write_text_async(self.workspace / path, text, source="mending_a_fault_of_hers")

    async def run(self, tests: Sequence[str], sources: Mapping[str, str], *,
                  forcings: Path | None = None, retain_passing_nodes: bool = False) -> tuple[dict[str, bool], str]:
        """``tests`` run on ``sources``; with ``forcings``, once for each of its plans in one session
        (core/self_modification/forcing_session.py), whose verdicts are in its own file."""
        if not tests:
            return {}, ""
        env = _in_a_check()
        plugin: list[str] = []
        if forcings is not None:
            from core.self_modification.forcing_session import pytest_invocation

            plugin, more = pytest_invocation(forcings)
            env.update(more)
        witness_program = Path(__file__).resolve().parents[2] / "tools" / "aura_repair_fault_witness.py"
        scratch = await asyncio.to_thread(tempfile.TemporaryDirectory, prefix="aura-repair-trial-")
        receipt = Path(scratch.name) / "verdicts.json"
        env["AURA_REPAIR_TRIAL_WITNESS"] = str(receipt)
        try:
            await self._write(sources)
            code, text = await _governed_run(
                ["nice", "-n", "10", sys.executable, str(witness_program), "-q", "-rA", "-p", "no:cacheprovider",
                 "-p", "no:randomly", *plugin, *tests], cwd=self.workspace, env=env, timeout=_RUN_SECONDS,
                effect="compute")
            verdicts = await asyncio.to_thread(_trial_verdicts, receipt, code)
        finally:
            try:
                await self._write(self.original)
            finally:
                await asyncio.to_thread(scratch.cleanup)
        results = {}
        for test in tests:
            inside = {node: ok for node, ok in verdicts.items() if node == test or node.partition("::")[0] == test}
            results[test] = bool(inside) and all(inside.values())
            if retain_passing_nodes and not results[test]:
                results.update({node: True for node, ok in inside.items() if ok})
        failures = text[text.find("= FAILURES ="):] if "= FAILURES =" in text else text[-4000:]
        if not verdicts and forcings is None:
            failures = "The repair trial did not return complete pytest evidence.\n" + failures
        return results, failures


def _trial_verdicts(receipt: Path, exit_code: int) -> dict[str, bool]:
    if exit_code not in {0, 1}:
        return {}
    try:
        evidence = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(evidence, dict) or evidence.get("exit_status") != exit_code:
        return {}
    results = evidence.get("results")
    if not isinstance(results, dict) or any(type(value) is not bool for value in results.values()):
        return {}
    return results


def the_lines_it_ran(source: str, path: str, line: int) -> list[tuple[tuple[str, int], float]]:
    """The line a fault was raised at first, then every other line of the function it was raised in.

    What caused a raise is often a line above it: the condition before a ``raise``, the index computed before the
    subscript. The function is the place a fault's evidence points to; the raise is the most suspect line in it.
    """
    import ast

    ranked = [((path, line), 1.0)]
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ranked
    holding = [node for node in ast.walk(tree)
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.lineno <= line <= (node.end_lineno or node.lineno)]
    if not holding:
        return ranked
    innermost = min(holding, key=lambda node: (node.end_lineno or node.lineno) - node.lineno)
    body_from = innermost.body[0].lineno if innermost.body else innermost.lineno
    return ranked + [((path, other), 0.5) for other in range(body_from, (innermost.end_lineno or line) + 1)
                     if other != line]


def her_own_python_first(workspace: Path, at: tuple[str, int],
                         then: Callable[..., Awaitable[list[tuple[str, str]]]] | None = None, error_type: str = "", *,
                         run: Callable[..., Awaitable[tuple[dict[str, bool], str]]] | None = None,
                         passing: Callable[[], Awaitable[Sequence[str] | None]] | None = None,
                         deadline: float | None = None) -> Propose:
    """Her own Python's changes first, at the lines of the function the fault was raised in: the exact ones, then
    semantic repair from her program's values there when ``run`` is given, then the fix templates; then ``then``'s
    (her model's)."""
    import tempfile

    from core.self_modification.semantic_repair import her_own_python

    async def rank(start: Mapping[str, str]) -> list[tuple[tuple[str, int], float]]:
        path, line = at
        return the_lines_it_ran(start.get(path, ""), path, line)

    async def passing_at(start: Mapping[str, str], ranked: Sequence[Any]) -> Sequence[str] | None:
        return await passing() if passing is not None else []

    async def run_forcings(tests: Sequence[str], sources: Mapping[str, str], spec: Path) -> None:
        await run(tests, sources, forcings=spec)

    return her_own_python(repo=workspace, rank=rank, run=run, passing=passing_at,
                          workdir=Path(tempfile.mkdtemp(prefix="her-semantic-repair-")),
                          deadline=(lambda: deadline) if deadline is not None else None, error_type=error_type,
                          then=then, run_forcings=run_forcings if run is not None else None)


async def mend(fault: Any, *, proposals: int, seconds: float,
               model: Callable[[str, int], Any] | None = None) -> dict[str, Any]:
    """Make the fault again in a workspace of hers, search for a change that mends it, and offer the one that does.

    ``model`` makes the search's last proposer for the line of a file the fault is raised at. What it proposes is one
    candidate among the rest, and the tests decide. It is asked nothing else."""
    from core.agency import her_goal_at_work as goals
    from core.self_modification.faults_she_can_reproduce import as_defect, reproduce
    from core.self_modification.repair_by_selection import applied, repair_by_selection

    goal = goal_for(fault)
    slug = goals.slug_of(goal)
    record = goals.load(slug) or goals.GoalRecord(goal=goal, slug=slug)
    if record.status in (goals.OFFERED, goals.MERGED):
        return {"slug": slug, "status": record.status, "why": "already mended or offered"}
    if record.status == goals.DONE and not _ended_before_it_was_heard_last(record, fault):
        return {"slug": slug, "status": record.status, "why": str(record.came_of_it.get("words") or "ended")}
    if goals.governs_her(fault.call.file):
        # LIVE 16 November 2026, 01:11 to 01:35, her loop searched until its deadline for a change to
        # require_governance, the check that refused an ungoverned save. A mend there loosens the check, and her own
        # yes refuses the file anyway.
        why = (f"it was raised in {fault.call.file}, which governs her; her own yes cannot take a change there, so her "
               "loop drafts none")
        if record.status == goals.STALLED and (record.last_check or {}).get("why") == why:
            # Said once: no change to her source makes it hers to change. LIVE 21 November 2026 one refused save
            # heard on every surprise of her mind tick was said again each time, some sixty times in an afternoon.
            return {"slug": slug, "status": record.status, "why": why, "worked": False}
        return await _stop(record, why, fault.call.error_message, by_design=True)
    if record.status in (goals.STALLED, goals.DONE):
        # Taken up again: worked again, so its workspace is brought up to her source before anything runs in it.
        # LIVE 16 November 2026 her drill's retry ran in the workspace of the try before, on the old source.
        record.status, record.came_of_it = goals.WORKING, {}
    try:
        source_head = await asyncio.to_thread(goals.source_head)
        if not source_head:
            raise goals.WorkspaceEvidenceUnavailable("the current source revision could not be read")
        offer = record.offer
        offered = str(offer.get("commit") or "")
        if offered and not offer.get("merged_at") and not offer.get("reverted"):
            workspace = record.workspace
            old_base = record.base
            if old_base != source_head:
                mended = await _mended_since(record, Path(workspace), fault, source_head)
                if mended is not None:
                    return mended
            replayed = await asyncio.to_thread(goals.brought_up, record, source_head)
            if replayed:
                record.carry_offer_to(replayed, previous_base=old_base)
        else:
            workspace = await asyncio.to_thread(goals.ensure_workspace, record)
    except goals.WorkspaceEvidenceUnavailable as exc:
        return {"slug": record.slug, "status": record.status, "why": str(exc), "worked": False}
    if record.base != source_head:
        # A replay conflict leaves the draft intact on its previous source.
        # Neither its reproduction nor its gates can describe today's code.
        return await _stop(
            record,
            "the draft's workspace could not be reconciled with the running source",
            {"workspace_base": record.base, "source_head": source_head, "draft": record.offer.get("commit"),
             "replay_conflict": record.replay_conflict},
        )
    await goals.save(record)
    again = await _her_draft_asked_again(record, workspace, fault)
    if again is not None:
        return again

    file = fault.call.file
    source = await asyncio.to_thread((Path(workspace) / file).read_text, encoding="utf-8")
    sources = {file: source}
    # Found before it is made again: a watchdog's report of a lag or a stall says what happened on the machine then, and
    # no test makes it again. LIVE 27 November 2026 eight of the fifteen faults she held were raised by her own
    # functions, and those her loop took up stalled on "its test did not raise what she raised".
    go_to = functools.partial(_gone_to, record, workspace, fault, proposals=proposals, seconds=seconds, model=model)
    rests = await asyncio.to_thread(_what_it_rests_on, fault.call, sources[file], Path(workspace))
    left = await _why_it_is_left(fault, rests, Path(workspace), sources[file]) if rests is not None else ""
    if left:
        return await go_to(rests, left)
    await _what_her_sources_say(record, fault, sources[file])
    reproduction = await reproduce(fault, workspace)
    if not reproduction.observed:
        return await _stop(record, "the reproduction check did not establish a completed test body", reproduction.output)
    if not reproduction.reproduced:
        return (await _mended_since(record, Path(workspace), fault, record.base, tried_now=True)
                or await _stop(record, "its test did not raise what she raised", reproduction.output))
    # Her source has moved since it was heard, and where it was raised now is where it is made and searched from.
    line = reproduction.raised_line
    if rests is None:
        rests = await asyncio.to_thread(_what_it_rests_on, fault.call, sources[file], Path(workspace), made_again=True, now=line)
        left = await _why_it_is_left(fault, rests, Path(workspace), sources[file]) if rests is not None else ""
        if left:
            return await go_to(rests, left)
    at = (file, line if line is not None else fault.call.line)
    defect = as_defect(reproduction)
    runner = InHerWorkspace(workspace, sources)
    keeps = _KeepsRefusing(fault, sources[file], rests, Path(workspace)) if rests is not None else None

    async def run(tests: Sequence[str], changed: Mapping[str, str]) -> tuple[dict[str, bool], str]:
        if keeps is not None and keeps.test in tests:
            changed = await asyncio.to_thread(keeps.tested, changed)
        return await runner.run(tests, changed)

    if keeps is not None:
        tried, _ = await run([keeps.test], sources)
        if not tried.get(keeps.test):
            return await go_to(rests, "its check could not be tried with anything else")

    async def neighbours() -> list[str] | None:
        named = await asyncio.to_thread(goals.tests_that_touch, [file], Path(workspace))
        named = [test for test in named if test != reproduction.test and not (keeps is not None and test == keeps.test)]
        if not named:
            return []
        passed, _ = await runner.run(named, sources, retain_passing_nodes=True)
        return [test for test, ok in passed.items() if ok]

    held: list[str] | None = None

    async def guarding() -> list[str] | None:
        """The tests that touch the file and pass now, found once: the guard and semantic repair's passing runs."""
        nonlocal held
        if held is None:
            held = await neighbours()
        return held

    async def with_what_it_refuses() -> list[str] | None:
        """The guard, and that the check still refuses something. That alone guards nothing the function does, and her
        Python does not read its runs as ones that went right: what they refused is what may be wrong."""
        guard = await guarding()
        return [*guard, keeps.test] if guard and keeps is not None else guard

    deadline = time.time() + seconds
    lineage = await repair_by_selection(
        defect, sources=sources, neighbours=with_what_it_refuses, run=run, keeps=keeps,
        propose=her_own_python_first(Path(workspace), at, model(*at) if model is not None else None, fault.call.error_type,
                                     run=runner.run, passing=guarding, deadline=deadline),
        proposals=proposals, deadline=deadline,
    )
    best = lineage.best
    if best is None or best.fitness is None or not best.fitness.mends:
        why = lineage.stopped or "no candidate mended it"
        if best is not None and best.fitness is not None and best.fitness.fixed and not best.fitness.guarded:
            why = f"a candidate fixed its test, and no test that passed before guards {file}"
        return await _stop(record, why, lineage.to_json())
    changed, refused = applied(sources, best.edits)
    if refused:
        return await _stop(record, refused, lineage.to_json())
    await runner._write(changed)
    return await _offer(record, workspace, [file, reproduction.test], best, fault,
                        kept_refusing=keeps is not None)


#: The fault being mended now, where one is: her cycle and a goal of hers can each come to one.
_BEING_MENDED: list[Any] = []


async def mend_one(fault: Any, *, proposals: int, seconds: float, model: Callable[[str, int], Any] | None = None) -> dict[str, Any]:
    """``mend``, with no other being made: where one is, this one ``waits``, and nothing of it is touched."""
    if _BEING_MENDED:
        return {"slug": "", "status": "", "why": "another fault of mine is being mended", "waits": True}
    _BEING_MENDED.append(fault)
    try:
        return await mend(fault, proposals=proposals, seconds=seconds, model=model)
    finally:
        _BEING_MENDED.clear()


def _into_her_running_process(fault: Any, before: str, after: str, slug: str) -> dict[str, Any]:
    """Her taken mend loaded into the process she is running (core/self_modification/into_the_running_process.py).

    What cannot be loaded waits for her next start and says why."""
    from core.governance_context import local_internal_governed_scope
    from core.self_modification.into_the_running_process import load_into_this_process

    with local_internal_governed_scope("mending_a_fault_of_hers.load", domain="state_mutation",
                                       receipt_prefix="her-mend-load",
                                       constraints={"artifact": "aura.her_mend_load.v1", "operation": "load"}):
        loaded = load_into_this_process(fault.call.module, before, after, goal=slug, mended_call=fault.call)
    return {"functions": [swap.qualname for swap in loaded.swaps], "waits": list(loaded.waits)}


async def _stop(record: Any, why: str, evidence: Any, *, by_design: bool = False) -> dict[str, Any]:
    """Stall a goal with why. ``by_design`` marks a stop her loop makes on purpose, which is no failure of hers to mend
    (core/agency/what_keeps_failing_her.py)."""
    from core.agency import her_goal_at_work as goals

    record.status = goals.STALLED
    # Not tried again on the same source: a change to her source is what can change the answer.
    record.stalled_on = await asyncio.to_thread(goals.source_head)
    record.said.append({"words": f"Not mended: {why}.", "at": time.time()})
    record.last_check = {"passed": False, "at": time.time(), "why": why,
                         "evidence": str(evidence)[-2000:], "by_design": by_design}
    await goals.save(record)
    return {"slug": record.slug, "status": record.status, "why": why}


async def _offer(record: Any, workspace: Path, files: list[str], best: Any, fault: Any,
                 *, kept_refusing: bool = False) -> dict[str, Any]:
    """Commit the mend and its test on the goal's branch, offer it, and let her own yes run her gates. ``kept_refusing``
    marks a change to a check that was shown to keep its refusal.

    A mend her yes takes is loaded into her running process in the same call, on the same thread, so a mend that
    landed is a mend that was loaded, whatever happens to the coroutine waiting on it."""
    from core.agency import her_goal_at_work as goals

    call = fault.call
    message = (f"Mend {call.module}.{call.qualname}: it raised {call.error_type.rsplit('.', 1)[-1]} while she ran\n\n"
               f"{call.error_message[:300]}\n\nFound by her own running, made again by {files[1]}, mended by "
               f"{best.origin} (repair by selection). Drafted by Aura toward her goal: {record.goal}")
    code, out = await _governed_run(["git", "add", "--", *files], cwd=workspace, env=None, timeout=60.0,
                                    effect="commit")
    if code == 0:
        code, out = await _governed_run(
            ["git", "-c", "core.fsmonitor=false", "-c", "user.name=Aura", "-c", "user.email=aura@localhost",
             "commit", "-q", "-m", message, "--only", "--", *files],
            cwd=workspace, env=None, timeout=60.0, effect="commit")
    if code != 0:
        return await _stop(record, f"her mend could not be committed: {out.strip()[:200]}", out)
    code, head = await _governed_run(["git", "-c", "core.fsmonitor=false", "rev-parse", "HEAD"],
                                    cwd=workspace, env=None, timeout=30.0, effect="compute")
    if code != 0 or not head.strip():
        return await _stop(record, "her committed draft could not be identified", head)
    record.status = goals.OFFERED
    if (record.offer or {}).get("commit"):
        # Kept, not replaced: LIVE 17 November 2026 her drill's mend landed, was taken back out, and vanished from her
        # page when the goal's next draft was offered over it.
        record.offers_before = [*record.offers_before, dict(record.offer)]
    kept = {key: value for key, value in (record.offer or {}).items() if key in ("must_keep", "kept_in")}
    record.offer = {"summary": message.splitlines()[0], "commit": head.strip(), "at": time.time(), "files": files,
                    "origin": best.origin, **kept, **({"kept_refusing": True} if kept_refusing else {})}
    await goals.save(record)
    taken = await _taken_and_loaded(record, fault)
    return {"slug": record.slug, "status": taken.get("record_status", goals.OFFERED), "commit": head.strip(),
            "origin": best.origin, "taken": taken, "loaded": taken.get("loaded") or {}}


async def _taken_and_loaded(record: Any, fault: Any) -> dict[str, Any]:
    """Apply the landed commit to the running process when there is a recorded fault."""
    from core.agency import her_goal_at_work as goals

    def take_and_load() -> dict[str, Any]:
        import subprocess

        taken = goals.take_it_herself(record.slug)
        if taken.get("ok") and fault is not None:
            commit, file = taken["commit"], fault.call.file
            try:
                before = goals._git("show", f"{commit}^:{file}", cwd=record.workspace)
                after = goals._git("show", f"{commit}:{file}", cwd=record.workspace)
                if before.returncode != 0 or after.returncode != 0:
                    raise ValueError("the commit or its parent does not supply the mended file")
                loaded = _into_her_running_process(fault, before.stdout, after.stdout, record.slug)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                record_degradation(
                    "mending_a_fault_of_hers", exc, severity="warning",
                    action="retained the landing and recorded that live adoption could not be completed",
                )
                loaded = {"functions": [], "waits": [f"live adoption could not be completed: {type(exc).__name__}"]}
            taken["loaded"] = {**loaded, "commit": commit}
            goals.note_on_offer(record.slug, loaded={**taken["loaded"], "at": time.time()})
        current = goals.load(record.slug, require_readable=True)
        taken["record_status"] = current.status if current is not None else record.status
        return taken

    try:
        return await asyncio.to_thread(take_and_load)
    except (OSError, RuntimeError, ValueError) as exc:
        record_degradation("mending_a_fault_of_hers", exc, severity="warning",
                           action="left her mend offered for Bryan; her own yes did not run")
        return {"ok": False, "why": f"her own yes did not run: {type(exc).__name__}"}


async def _her_draft_asked_again(record: Any, workspace: Path, fault: Any) -> dict[str, Any] | None:
    """Her draft for the goal, carried onto her source as it is now, asked of her gates again when it was her gates
    that refused it; None when there is no such draft.

    LIVE 17 November 2026, 04:16 to 04:17: her drill's mend passed every gate but governance-lint, which main had
    failed since 1dec3d5b7 for a reason outside her draft. Taken up again, her loop made the fault again in a workspace
    that held her draft, the draft mended it, and she was told "its test did not raise what she raised". Her draft is
    the change; what has to be asked again is her gates, on the source as it is."""
    from core.agency import her_goal_at_work as goals

    offer = record.offer or {}
    refused = any(not (gate or {}).get("passed") for gate in (offer.get("gates") or {}).values())
    if not offer.get("commit") or offer.get("merged_at") or offer.get("reverted") or not refused:
        return None
    ahead = await asyncio.to_thread(goals._revision_count, record.base, "HEAD", workspace=workspace)
    if ahead == 0:
        return None
    if ahead is None:
        return {"slug": record.slug, "status": record.status, "why": "the workspace revision count was unavailable",
                "worked": False}
    if not await _workspace_matches_draft(workspace, offer["commit"], require_clean=False):
        return {"slug": record.slug, "status": record.status,
                "why": "the workspace revision does not match the offered draft",
                "worked": False}
    gate_commit = offer.get("gates_commit")
    gate_source = offer.get("gates_source") or offer.get("asked_again_on")
    judged = (offer.get("gates") or {}).get("outside-check") or {}
    if (judged and not judged.get("passed")
            and gate_commit in (None, offer["commit"]) and gate_source in (None, record.base)):
        # The rejected revision can teach the next search what its changes
        # lost. A replayed revision needs a fresh check before that conclusion.
        if not await _workspace_matches_draft(workspace, offer["commit"], require_clean=True):
            return {"slug": record.slug, "status": record.status,
                    "why": "the refused draft workspace has unoffered changes", "worked": False}
        return await _search_again_keeping_what_was_lost(record, workspace, judged)
    if gate_commit == offer["commit"] and gate_source == record.base:
        rejected = next(
            (name for name, gate in offer["gates"].items()
             if isinstance(gate, Mapping) and gate.get("passed") is False and gate.get("finished") is True),
            None,
        )
        if rejected is not None:
            return await _stop(
                record, f"{rejected} already rejected this draft on the current source",
                offer["gates"][rejected].get("tail", ""), by_design=True,
            )
    file = fault.call.file
    before_status, before = await _governed_run(
        ["git", "-c", "core.fsmonitor=false", "show", f"{record.base}:{file}"], cwd=workspace, env=None,
        timeout=30.0, effect="compute",
    )
    if before_status != 0:
        return {"slug": record.slug, "status": record.status, "why": "the draft or its source revision was unreadable",
                "worked": False}
    left = await _a_draft_that_silences(record, fault, before, Path(workspace))
    if left is not None:
        return await _left_as_it_is(record, workspace, fault, *left)
    record.status = goals.OFFERED
    record.offer = {**offer, "at": time.time(), "asked_again_on": record.base}
    record.said.append({"words": f"My draft is on my source as it is now ({record.base[:9]}); I asked my gates again.",
                        "at": time.time()})
    await goals.save(record)
    taken = await _taken_and_loaded(record, fault)
    return {"slug": record.slug, "status": taken.get("record_status", goals.OFFERED), "commit": offer["commit"],
            "origin": str(offer.get("origin") or ""), "taken": taken, "loaded": taken.get("loaded") or {},
            "why": "her draft asked of her gates again"}


async def _a_draft_that_silences(record: Any, fault: Any, source: str, root: Path) -> tuple[Any, str] | None:
    """What a refusal rests on, and why it is left as it is, where a waiting draft may have stopped it being made; None
    where the draft may stand. ``source`` is as it was before the draft, and ``root`` is where it is."""
    rests = await asyncio.to_thread(_what_it_rests_on, fault.call, source, root)
    if rests is None:
        return None
    if not (record.offer or {}).get("kept_refusing"):
        return rests, "the draft was not shown to keep what it refuses"
    from core.self_modification.her_real_calls import returned_calls_of

    # No call was known to get past it when the draft was made. One of hers may have since.
    came_back = await asyncio.to_thread(returned_calls_of, fault.call.file, fault.call.qualname, source)
    return (rests, f"its check lets others by: {came_back} of my calls have come back from it as it is now") if came_back else None


async def _the_tests_that_pass(workspace: Path, path: str, source: str) -> set[str]:
    """The tests of a written test file that pass in her workspace as it stands, by name. The file is taken away after."""
    env = _in_a_check()
    await InHerWorkspace(workspace, {})._write({path: source})
    try:
        _, text = await _governed_run(["nice", "-n", "10", sys.executable, "-m", "pytest", "-q", "-rA", "-p",
                                       "no:cacheprovider", path], cwd=workspace, env=env, timeout=_RUN_SECONDS,
                                      effect="compute")
    finally:
        await _governed_run(["git", "-c", "core.fsmonitor=false", "clean", "-fq", "--", path], cwd=workspace, env=None,
                            timeout=60.0, effect="commit")
    return {node.split("::")[-1] for word, node in _RESULT.findall(text) if word == "PASSED" and node.startswith(path)}


async def _search_again_keeping_what_was_lost(record: Any, workspace: Path, judged: Mapping[str, Any]) -> dict[str, Any] | None:
    """Her refused draft set aside, and a test of each input it lost committed in its place, so her next search keeps
    them (core/self_modification/what_her_change_must_keep.py); None to search again now, or why the goal stalls.

    Nothing to keep is no new evidence: a search from the same place finds the same draft, so the goal waits for her
    source to change, as a stalled one does."""
    from core.agency import her_goal_at_work as goals
    from core.self_modification.what_her_change_must_keep import (
        keeping_test_source,
        only_these_tests,
        path_of_what_it_must_keep,
    )

    offer = dict(record.offer or {})
    known = {json.dumps(one, sort_keys=True): one for one in [*(offer.get("must_keep") or []),
                                                               *(judged.get("must_keep") or [])]}
    must_keep = list(known.values())
    source = keeping_test_source(must_keep, goal=record.goal, root=workspace)
    path = path_of_what_it_must_keep(record.slug)
    # Each kept test must fail on her refused draft, which lost what it keeps, and pass on the code before it, which
    # had it: one that does neither would hold her next try to a fault or keep nothing (round nine of the red team).
    trial_path = workspace / path
    if source and (trial_path.exists() or trial_path.is_symlink()):
        return {"slug": record.slug, "status": record.status,
                "why": "the next test already exists in the workspace", "worked": False}
    passing_on_the_draft = await _the_tests_that_pass(workspace, path, source) if source else set()
    if source and not await _workspace_matches_draft(workspace, offer["commit"], require_clean=True):
        return {"slug": record.slug, "status": record.status,
                "why": "the workspace changed during the refused draft's trial", "worked": False}
    if not source:
        record.offers_before = [*record.offers_before, {**offer, "set_aside": "the outside check refused it"}]
        record.offer = {"must_keep": must_keep}
        return await _stop(record, "the outside check refused my draft, and nothing it said it lost can be kept as a "
                                   "test, so a search from the same place would find the same draft",
                           str(judged.get("tail") or "")[-1500:])
    code, out = await _governed_run(["git", "-c", "core.fsmonitor=false", "reset", "-q", "--keep", record.base],
                                    cwd=workspace, env=None, timeout=60.0, effect="commit")
    if code == 0:
        record.offers_before = [*record.offers_before, {**offer, "set_aside": "the outside check refused it"}]
        if trial_path.exists() or trial_path.is_symlink():
            record.offer = {"must_keep": must_keep}
            return await _stop(record, "the next test already exists on the source before the draft", path)
        passing_before = await _the_tests_that_pass(workspace, path, source)
        source = only_these_tests(source, passing_before - passing_on_the_draft)
        if not source:
            record.offer = {"must_keep": must_keep}
            return await _stop(record, "the outside check refused my draft, and no test of what it lost passed on the "
                                       "code before it and failed on the draft, so a search from the same place would "
                                       "find the same draft", str(judged.get("tail") or "")[-1500:])
        await InHerWorkspace(workspace, {})._write({path: source})
        code, out = await _governed_run(["git", "add", "--", path], cwd=workspace, env=None, timeout=60.0,
                                        effect="commit")
    if code == 0:
        code, out = await _governed_run(
            ["git", "-c", "core.fsmonitor=false", "-c", "user.name=Aura", "-c", "user.email=aura@localhost", "commit",
             "-q", "-m", f"What my change for this goal must keep: {len(must_keep)} input(s) the outside check said a "
                         f"draft of mine lost\n\nGoal: {record.goal}"],
            cwd=workspace, env=None, timeout=60.0, effect="commit")
    if code != 0:
        return await _stop(record, f"what my refused draft lost could not be committed as a test: {out.strip()[:200]}",
                           out)
    record.offer = {"must_keep": must_keep, "kept_in": path}
    record.status = goals.WORKING
    record.said.append({"words": f"The outside check refused my draft: it lost {len(must_keep)} input(s) that worked. I "
                                 f"set it aside, wrote them as tests in {path}, and searched again keeping them.",
                        "at": time.time()})
    await goals.save(record)
    return None


def _what_it_stalled_on_has_moved(record: Any, file: str, head: str) -> bool:
    """Whether trying a stalled fault again could end differently: the file it was raised in, a test naming that file,
    or her means of repair changed since it stalled. LIVE, 17 and 18 November 2026: one locked database was tried 35
    times, once for each commit to her source, none of which touched what it stood on."""
    from core.agency import her_goal_at_work as goals

    if record.stalled_on == head:
        return False
    if not record.stalled_on or not head:
        return True
    root = goals.source_root()
    shown = goals._git("diff", "--name-only", "-z", "--no-renames", record.stalled_on, head, cwd=root)
    if shown.returncode != 0:
        return True
    changed = set(shown.stdout.split("\0"))
    if file in changed or any(name.startswith(_HER_MEANS_OF_REPAIR) for name in changed):
        return True
    tests = {name for name in changed if name.startswith("tests/") and Path(name).name.startswith("test_")
             and name.endswith(".py")}
    return bool(tests) and any(
        goals.tests_that_touch([file], root, test_paths=tests, revision=revision)
        for revision in (head, record.stalled_on)
    )


async def _keep_her_recent_turns() -> None:
    """Her finished turns and a reading of her memory, kept off her event loop for probation to measure
    (core/agency/her_turns_on_probation.py)."""
    try:
        from core.agency.her_turns_on_probation import keep_her_recent_turns

        await asyncio.to_thread(keep_her_recent_turns)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        from core.runtime.errors import record_degradation

        record_degradation("mending_a_fault_of_hers", exc, severity="warning",
                           action="her turns were not kept this cycle, so probation measures fewer of them")


async def _keep_her_real_calls_of_what_she_may_change() -> None:
    """Her real calls watched for each function she may change next, and what was kept so far written to her state."""
    from core.self_modification.her_real_calls import keep_her_real_calls, watch_what_she_may_change

    try:
        await asyncio.to_thread(watch_what_she_may_change)
        await keep_her_real_calls()
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        record_degradation("her_real_calls", exc, severity="warning",
                           action="her real calls were not kept this cycle; her changes are judged without them")


async def _start_an_outside_comparison_when_due() -> None:
    """The outside benchmarks asked again while a change of hers is on probation, when nobody waits on her."""
    from core.agency import her_goal_at_work as goals
    from core.agency.measuring_her_on_probation import start_a_comparison_when_due

    if goals.change_on_probation() is None:
        return
    try:
        # It says when it starts one; why it did not is in what it returns.
        await asyncio.to_thread(start_a_comparison_when_due)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        record_degradation("measuring_her_on_probation", exc, severity="warning",
                           action="no outside comparison was started; her change stays on probation")


async def mend_the_faults_she_heard(*, seconds: float = _RUN_SECONDS) -> list[dict[str, Any]]:
    """The most frequent fault she heard and has not tried as things now stand, mended: one a cycle, in her idle time.

    Her own Python's proposals are finite, and ``seconds`` bounds the search; a fault that stalled is tried again once
    what it stands on has moved (``_what_it_stalled_on_has_moved``).
    """
    from core.agency import her_goal_at_work as goals
    from core.self_modification.faults_she_can_reproduce import (
        faults_heard,
        keep_what_was_heard,
        mends_undone,
    )

    await keep_what_was_heard()
    await _keep_her_real_calls_of_what_she_may_change()
    # A mend undone in her running process (it faulted after it was loaded) comes back out of her source first.
    taken_back = []
    for slug in dict.fromkeys([*mends_undone(), *goals.mends_undone_on_record()]):
        done = await asyncio.to_thread(goals.take_it_back, slug, "it faulted in her running process after it was "
                                                                  "loaded, so it was undone there")
        taken_back.append({"slug": slug, "status": "taken back" if done.get("ok") else "not taken back",
                           "why": done.get("why") or done.get("revert", "")})
    # Off her loop: settling can run the outside check over her real calls, which takes minutes.
    await _keep_her_recent_turns()
    taken_back += await asyncio.to_thread(goals.settle_probation)
    if taken_back:
        return taken_back
    await _start_an_outside_comparison_when_due()
    # A draft that passed every gate of hers but a judge since changed is the nearest to landing, so it goes first.
    asked = await _ask_again_of_a_draft_that_waits(only_a_changed_judge=True)
    if asked is not None:
        return [asked]
    mended = await _mend_the_next_of(faults_heard(), seconds=seconds)
    if mended is not None:
        return [mended]
    # A way her work keeps failing, on goal after goal, is a goal of hers (it costs one read of her records).
    from core.agency.what_keeps_failing_her import set_what_keeps_failing_her

    await set_what_keeps_failing_her()
    # Nothing heard to mend: a draft of hers that waits on her own yes is asked again, once her source has moved.
    asked = await _ask_again_of_a_draft_that_waits()
    if asked is not None:
        return [asked]
    # Then a change for a cost her running measures, or the judgement of one she made (F16, part 3).
    from core.agency.improving_by_measurement import improve_by_measurement

    return await improve_by_measurement()


async def mend_what_was_heard_in(file: str, *, seconds: float = _RUN_SECONDS) -> dict[str, Any] | None:
    """The most frequent fault she heard in ``file`` and has not tried as things now stand, mended; None where there is
    none. Her healer asks this of a service it could not restart (core/runtime/self_healing.py)."""
    from core.self_modification.faults_she_can_reproduce import faults_heard

    return await _mend_the_next_of([fault for fault in faults_heard() if fault.call.file == file], seconds=seconds)


async def _mend_the_next_of(heard: Sequence[Any], *, seconds: float) -> dict[str, Any] | None:
    """The first of ``heard`` that is not mended, offered or stalled as things now stand, mended; None where none is."""
    from core.agency import her_goal_at_work as goals

    head = await asyncio.to_thread(goals.source_head) if heard else ""
    for fault in heard:
        record = goals.load(goals.slug_of(goal_for(fault)))
        if record is not None and (record.status in (goals.OFFERED, goals.MERGED) or (
                record.status == goals.DONE and not _ended_before_it_was_heard_last(record, fault)) or (
                record.status == goals.STALLED
                and not await asyncio.to_thread(_what_it_stalled_on_has_moved, record, fault.call.file, head))):
            continue
        if record is not None and record.status == goals.STALLED and goals.governs_her(fault.call.file):
            # A fault in what governs her is never hers to change, whatever moved. LIVE 25 and 26 November 2026 the
            # most frequent fault she heard was one of these: it came first every cycle, was said stalled 85 times,
            # and the eight behind it were never tried again.
            continue
        # Her model proposes too, last, once her own Python has nothing left, and its mend is judged as any other is
        # (Bryan, 22 November 2026: "as a last resort ... so long as its checked and verified the same way").
        from core.self_modification.a_mend_her_model_proposes import her_model_as_a_last_resort

        return await mend_one(fault, proposals=sys.maxsize, seconds=seconds, model=her_model_as_a_last_resort)
    return None


#: The code of each gate that judges a change: when it has changed since it refused a draft, its verdict may too.
_JUDGES = {"outside-check": ("outside_bar/",), "her-real-calls": ("core/self_modification/her_real_calls.py",)}


def refused_by_a_judge_since_changed(record: Any, head: str) -> bool:
    """Whether a draft of hers was refused by a gate that judges the change (the outside check, her real calls) whose
    own code has changed since it refused. LIVE 23 to 26 November 2026 her right mend of MorphogenField.diffuse_step was
    refused by a fault of the outside check's, and nothing would ever have asked it again once that fault was fixed."""
    from core.agency import her_goal_at_work as goals

    offer = record.offer or {}
    gates = offer.get("gates") or {}
    refused_by = [name for name in _JUDGES if (gates.get(name) or {}).get("passed") is False
                  and (gates.get(name) or {}).get("finished", True) is not False]
    asked_on = str(offer.get("asked_on") or record.base or "")
    if record.status not in (goals.WORKING, goals.STALLED) or not offer.get("commit") or not refused_by \
            or not asked_on or asked_on == head:
        return False
    shown = goals._git("diff", "--name-only", asked_on, head, cwd=goals.source_root())
    if shown.returncode != 0:
        return False
    changed = shown.stdout.splitlines()
    return any(name.startswith(_JUDGES[judge]) for judge in refused_by for name in changed)


async def _ask_again_of_a_draft_that_waits(*, only_a_changed_judge: bool = False) -> dict[str, Any] | None:
    """The draft of hers that has waited longest on her own yes, asked of her gates again on her source as it now is,
    when that source has moved since it was last asked: one a cycle, and none that changes her own governance.

    A draft is asked again where what made it comes back: a fault heard again, a cost measured again. Where it does not,
    it waited for good. LIVE 22 November 2026: her mend of the subprocess gateway's argument check had waited since 17
    November, after tests that were not its own failed, and her young collection in the MLX worker's lifecycle since
    20 November, after a restart stopped its outside check, both said on her changes page to wait for Bryan.
    """
    import time

    from core.agency import her_goal_at_work as goals

    head = await asyncio.to_thread(goals.source_head)
    if not head or goals.MEASURING_HOLD.exists():
        # Not while a run measures her: her yes would wait, and the draft would count as asked on this source.
        return None
    records = await asyncio.to_thread(goals.all_records)
    waiting = [] if only_a_changed_judge else [
        record for record in records if record.status == goals.OFFERED and record.offer.get("asked_on") != head
        and not any(goals.governs_her(name) for name in record.offer.get("files") or [])]
    if not waiting:
        # A draft a judge refused, asked again once the judge has changed: offered as it was.
        waiting = [record for record in records if not any(goals.governs_her(name) for name in record.offer.get("files") or [])
                   and await asyncio.to_thread(refused_by_a_judge_since_changed, record, head)]
        for record in waiting:
            record.status = goals.OFFERED
            record.said.append({"words": "The gate that refused my draft has changed since, so I asked it again.",
                                "at": time.time()})
    if not waiting:
        return None
    record = min(waiting, key=lambda each: float(each.offer.get("asked_at") or each.offer.get("at") or 0.0))
    fault = await asyncio.to_thread(_the_fault_of, record)
    if fault is not None:
        # Read as her source has the function, which her draft has not changed yet.
        try:
            source = (goals.source_root() / fault.call.file).read_text(encoding="utf-8")
        except OSError:
            source = ""
        left = await _a_draft_that_silences(record, fault, source, goals.source_root())
        if left is not None:
            return await _left_as_it_is(record, record.workspace, fault, *left)
        if record.base != head:
            mended = await _mended_since(record, Path(record.workspace), fault, head)
            if mended is not None:
                return mended
    record.offer = {**record.offer, "asked_on": head, "asked_at": time.time()}
    previous_base = record.base
    try:
        replayed = await asyncio.to_thread(_brought_up, record, head)
    except (RuntimeError, OSError) as exc:
        record_degradation("her_goal_at_work", exc, severity="warning",
                           action="her waiting draft was not asked again: its workspace could not be brought up")
        return {"slug": record.slug, "status": record.status, "why": f"{type(exc).__name__}: {exc}"[:240]}
    if not replayed:
        return await _stop(
            record,
            "the draft's workspace could not be reconciled with the running source",
            {"workspace_base": record.base, "source_head": head, "draft": record.offer.get("commit"),
             "replay_conflict": record.replay_conflict},
        )
    record.carry_offer_to(replayed, previous_base=previous_base)
    await goals.save(record)
    done = await _taken_and_loaded(record, fault)
    return {"slug": record.slug, "status": done.get("record_status", record.status),
            "loaded": done.get("loaded") or {},
            "why": str(done.get("why") or ("taken" if done.get("ok") else ""))}


def _brought_up(record: Any, head: str) -> str:
    """Her draft carried onto her source as it is now (her_goal_at_work.brought_up, which her own yes asks too)."""
    from core.agency import her_goal_at_work as goals

    return goals.brought_up(record, head)


__all__ = ["InHerWorkspace", "goal_for", "her_own_python_first", "mend", "mend_the_faults_she_heard", "mend_what_was_heard_in",
           "the_callers_fault"]
