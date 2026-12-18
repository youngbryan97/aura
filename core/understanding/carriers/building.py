"""A program asked for: made, put where it can be used, started, and every rule of it told by whether its test holds.

The engine is core/making. Here it is reached for a request in anybody's words, what it made is put where a person keeps
such a thing, and it is started there to see that it runs.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from core.runtime.wall_clock import monotonic_time
from core.understanding.carrying_out import CameTo, Tell
from core.understanding.her_model_between_turns import ask as _ask
from core.understanding.her_model_between_turns import write as _write
from core.understanding.requests_of_her import Part, Request
from core.understanding.workbench import Work, get_workbench, this_work

logger = logging.getLogger("Aura.Understanding.Building")

__all__ = ["build", "change", "runs_here"]

#: How long an app may take to have a process once it is opened.
STARTS_WITHIN_S = 20.0


def _room_to_think() -> dict[str, Any]:
    """How her model is given room to think where she is asked what she thinks of what she made: in the mode that opens her
    thinking channel, with as much room as her thinking has been measured to take (core/brain/llm/thinking_reserve.py)."""
    from core.brain.llm.thinking_reserve import reserve_tokens
    from core.runtime.service_access import resolve_inference_gate

    client = getattr(resolve_inference_gate(default=None), "_mlx_client", None)
    room = int(reserve_tokens(str(getattr(client, "model_path", "") or "")))
    return {"cognitive_mode": "reflective", **({"private_channel_budget": room} if room else {})}


async def _her_eyes(prompt: str, png: str) -> str:
    """What her eyes see in a screen of what she made."""
    from core.making.her_view import her_eyes

    return await her_eyes(prompt, png)


def _builds() -> Path:
    from core.skills.changing_a_program import where_builds_are

    return where_builds_are()[-1]


def runs_here(app: Path, *, within_s: float = STARTS_WITHIN_S) -> bool:
    """Whether an application, opened, has a process of its own: it did not refuse to start or fall over at once."""
    import psutil

    from core.governance_context import local_internal_governed_scope
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    with local_internal_governed_scope("building.open", domain="tool_execution"):
        get_subprocess_gateway().run(["open", "-g", str(app)], timeout=30, source="building.open",
                                     accelerator_capability="none")
    inside = str(app / "Contents" / "MacOS")
    until = monotonic_time() + within_s
    while monotonic_time() < until:
        if any(str(p.info.get("exe") or "").startswith(inside) for p in psutil.process_iter(["exe"])):
            return True
        time.sleep(0.5)
    return False


def _places_named(words: str) -> list[Path]:
    """The folders of the person's own that their words name, by the names the folders have."""
    said = set(re.findall(r"[\w-]+", words.casefold()))
    return sorted(folder for folder in Path.home().iterdir()
                  if folder.is_dir() and not folder.name.startswith(".") and folder.name.casefold() in said
                  and folder.name.casefold() not in {"applications", "library"})


def _linked_in(folder: Path, thing: Path, name: str) -> Path | None:
    """A link to what was made in a folder, under its name; nothing of anybody else's is replaced."""
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    link = folder / (thing.name if thing.suffix == ".app" else f"{name}{thing.suffix}")
    if link.exists() and not link.is_symlink():
        return None
    with local_internal_governed_scope("building.link", domain="file_write"):
        get_file_write_gateway().replace_symlink(link, thing, source="building.link")
    return link


async def _put_where_it_belongs(made: Any, request: Request) -> tuple[list[Part], dict[str, Any]]:
    """The program where it can be used: an application installed and started, a site opened, a tool given its command;
    linked in every folder of theirs they named. What is so of each."""
    parts: list[Part] = []
    places: dict[str, Any] = {}
    if made.design.kind in {"game", "app"}:
        from core.rebuilding.as_a_mac_app import as_a_mac_app

        try:
            from core.making.pictures import icon_at

            thing = await asyncio.to_thread(as_a_mac_app, made.path, made.design.name, accent=made.design.look.accent,
                                            picture=await asyncio.to_thread(icon_at, made.folder))
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as why:
            return [Part("it is installed as an application", "unmet", f"{type(why).__name__}: {why}"[:300])], places
        places["app"] = str(thing)
        parts.append(Part(f"it is installed, at {thing}", "met" if await asyncio.to_thread(thing.is_dir) else "unmet", "it is there"))
        ran = await asyncio.to_thread(runs_here, thing)
        parts.append(Part("it starts", "met" if ran else "unmet",
                          "opened, and its process is running" if ran else "opened, and no process of it appeared"))
    elif made.design.kind == "tool":
        thing = await asyncio.to_thread(_its_command, made)
        places["command"] = str(thing)
        parts.append(Part(f"it can be run, as {thing}", "met" if await asyncio.to_thread(thing.is_file) else "unmet", "its command is there"))
    else:
        thing = made.path
        parts.append(Part(f"it is on disk, at {thing}", "met" if await asyncio.to_thread(thing.is_file) else "unmet", "it is there"))
    for folder in await asyncio.to_thread(_places_named, request.whole):
        link = await asyncio.to_thread(_linked_in, folder, thing, made.design.name)
        if link is not None:
            places[f"in {folder.name}"] = str(link)
        parts.append(Part(f"it is in {folder.name}", "met" if link is not None and await asyncio.to_thread(link.exists) else "unmet",
                          str(link) if link is not None else "something else of that name is there"))
    work = this_work()
    if work is not None:
        work.made(made.design.name, str(thing))
    return parts, places


def _its_command(made: Any) -> Path:
    """A tool as one command, beside what it runs."""
    from core.governance_context import local_internal_governed_scope
    from core.making.tools import languages
    from core.rebuilding.her_build_writes import governed
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    name = re.sub(r"[^a-z0-9]+", "-", made.design.name.lower()).strip("-") or "tool"
    language = languages().get(made.design.language.lower()) or languages()["python"]
    out = made.folder / "program"
    if language.build:
        with local_internal_governed_scope("building.tool", domain="tool_execution"):
            get_subprocess_gateway().run([part.format(file=str(made.path), out=str(out)) for part in language.build], timeout=180,
                                         check=True, source="building.tool", accelerator_capability="none")
    run = " ".join(f'"{part.format(file=str(made.path), out=str(out))}"' for part in language.run)
    command = made.folder / name
    governed("write_text", command, f"#!/bin/sh\nexec {run} \"$@\"\n")
    with local_internal_governed_scope("building.tool", domain="tool_execution"):
        get_subprocess_gateway().run(["chmod", "755", str(command)], timeout=10, source="building.tool", accelerator_capability="none")
    return command


async def build(request: Request, tell: Tell) -> CameTo:
    """Make what the request describes, or go on with what is missing of it."""
    from core.making import maker
    from core.making.which_kind import PROGRAM_TYPE, program_type_answer
    from core.making.pictures import by_her

    from contextlib import nullcontext

    from core.rebuilding.her_build_writes import bounded_build_storage
    from core.understanding.project_lifecycle import check_build_write, project_root, require_experiment_room
    from core.understanding.requests_of_her import HERSELF, get_requests_of_her

    experiment = project_root(request) if request.experiment else None
    pending = request.waits_on()
    if request.conversation == HERSELF and experiment is None and not request.made.get("page"):
        return CameTo(how="checked project custody", came_to="Self-directed builds require an experiment workspace.")
    page = Path(str(request.made.get("page") or ""))
    folder = page.parent if request.made.get("page") and await asyncio.to_thread(page.is_file) else None
    scope = nullcontext()
    if experiment is not None:
        def within_workspace() -> bool:
            return experiment.resolve() == experiment and (folder is None or folder.resolve().is_relative_to(experiment))

        if not await asyncio.to_thread(within_workspace):
            return CameTo(how="checked project custody", came_to="The project is outside its experiment workspace.")
        ledger = get_requests_of_her()
        if not request.retained_at:
            await asyncio.to_thread(require_experiment_room, ledger, new=False)
        scope = bounded_build_storage(lambda path, size: check_build_write(request, ledger, path, size))

    async with _a_browser(experiment=experiment) as browser:
        paints, eyes = (None, None) if experiment is not None else (by_her, _her_eyes)
        with scope:
            if folder is None:
                answered = next((ask for ask in reversed(request.asks) if ask.about == PROGRAM_TYPE), None)
                kind = program_type_answer(answered.answer, preview=request.experiment) if answered is not None else None
                made = await maker.make(request.whole, ask=_ask, write=_write, work=_this(request), where=experiment or _builds(), browser=browser,
                                        when_kept=_keeps(request), paints=paints, eyes=eyes, thinking=_room_to_think(),
                                        confirmed_kind=kind)
            elif request.added and not await asyncio.to_thread(_taken_in, folder, request.added[-1]):
                made = await maker.change(folder, "\n".join(request.added), ask=_ask, write=_write, work=_this(request), browser=browser, paints=paints, eyes=eyes, thinking=_room_to_think())
            else:
                made = await maker.mend(folder, ask=_ask, write=_write, work=_this(request), browser=browser, paints=paints, eyes=eyes, thinking=_room_to_think())
    if made is None:
        if (question := request.waits_on()) is not None and question is not pending and question.about == PROGRAM_TYPE:
            return CameTo(how="checked the design requirements", came_to="The design is waiting for a program type.",
                          parts=[Part("the program type is specified", "unknown", "A clarification is open in Work.")],
                          again=False, waiting_for_answer=True)
        return CameTo(how="read what was asked as a design", came_to="no design of it could be had",
                      parts=[Part("the program exists", "unmet", "no design of it came that held everything asked")])
    return await _as_it_came_out(request, made)


@asynccontextmanager
async def _project_variant(request: Request) -> AsyncIterator[tuple[Path, Any, Work] | None]:
    """Open the saved project under exclusive custody until its edits settle."""
    from contextlib import nullcontext

    from core.rebuilding.her_build_writes import bounded_build_storage
    from core.understanding.carrying_out import _bench_kept
    from core.understanding.project_lifecycle import autonomous_project_edit, check_build_write, project_root
    from core.understanding.requests_of_her import get_requests_of_her

    ledger = get_requests_of_her()
    async with autonomous_project_edit(request, ledger) as admitted:
        if not admitted or not request.made.get("page"):
            yield None
            return
        page = Path(str(request.made["page"]))
        folder = page.parent
        experiment = project_root(request) if request.experiment else None

        def owns_page() -> bool:
            return page.is_file() and (
                experiment is None or (
                    experiment.resolve() == experiment and folder.resolve().is_relative_to(experiment)
                )
            )

        if not await asyncio.to_thread(owns_page):
            yield None
            return

        storage = nullcontext() if experiment is None else bounded_build_storage(
            lambda path, size: check_build_write(request, ledger, path, size),
        )
        bench = get_workbench().begin(request.id, request.said, request.effect)
        ended = "stopped"
        try:
            async with _a_browser(experiment=experiment) as browser:
                with storage:
                    yield folder, browser, bench
            ended = "done"
        finally:
            if request.user_held and not bench.stopped:
                bench.hold()
            else:
                bench.finished("stopped" if bench.stopped else ended)
            await _bench_kept()


async def what_else_it_could_be(request: Request, *, within_s: float, stop: Callable[[], bool] | None = None) -> tuple[int, int] | None:
    """Try changes in the project's workspace and count what held."""
    from core.making import maker

    async with _project_variant(request) as workspace:
        if workspace is None:
            return None
        folder, browser, work = workspace
        tried = await maker.what_else(
            folder, work=work, browser=browser, most=None, within_s=within_s,
            stop=lambda: work.stopped or bool(request.user_held) or (stop is not None and stop()),
        )
    verdicts = [trial.generic_verdict() for _change, trial in tried]
    return sum(value is not None for value in verdicts), sum(value is True for value in verdicts)


async def taken_up(request: Request, course: dict[str, Any]) -> bool | None:
    """Keep a change that passed the project's checks in its workspace."""
    from core.making import maker

    async with _project_variant(request) as workspace:
        if workspace is None:
            return None
        folder, browser, work = workspace
        trial = await maker.taken_up(folder, course, work=work, browser=browser)
    return None if trial is None else trial.generic_verdict()


async def change(request: Request, tell: Tell) -> CameTo:
    """Change a program she made to what was asked, everything that held still held to."""
    if request.experiment:
        return await build(request, tell)

    from core.making import maker
    from core.making.pictures import by_her
    from core.rebuilding.rebuilding_a_program import the_build_meant
    from core.skills.changing_a_program import where_builds_are

    page = Path(str(request.made.get("page") or ""))
    folder = page.parent if request.made.get("page") and await asyncio.to_thread(page.is_file) else await asyncio.to_thread(
        the_build_meant, request.whole, where_builds_are())
    if folder is None or not await asyncio.to_thread((folder / "program.json").is_file):
        return CameTo(how="looked for the program meant", again=False, came_to="no program of hers was found to change",
                      parts=[Part("the program meant was found", "unmet", "she has built none that matches")])
    from core.understanding.project_lifecycle import claim_existing_build
    from core.understanding.requests_of_her import get_requests_of_her

    if not claim_existing_build(request, folder, get_requests_of_her()):
        return CameTo(how="checked project custody", came_to="This build is being deleted.")
    if not await asyncio.to_thread(_made_here, folder):
        return await _changed_as_rebuilt(request, folder, tell)
    wanted = (request.added or [request.said])[-1]
    taken_in = await asyncio.to_thread(_taken_in, folder, wanted)
    async with _a_browser() as browser:
        if taken_in:
            made = await maker.mend(folder, ask=_ask, write=_write, work=_this(request), browser=browser, paints=by_her, eyes=_her_eyes, thinking=_room_to_think())
        else:
            made = await maker.change(folder, wanted, ask=_ask, write=_write, work=_this(request), browser=browser, paints=by_her, eyes=_her_eyes, thinking=_room_to_think())
    if made is None:
        return CameTo(how="read the change into the design", came_to="it could not be read into the design",
                      parts=[Part("the change asked for", "unmet", "no design with it came")])
    return await _as_it_came_out(request, made)


def _taken_in(folder: Path, words: str) -> bool:
    """Whether a program's design has these words in it already: it is gone on with then, and not changed to them again. LIVE
    25 November 2026 a program being changed was designed again, and its tests written again, at every try, for an hour."""
    try:
        asked = json.loads((folder / "program.json").read_text(encoding="utf-8")).get("asked")
    except (OSError, ValueError):
        return False
    return " ".join(str(words).split()) in " ".join(str(asked or "").split())


def _keeps(request: Request) -> Any:
    """Where the program stands, on the request as soon as there is one to go on with: what cuts the work short leaves it."""
    from core.understanding.requests_of_her import get_requests_of_her
    from core.utils.task_tracker import get_task_tracker

    def kept(page: Path) -> None:
        if request.made.get("page") != str(page):
            request.made["page"] = str(page)
            get_task_tracker().create_task(get_requests_of_her().keep(), name=f"request.kept.{request.id}")

    return kept


def _this(request: Request) -> Work:
    return this_work() or get_workbench().begin(request.id, request.said, request.effect)


@asynccontextmanager
async def _a_browser(*, experiment: Path | None = None) -> AsyncIterator[Any]:
    from playwright.async_api import async_playwright

    from core.making.experiment_browser import ExperimentBrowser, TRIAL_BROWSER_IO_S, close_trial_resource
    from core.runtime.page_gateway import await_browser_call

    driver = async_playwright()
    try:
        started = await await_browser_call(driver.start(), timeout=TRIAL_BROWSER_IO_S)
    except (TimeoutError, asyncio.CancelledError):
        await close_trial_resource(lambda: driver.__aexit__(None, None, None), "browser driver")
        raise
    try:
        flags = [
            "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
            "--host-resolver-rules=MAP * ~NOTFOUND",
        ] if experiment else []
        browser = await await_browser_call(
            started.chromium.launch(headless=True, args=flags, chromium_sandbox=experiment is not None),
            timeout=TRIAL_BROWSER_IO_S,
        )
        try:
            yield ExperimentBrowser(browser, experiment) if experiment is not None else browser
        finally:
            await _closed(browser)
    finally:
        await close_trial_resource(started.stop, "browser driver")


async def _closed(browser: Any) -> None:
    from core.making.experiment_browser import close_trial_resource

    await close_trial_resource(browser.close, "browser")


def _made_here(folder: Path) -> bool:
    """Whether a program was made by core/making, and not by the engine that rebuilds programs."""
    return "design" in json.loads((folder / "program.json").read_text("utf-8"))


async def _as_it_came_out(request: Request, made: Any) -> CameTo:
    """What is so of a program that was made: each rule by its tests, how it runs, and where it is."""
    from core.making.trying import by_rule

    request.project_name = made.design.name
    request.project_about = made.design.about
    generic = made.trial.generic
    missing = [r for r in generic if r.verdict is not True]
    if any(r.verdict is False for r in missing):
        run_status = "unmet"
    else:
        run_status = "met" if generic and not missing else "unknown"
    detail = "; ".join(f"{r.name}: {r.why}" for r in missing)[:400] if generic else "No runtime check was recorded."
    parts = [Part("it runs, and does what it does when anything is pressed", run_status,
                  f"{len(generic)} ways of trying it hold" if run_status == "met" else detail)]
    states = {True: "met", False: "unmet", None: "unknown"}
    parts.extend(Part(r.name, states[r.verdict], r.why[:300]) for r in made.page_checks)
    parts += [Part(r.name, states[r.verdict], ("its test holds" + (", as it was read again and corrected" if r.name in made.corrected else ""))
                   if r.verdict is True else r.why[:300]) for r in by_rule(made.trial.rules)]
    where: dict[str, Any] = {"page": str(made.path), "heard": "\n".join(request.added)}
    from core.understanding.requests_of_her import HERSELF

    if made.working() and request.conversation != HERSELF and not request.experiment:
        placed, places = await _put_where_it_belongs(made, request)
        parts += placed
        where.update(places)
    holds = sum(1 for part in parts if part.stands == "met")
    # Where it is as far as it goes as it is made, trying again would go round again (core/making/maker.py, _as_far_as_it_goes).
    return CameTo(how="designed, tested, written, tried and mended", parts=parts, made=where,
                  sandbox_progress=getattr(made, "progress", None), again=not getattr(made, "at_its_end", False),
                  came_to=f"{made.design.name}: {made.design.about} {holds} of {len(parts)} things asked or expected of it are so, "
                          f"in {made.seconds / 60:.0f} minutes." + (" It is as far as it goes as it is made." if getattr(made, "at_its_end", False) else ""))


async def _changed_as_rebuilt(request: Request, folder: Path, tell: Tell) -> CameTo:
    """A program of the engine that rebuilds programs, changed by it."""
    from core.rebuilding.changing_what_was_built import change_it

    changed = await change_it(folder, request.whole, _ask, tell=tell)
    if not changed.outcomes:
        return CameTo(how="read the change as features", came_to=changed.why_not,
                      parts=[Part("the change asked for", "unmet", changed.why_not or "it was not made")])
    parts = [Part(o.feature.name, "met" if o.kept else "unmet", "seen working" if o.kept else o.why_not[:300]) for o in changed.outcomes]
    return CameTo(how="changed, with every check that held before still holding", parts=parts,
                  made={"page": str(folder / "index.html")}, came_to=changed.summary())
