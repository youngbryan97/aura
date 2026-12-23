"""Her work, seen as it goes, and a word in while it does: the workbench's routes.

What is shown is what the work keeps (core/understanding/workbench.py): steps, what she says of them, code as she writes
it, what trying it showed, and what she waits on. What a person says to a work that is going reaches it at once; said to
one that has ended, it takes the request up again with those words.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from core.making.experiment_browser import OFFLINE_CSP
from core.runtime.lockdep import checked_async_lock
from core.runtime.task_ownership import drain_owned_awaitable
from core.understanding import project_lifecycle
from core.understanding.requests_of_her import Request as WorkRequest
from core.understanding.requests_of_her import ASKED, get_requests_of_her
from core.understanding.workbench import Work, get_workbench
from core.understanding.work_awareness import is_catalogued_program, work_design_identity
from interface.auth import _require_internal, request_access_profile

logger = logging.getLogger("Aura.Server.Work")
router = APIRouter(tags=["work"])
_WORK_CONTROL = checked_async_lock("interface.work.control")

__all__ = ["restore_owner_work", "router"]

#: How often a stream looks for what has happened, and how long it says nothing where nothing has, in seconds.
LOOKS_S, QUIET_S = 0.06, 2.0
#: What a made program may do in the panel it is shown running in: run, and nothing of hers.
_APART = {"Content-Security-Policy": "sandbox allow-scripts", "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


class Said(BaseModel):
    words: str = Field(min_length=1, max_length=8000)


async def restore_owner_work() -> None:
    """Recover admitted work after its capability registry is available."""
    from core.container import ServiceContainer
    from core.skills.screen_pursuit import _tell as tell_them
    from core.understanding.carrying_out import take_up_what_was_left
    from core.understanding.doing_what_he_said_yes_to import restore_held_act_outcomes
    from core.understanding.requests_of_her import MET, PARTLY, UNMET
    from interface.routes.chat_carrying_out import ask_them, tell_what_it_came_to
    from interface.routes.chat_work_beside import restore_desktop_work_results

    ledger = await asyncio.to_thread(get_requests_of_her)
    await restore_desktop_work_results()
    # A process can end between recording the outcome and writing the notice.
    # Reconciliation appends the same occurrence under its saved acknowledgement.
    for completed in ledger.all():
        if not completed.removed_at:
            await restore_held_act_outcomes(ledger, completed)
        if (completed.chat_anchor is not None and completed.tries and not completed.removed_at
                and completed.stands in {MET, PARTLY, UNMET}):
            await tell_what_it_came_to(completed)
    taken = await take_up_what_was_left(
        tell=tell_them, told=tell_what_it_came_to, asks=ask_them, ledger=ledger,
        ready=lambda: ServiceContainer.peek("capability_engine") is not None,
    )
    if taken:
        logger.info("Took up %d interrupted owner requests.", len(taken))


def _work_progress(seen: dict[str, Any], request: WorkRequest) -> None:
    question = request.waits_on() if request.stands == ASKED else None
    seen["waiting_for_answer"] = {"about": question.about, "words": question.words} if question is not None else None
    if request.waiting_for_admission and seen["state"] in {"done", "stopped"}:
        # The durable request can settle after the last saved bench frame.
        seen.update(state="done", progress="deferred", can_resume=request.can_resume_admission(explicit=True))
    else:
        seen.update(progress=request.stands, can_resume=False)


def _listed(work: Work, request: WorkRequest | None) -> dict[str, Any]:
    seen = work.seen(after=10**9)
    seen.pop("happened")
    seen["now"] = {k: v for k, v in seen["now"].items() if k != "writing"}
    folder = _folder(request)
    seen["icon"] = folder is not None and (folder / "icon.png").is_file()
    name, description = work_design_identity(request, work)
    # What she made for herself, with nobody asking for it.
    seen["hers"] = request is not None and request.conversation == "herself"
    if request is not None:
        if request.user_held:
            seen["state"] = "held"
        _work_progress(seen, request)
    if request is not None and request.effect in {"program", "program_changed"}:
        seen["retention_busy"] = project_lifecycle.project_is_busy(request)
        seen["project"] = {
            "bytes": project_lifecycle.project_bytes(request),
            "description": description,
            "objective": request.said,
            "purpose": request.purpose,
            "temporary": request.experiment and not request.retained_at,
            "expires_at": (
                request.opened_at + project_lifecycle.EXPERIMENT_LIFETIME_S
                if request.experiment and not request.retained_at else None
            ),
            "deletion_pending": bool(request.removal_paths),
            "sandboxed": request.experiment,
        }
    # What it makes is named once it is designed: by that name it is known, and what was asked stands under it.
    seen["name"] = name
    return seen


def _folder(request: WorkRequest | None) -> Path | None:
    """The folder of what a work is making, where there is one."""
    page = str((request.made.get("page") or "") if request is not None and not request.removed_at else "")
    return Path(page).parent if page and Path(page).is_file() else None


def _project_folder(work_id: str) -> tuple[WorkRequest | None, Path | None]:
    project = get_requests_of_her().get(work_id)
    return project, _folder(project)


@router.get("/work")
async def works(_: None = Depends(_require_internal)) -> JSONResponse:
    """The works, the newest first."""
    def snapshot() -> dict[str, Any]:
        ledger = get_requests_of_her()
        records = ledger.all()
        by_id = {request.id: request for request in records}
        works = [work for work in reversed(get_workbench().all()) if _visible(by_id.get(work.id))]
        # Programs outlive the session log's display window.
        known = {work.id for work in works}
        for project in reversed(records):
            if (
                project.id not in known and _visible(project)
                and (project.user_held or project.waiting_for_admission or project.stands == ASKED or is_catalogued_program(project))
            ):
                works.append(_from_project(project))
        return {"works": [_listed(work, by_id.get(work.id)) for work in works],
                "experiments": project_lifecycle.experiment_budget(ledger, records=records)}

    return JSONResponse(await asyncio.to_thread(snapshot))


@router.get("/work/{work_id}")
async def work_seen(work_id: str, after: int = 0, _: None = Depends(_require_internal)) -> JSONResponse:
    """One work, and what has happened in it after the last that was seen."""
    work = _the(work_id)
    seen = work.seen(after)
    request = get_requests_of_her().get(work.id)
    if request is not None:
        _work_progress(seen, request)
        if request.effect in {"program", "program_changed"}:
            seen["retention_busy"] = project_lifecycle.project_is_busy(request)
    if seen["saved_checks"] is None:
        seen["saved_checks"] = await _recover_saved_checks(work)
    return JSONResponse(seen)


@router.get("/work/{work_id}/stream")
async def stream(work_id: str, after: int = 0, _: None = Depends(_require_internal)) -> StreamingResponse:
    """A work as it goes: what has happened in it as it happens, and what she is writing as she writes it, a little at a time."""
    return StreamingResponse(_as_it_goes(_the(work_id), after), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


async def _as_it_goes(work: Work, after: int) -> AsyncIterator[str]:
    sent, stood, said = "", "", 0.0
    ledger = get_requests_of_her()
    recovered = await _recover_saved_checks(work) if work.saved_checks() is None else None
    bench = get_workbench()
    while True:
        current = bench.get(work.id)
        replaced = current is not None and current is not work
        if replaced:
            # A reconstructed view has no event sequence of its own. Follow
            # the new resident Work once the task resumes under this ID.
            work, after, sent = current, 0, ""
            recovered = None
        project = ledger.get(work.id)
        if project is not None and project.removed_at:
            return
        seen = work.seen(after)
        if replaced:
            seen["event_sequence_restarted"] = True
        if project is not None:
            _work_progress(seen, project)
            if project.effect in {"program", "program_changed"}:
                seen["retention_busy"] = project_lifecycle.project_is_busy(project)
        if seen["saved_checks"] is None:
            seen["saved_checks"] = recovered
        now = seen["now"]
        writing = now.pop("writing", None)
        now["is_writing"] = writing is not None
        if writing is not None:
            at = len(sent) if writing.startswith(sent) else _alike(sent, writing)
            if len(writing) > at or at < len(sent):
                now["more"] = [at, writing[at:]]
        sent = writing or ""
        stands = json.dumps([seen["state"], seen.get("progress"), seen.get("can_resume"), seen.get("retention_busy"),
                             seen.get("waiting_for_answer"),
                             now.get("what"), now.get("waits"),
                             now.get("reading"), writing is not None])
        if replaced or seen["happened"] or "more" in now or stands != stood or time.monotonic() - said > QUIET_S:
            after = seen["happened"][-1]["n"] if seen["happened"] else after
            stood, said = stands, time.monotonic()
            yield f"event: seen\ndata: {json.dumps(seen, ensure_ascii=False)}\n\n"
        await asyncio.sleep(LOOKS_S if work.state == "going" else QUIET_S / 2)


async def _recover_saved_checks(work: Work) -> dict[str, int] | None:
    request = get_requests_of_her().get(work.id)
    if request is None or request.effect not in {"program", "program_changed"}:
        return None
    checks = (await asyncio.to_thread(project_lifecycle.saved_project, request)).checks
    return checks.evidence() if checks is not None else None


def _alike(a: str, b: str) -> int:
    """How far two texts are the same."""
    same, differ = 0, min(len(a), len(b)) + 1
    while differ - same > 1:
        at = (same + differ) // 2
        if a[:at] == b[:at]:
            same = at
        else:
            differ = at
    return same


@router.get("/work/{work_id}/preview")
async def preview(work_id: str, _: None = Depends(_require_internal)) -> HTMLResponse:
    """What a work is making, as it stands, to be shown running: apart from everything of hers."""
    project, folder = await asyncio.to_thread(_project_folder, work_id)
    page = folder / "index.html" if folder is not None else None
    if page is None or not await asyncio.to_thread(page.is_file):
        raise HTTPException(status_code=404, detail="nothing to show yet")
    headers = {**_APART, "Content-Security-Policy": f"sandbox allow-scripts; {OFFLINE_CSP}"} if project and project.experiment else _APART
    return HTMLResponse(await asyncio.to_thread(page.read_text, "utf-8"), headers=headers)


@router.get("/work/{work_id}/program")
async def program(work_id: str, _: None = Depends(_require_internal)) -> JSONResponse:
    """What a work is making, as it is written: each of its functions, and its tests."""
    _, folder = await asyncio.to_thread(_project_folder, work_id)
    if folder is None:
        return JSONResponse({"parts": {}})

    def read() -> dict[str, Any]:
        made = json.loads((folder / "program.json").read_text(encoding="utf-8"))
        parts, design = made.get("parts") or {}, made.get("design") or {}
        named = dict(parts.get("functions") or ({} if not parts.get("text") else {"program": parts["text"]}))
        if parts.get("tests"):
            named["tests"] = parts["tests"]
        return {"parts": named, "language": "python" if design.get("kind") == "tool" else "html" if design.get("kind") == "site" else "javascript"}

    try:
        return JSONResponse(await asyncio.to_thread(read))
    except (OSError, ValueError):
        return JSONResponse({"parts": {}})


@router.get("/work/{work_id}/picture/{name}")
async def picture(work_id: str, name: str, _: None = Depends(_require_internal)) -> FileResponse:
    """A picture she made for a work."""
    _, folder = await asyncio.to_thread(_project_folder, work_id)
    safe = re.sub(r"[^\w-]+", "-", name)[:60]
    path = None if folder is None else folder / "icon.png" if safe == "icon" else folder / "pictures" / f"{safe}.png"
    if path is None or not await asyncio.to_thread(path.is_file):
        raise HTTPException(status_code=404, detail="no such picture")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-cache"})


@router.post("/work/{work_id}/say")
async def say(work_id: str, said: Said, _: None = Depends(_require_internal)) -> JSONResponse:
    """Say something to a work."""
    from interface.routes.chat_carrying_out import said_to_work

    project = get_requests_of_her().get(work_id)
    if (project is None and get_workbench().get(work_id) is None) or (project and project.removed_at):
        raise HTTPException(status_code=404, detail="no such work")
    return JSONResponse({"what": await said_to_work(work_id, said.words)})


@router.post("/work/{work_id}/retention/{operation}")
async def retention(work_id: str, operation: str, request: Request, _: None = Depends(_require_internal)) -> JSONResponse:
    """Apply an explicit owner retention choice to a work ID."""
    if request_access_profile(request).get("surface") != "owner":
        raise HTTPException(status_code=403, detail="Project retention requires the owner.")
    ledger = get_requests_of_her()
    project = ledger.get(work_id)
    if project is None or project.effect not in {"program", "program_changed"}:
        raise HTTPException(status_code=404, detail="No such project.")
    try:
        if operation == "keep":
            await project_lifecycle.retain(project, ledger)
            return JSONResponse({"kept": True})
        if operation == "delete":
            left = await project_lifecycle.remove(project, ledger)
            return JSONResponse({"deleted": True, "installed_copy_left": left})
    except project_lifecycle.ProjectConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        logger.warning("Project retention failed for %s (%s)", work_id, type(exc).__name__)
        raise HTTPException(status_code=503, detail="Project retention did not finish. Retry to complete it.") from exc
    raise HTTPException(status_code=404, detail="Unknown project retention operation.")


@router.post("/work/{work_id}/{what}")
async def told(work_id: str, what: str, _: None = Depends(_require_internal)) -> JSONResponse:
    """Hold a work, let it go on, or stop it; open what it made; or go on with a work that has ended with some of it failing."""
    if what == "open":
        _the(work_id)
        return JSONResponse({"opened": await asyncio.to_thread(_open, work_id)})
    if what == "again":
        from interface.routes.chat_carrying_out import gone_on_with

        return JSONResponse({"what": await gone_on_with(work_id)})
    if what not in {"hold", "go_on", "stop"}:
        raise HTTPException(status_code=404, detail="nothing a work can be told")
    async with _WORK_CONTROL:
        completed = await drain_owned_awaitable(
            _control_work(work_id, what), name="WorkControl", owner="interface.work",
        )
        response = completed.task.result()
        if completed.cancellation is not None:
            raise completed.cancellation
        return response


async def _control_work(work_id: str, what: str) -> JSONResponse:
    from core.understanding.carrying_out import is_under_way
    from interface.routes.chat_carrying_out import resume_held_work

    work = _the(work_id)
    ledger = get_requests_of_her()
    request = ledger.get(work_id)
    if work.state not in {"going", "held"}:
        raise HTTPException(status_code=409, detail="The work has already ended.")
    try:
        if what == "hold":
            was_going = work.state == "going"
            work.hold()
            if request is not None:
                try:
                    await ledger.keep_work_hold(request, held=True)
                except (OSError, RuntimeError, ValueError):
                    if was_going and work.state == "held" and not request.user_held and not work.stopped:
                        work.go_on()
                    raise
        elif what == "stop":
            if request is not None:
                await ledger.keep_work_hold(request, held=False, stopped=True)
            work.stop()
            if request is not None and not (is_under_way(request) or project_lifecycle.project_edit_is_active(request)):
                work.finished("stopped")
        elif work.state == "held":
            if request is not None:
                await ledger.keep_work_hold(request, held=False)
            work.go_on()
            if (request is not None and not is_under_way(request)
                    and not project_lifecycle.project_edit_is_active(request) and not resume_held_work(request)):
                work.hold()
                await ledger.keep_work_hold(request, held=True)
                raise HTTPException(status_code=409, detail="This work cannot resume right now.")
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("Work control for %s could not be saved (%s)", work_id, type(exc).__name__)
        raise HTTPException(status_code=503, detail="The work control could not be saved.") from exc
    return JSONResponse({"state": work.state})


@router.get("/workbench")
async def workbench_page() -> HTMLResponse:
    """The workbench as a page of its own."""
    page = Path(__file__).resolve().parents[1] / "static" / "workbench.html"
    return HTMLResponse(await asyncio.to_thread(page.read_text, "utf-8"))


def _visible(project: Any) -> bool:
    return project is None or not project.removed_at or bool(project.removal_paths)


def _from_project(project: Any) -> Work:
    from core.understanding.requests_of_her import CUT_SHORT, SET_ASIDE

    state = "held" if project.user_held else ("stopped" if project.stands in {CUT_SHORT, SET_ASIDE} else "done")
    work = Work(project.id, project.said, kind=project.effect, state=state)
    work.began, work.ended = project.opened_at, project.changed_at
    if project.stands == ASKED and (question := project.waits_on()) is not None:
        work.asks(question.words, question.goes_with, about=question.about)
    return work


def _the(work_id: str) -> Work:
    project = get_requests_of_her().get(work_id)
    work = get_workbench().get(work_id)
    if project is not None and project.removed_at:
        raise HTTPException(status_code=404, detail="no such work")
    if work is None and project is not None and (
        project.user_held or project.waiting_for_admission or project.stands == ASKED or project.experiment or project.made.get("page")
    ):
        work = _from_project(project)
    if work is None:
        raise HTTPException(status_code=404, detail="no such work")
    if project is not None and project.user_held:
        work.hold()
    return work


def _open(work_id: str) -> str:
    """Open what a request made, as it was installed."""
    from core.governance_context import local_internal_governed_scope
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    request = get_requests_of_her().get(work_id)
    if request is None or request.removed_at or request.experiment:
        return ""
    made = str(request.made.get("app") or request.made.get("page") or "")
    if not made or not Path(made).exists():
        return ""
    with local_internal_governed_scope("work.open", domain="tool_execution"):
        get_subprocess_gateway().run(["open", made], timeout=30, source="work.open", accelerator_capability="none")
    return made
