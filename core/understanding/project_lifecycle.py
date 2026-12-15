"""Storage and retention authority for software made through the workbench."""
from __future__ import annotations

import asyncio
import json
import os
import plistlib
import re
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from core.runtime.file_read_gateway import StableFileIdentity, open_stable_readonly_binary
from core.runtime.lockdep import checked_async_lock
from core.runtime.task_ownership import drain_owned_awaitable
from core.understanding.workbench import SavedProgramChecks

if TYPE_CHECKING:
    from core.understanding.requests_of_her import Request, RequestsOfHer

EXPERIMENT_LIMIT = 3
EXPERIMENT_BYTES = 128 * 1024**2
EXPERIMENT_LIFETIME_S = 7 * 24 * 60 * 60
RETENTION_CHECK_INTERVAL_S = 300.0

_lock = checked_async_lock("understanding.project_lifecycle")
_preparing_removal: tuple[frozenset[int], frozenset[str]] = (frozenset(), frozenset())
_project_edits: dict[str, Path | None] = {}


class ProjectConflictError(RuntimeError):
    """The project cannot be changed safely in its current state."""


class ExperimentBudget(TypedDict):
    slots: int
    slot_limit: int
    bytes: int | None
    byte_limit: int
    volume_free_bytes: int | None


def experiment_root() -> Path:
    from core.runtime.state_ownership import state_root

    return state_root() / "data" / "understanding" / "experiments"


def project_root(request: Request) -> Path:
    if not re.fullmatch(r"[0-9a-f]{8}", request.id):
        raise ProjectConflictError("The experiment has an invalid work ID.")
    return experiment_root() / request.id


def _existing_directory(path: Path) -> Path:
    while not path.is_dir():
        if path.parent == path:
            raise OSError("the experiment volume could not be reached")
        path = path.parent
    return path


def experiment_budget(ledger: RequestsOfHer, *, records: list[Request] | None = None) -> ExperimentBudget:
    """Observe storage without making the project inventory depend on it."""
    from core.runtime.disk_budget import allocated_tree_bytes, free_space

    root = experiment_root()
    if records is None:
        records = ledger.all()
    active = sum(r.experiment and not r.removed_at and not r.retained_at for r in records)
    # Count orphaned and pending-removal artifacts as well. Kept projects are
    # separately authorized, but still count against actual volume headroom.
    kept = {
        request.id for request in records
        if request.experiment and request.retained_at and not request.removed_at
    }
    try:
        used = allocated_tree_bytes(root, excluded_top_level=frozenset(kept))
    except OSError:
        used = None
    try:
        free = free_space(_existing_directory(root)).free
    except OSError:
        free = None
    return {"slots": active, "slot_limit": EXPERIMENT_LIMIT, "bytes": used,
            "byte_limit": EXPERIMENT_BYTES, "volume_free_bytes": free}


def require_experiment_room(ledger: RequestsOfHer, *, new: bool, pending_bytes: int = 0) -> None:
    from core.runtime.disk_budget import ensure_headroom_for

    budget = experiment_budget(ledger)
    if new and budget["slots"] >= budget["slot_limit"]:
        raise ProjectConflictError("The experiment slots are full. Keep or delete an existing experiment to make room.")
    used = budget["bytes"]
    if used is None or budget["volume_free_bytes"] is None:
        raise ProjectConflictError("Aura could not measure the storage available for experiments.")
    available = EXPERIMENT_BYTES - used
    if available <= 0 or pending_bytes > available:
        raise ProjectConflictError("The experiments have reached their storage budget.")
    # A new experiment reserves the remainder of its pool against the
    # machine's disk-pressure policy. Check actual bytes before each write.
    ensure_headroom_for(available if new else pending_bytes, path=_existing_directory(experiment_root()),
                        purpose="Work experiments")


def check_build_write(request: Request, ledger: RequestsOfHer, path: Path, payload_bytes: int) -> None:
    """Reserve measured storage for a staged atomic write to a project."""
    from core.runtime.disk_budget import ensure_headroom_for

    root = project_root(request)
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        if path.absolute().is_relative_to(root):
            raise ProjectConflictError("An experiment write would leave its managed workspace.")
        return  # Shared maker bookkeeping is not a project artifact.
    volume = _existing_directory(root)
    blocks = os.statvfs(volume)
    unit = blocks.f_frsize or blocks.f_bsize
    pending = ((payload_bytes + unit - 1) // unit + 1) * unit
    if request.retained_at:
        ensure_headroom_for(pending, path=volume, purpose="Retained Work project")
    else:
        require_experiment_room(ledger, new=False, pending_bytes=pending)


def _page_folder(request: Request) -> Path | None:
    page = request.made.get("page")
    away = request.made.get("put_away")
    if isinstance(away, str) and away:
        return Path(away)
    return Path(page).parent if isinstance(page, str) and page else None


def project_bytes(request: Request) -> int | None:
    from core.runtime.disk_budget import allocated_tree_bytes

    try:
        folder = project_root(request) if request.experiment else _page_folder(request)
        return allocated_tree_bytes(folder) if folder is not None and folder.is_absolute() and folder.resolve() == folder else None
    except (OSError, ProjectConflictError):
        return None


def _known_build_roots() -> tuple[Path, ...]:
    from core.skills.changing_a_program import where_builds_are

    return tuple(root.resolve() for root in where_builds_are())


@dataclass(frozen=True, slots=True)
class SavedProject:
    name: str = ""
    about: str = ""
    checks: SavedProgramChecks | None = None


@lru_cache(maxsize=256)
def _read_build_record(path: Path, identity: StableFileIdentity) -> SavedProject:
    with open_stable_readonly_binary(path, max_bytes=2 * 1024**2) as (source, before):
        if before != identity:
            raise OSError("the project manifest changed before it was read")
        manifest = json.load(source)
    if not isinstance(manifest, dict):
        return SavedProject()
    design = manifest.get("design")
    if not isinstance(design, dict):
        design = {}
    tried = manifest.get("tried")
    checks = None
    if isinstance(tried, list) and all(isinstance(row, dict) and type(row.get("ok")) is bool for row in tried):
        checks = SavedProgramChecks(
            sum(row["ok"] and row.get("measured") is not False for row in tried), len(tried),
            sum(row.get("measured") is False for row in tried),
        )
    return SavedProject(
        str(design.get("name") or manifest.get("title") or "")[:120],
        str(design.get("about") or "")[:300],
        checks,
    )


def saved_project(request: Request) -> SavedProject:
    """Recover the saved program evidence when the workbench session has aged out."""
    folder = _page_folder(request)
    if request.removed_at or folder is None or not folder.is_absolute():
        return SavedProject()
    try:
        if folder.resolve() != folder:
            return SavedProject()
        parent = folder.parent.parent if folder.parent.name == "put_away" else folder.parent
        legacy = parent in _known_build_roots()
        if not legacy and not (request.experiment and folder.is_relative_to(project_root(request))):
            return SavedProject()
        manifest = folder / "program.json"
        return _read_build_record(manifest, StableFileIdentity.from_stat(manifest.lstat()))
    except (OSError, ValueError, ProjectConflictError):
        return SavedProject()


def _installed_copy(request: Request, folder: Path, others: list[Request]) -> Path | None:
    name = request.made.get("app")
    if not isinstance(name, str) or not name:
        return None
    app = Path(name)
    if (
        not app.is_dir() or app.resolve() != app or app.suffix != ".app"
        or app.parent not in {Path("/Applications").resolve(), (Path.home() / "Applications").resolve()}
        or any(r.made.get("app") == name for r in others)
    ):
        return None
    info = app / "Contents" / "Info.plist"
    page = app / "Contents" / "Resources" / "index.html"
    original = folder / "index.html"
    try:
        if any(path.resolve() != path for path in (info, page, original)):
            return None
        metadata = plistlib.loads(info.read_bytes())
        if (isinstance(metadata, dict) and str(metadata.get("CFBundleIdentifier", "")).startswith("com.aura.built.")
                and page.read_bytes() == original.read_bytes()):
            return app
    except (OSError, ValueError, plistlib.InvalidFileException):
        pass
    return None


def _removal_plan(request: Request, ledger: RequestsOfHer) -> tuple[dict[str, list[int]], bool, list[Request]]:
    """Resolve project custody and the revisions that share one artifact."""
    folder = _page_folder(request)
    others = [r for r in ledger.all() if r.id != request.id]
    aliases: list[Request] = []
    apps: set[Path] = set()
    copies_left = bool(request.made.get("app"))
    if request.experiment:
        target = project_root(request)
        if target.resolve() != target:
            raise ProjectConflictError("The experiment path is no longer in the managed workspace.")
    elif folder is not None and folder.exists():
        if (
            (folder.parent not in _known_build_roots() and (
                folder.parent.name != "put_away" or folder.parent.parent not in _known_build_roots()
            )) or folder.resolve() != folder
            or not (folder / "program.json").is_file()
            or (folder / "program.json").is_symlink()
            or not (folder / Path(str(request.made.get("page") or "index.html")).name).is_file()
        ):
            raise ProjectConflictError("Aura could not verify exclusive ownership of this build folder.")
        aliases = [r for r in others if (held := _page_folder(r)) is not None and held.resolve() == folder]
        family = [request, *aliases]
        if sum(r.effect == "program" for r in family) > 1 or any(r.removed_at or r.experiment for r in aliases):
            raise ProjectConflictError("Independent projects share this build folder.")
        outsiders = [r for r in others if r not in aliases]
        copies_left = False
        for item in family:
            app = _installed_copy(item, folder, outsiders)
            if app is not None:
                apps.add(app)
            elif item.made.get("app") and os.path.lexists(str(item.made["app"])):
                copies_left = True
        target = folder
    else:
        target = None
    paths = {
        str(path): _directory_identity(path)
        for path in (*sorted(apps), target) if path is not None and path.exists()
    }
    return paths, copies_left, aliases


def _directory_identity(path: Path) -> list[int]:
    info = path.lstat()
    if path.resolve() != path or not path.is_dir():
        raise ProjectConflictError("The project artifact is no longer a managed directory.")
    return [info.st_dev, info.st_ino, int(getattr(info, "st_birthtime", 0) * 10**9)]


def claim_existing_build(request: Request, folder: Path, ledger: RequestsOfHer) -> bool:
    """Publish the work's custody before the carrier yields to another task."""
    if folder in _project_edits.values() or str(folder) in _preparing_removal[1] or any(
        str(folder) in item.removal_paths for item in ledger.all() if item.removed_at
    ):
        return False
    request.made["page"] = request.made.get("page") or str(folder / "index.html")
    return True


def _can_remove(path: Path, identity: list[int], request: Request, ledger: RequestsOfHer) -> bool:
    try:
        current_identity = _directory_identity(path)
    except FileNotFoundError:
        return False
    if current_identity != identity:
        raise ProjectConflictError("The pending deletion no longer owns its original artifact.")
    for other in ledger.all():
        if other.id == request.id or other.removed_with == request.id:
            continue
        folder = _page_folder(other)
        if other.made.get("app") == str(path) or (folder is not None and folder.resolve().is_relative_to(path)):
            raise ProjectConflictError("Another work references this project artifact.")
    return True


def removal_is_preparing(request: Request) -> bool:
    return id(request) in _preparing_removal[0]


def project_edit_is_active(request: Request) -> bool:
    edits = _project_edits
    folder = _page_folder(request)
    return request.id in edits or (folder is not None and folder in edits.values())


def project_is_busy(request: Request) -> bool:
    from core.understanding.carrying_out import is_under_way
    from core.understanding.requests_of_her import WORKING

    return (removal_is_preparing(request) or project_edit_is_active(request)
            or request.stands == WORKING or is_under_way(request))


@asynccontextmanager
async def autonomous_project_edit(request: Request, ledger: RequestsOfHer) -> AsyncIterator[bool]:
    """Hold a project through its autonomous trial or accepted revision."""
    from core.runtime.shutdown_coordinator import is_shutdown_requested
    from core.understanding.carrying_out import is_held
    from core.understanding.requests_of_her import HERSELF, SET_ASIDE

    global _project_edits
    async with _lock:
        records = await asyncio.to_thread(ledger.all)
        folder = _page_folder(request)
        aliases = [
            item for item in records if item.id != request.id and folder is not None and _page_folder(item) == folder
        ]
        admitted = (
            ledger.get(request.id) is request and request.conversation == HERSELF
            and not request.removed_at and not request.retained_at and request.stands != SET_ASIDE
            and not is_held(request) and not is_shutdown_requested()
            and not any(project_is_busy(item) for item in (request, *aliases))
        )
        if admitted:
            # Work views read this snapshot from worker threads.
            _project_edits = {**_project_edits, request.id: folder}
    try:
        yield admitted
    finally:
        if admitted:
            _project_edits = {key: path for key, path in _project_edits.items() if key != request.id}


def _assert_idle(request: Request) -> None:
    if project_is_busy(request):
        raise ProjectConflictError("Stop the work and wait for it to finish before changing its retention.")


async def _complete_project_io[T](operation: Coroutine[Any, Any, T]) -> T:
    """Keep lifecycle ownership until an admitted mutation settles."""
    completion = await drain_owned_awaitable(
        operation, name="WorkProjectLifecycleIO", owner="understanding.project_lifecycle",
        allow_during_shutdown=True,
    )
    result = completion.task.result()
    if completion.cancellation is not None:
        raise completion.cancellation
    return result


async def start_experiment(
    ledger: RequestsOfHer, what: str, *, effect: str, basis: str = "", purpose: str = "",
    made: dict[str, Any] | None = None, added: list[str] | None = None,
    recover_existing: bool = False,
) -> Request:
    """Admit an experiment or recover its exact durable assignment."""
    async with _lock:
        if basis:
            existing = [request for request in ledger.all() if request.experiment_basis == basis]
            if existing:
                if recover_existing and len(existing) == 1:
                    request, = existing
                    if (request.experiment and request.said == what and request.effect == effect
                            and request.purpose == purpose):
                        return request
                raise ProjectConflictError("This work identity already has an experiment record.")
        await asyncio.to_thread(require_experiment_room, ledger, new=True)
        return await _complete_project_io(
            ledger.keep_experiment(what, effect=effect, basis=basis, purpose=purpose, made=made, added=added)
        )


async def retain(request: Request, ledger: RequestsOfHer) -> None:
    async with _lock:
        _assert_idle(request)
        if not request.experiment or request.removed_at:
            raise ProjectConflictError("This work is no longer a temporary experiment.")
        if not request.retained_at:
            await _complete_project_io(ledger.keep_project_retention(request, retained_at=time.time()))


async def remove(request: Request, ledger: RequestsOfHer, *, expired: bool = False) -> bool:
    """Permanently delete owned program files after recording the exact plan.

    The tombstone fences retry/resume before the file effect. A partial
    deletion stays visible as pending so the same plan can be retried.
    """
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    global _preparing_removal
    async with _lock:
        if request.removed_with:
            primary = ledger.get(request.removed_with)
            if primary is None:
                raise ProjectConflictError("Could not resolve the project deletion record.")
            request = primary
        _assert_idle(request)
        if expired and (
            not request.experiment or request.retained_at
            or request.opened_at + EXPERIMENT_LIFETIME_S > time.time()
        ):
            return False
        if not request.removed_at:
            paths, installed_copy_left, aliases = await asyncio.to_thread(_removal_plan, request, ledger)
            for item in [request, *aliases]:
                _assert_idle(item)
            _preparing_removal = (frozenset(id(item) for item in (request, *aliases)), frozenset(paths))
            try:
                await _complete_project_io(
                    ledger.keep_project_removal(request, tuple(aliases), paths, installed_copy_left=installed_copy_left)
                )
            finally:
                _preparing_removal = (frozenset(), frozenset())
        # Revalidate custody before a retry. Never delete a path acquired by a
        # different work while a prior attempt was incomplete.
        for raw, identity in request.removal_paths.items():
            path = Path(raw)
            if not await asyncio.to_thread(_can_remove, path, identity, request, ledger):
                continue
            with local_internal_governed_scope("work.delete", domain="file_write"):
                await _complete_project_io(
                    get_file_write_gateway().delete_path_async(path, recursive=True, source="work.delete")
                )
            if await asyncio.to_thread(_can_remove, path, identity, request, ledger):
                raise OSError("The project directory is still present after deletion.")
        await _complete_project_io(ledger.keep_project_retention(request, removal_completed=True))
        return request.installed_copy_left


async def expire(ledger: RequestsOfHer) -> None:
    from core.runtime.errors import record_degradation

    now = time.time()
    for request in await asyncio.to_thread(ledger.all):
        pending_removal = bool(request.removed_at and request.removal_paths and not request.removed_with)
        due = (not request.removed_at and request.experiment and not request.retained_at
               and request.opened_at + EXPERIMENT_LIFETIME_S <= now)
        if not pending_removal and not due:
            continue
        try:
            await remove(request, ledger, expired=due)
        except (ProjectConflictError, OSError, ValueError) as exc:
            record_degradation(
                "work.project_retention", exc, action="preserved a project whose removal could not be completed",
            )


async def maintain_project_storage(running: Callable[[], bool]) -> None:
    """Reconcile owned storage on the runtime's maintenance cadence."""
    from core.understanding.requests_of_her import get_requests_of_her

    while running():
        await expire(get_requests_of_her())
        await asyncio.sleep(RETENTION_CHECK_INTERVAL_S)
