"""Faults from her own running, each made again as a test that fails the way she failed (Master Todo F15).

Her degradation records keep the call a fault was raised in (``core/runtime/a_call_that_failed.py``). This hears
every record as it is made and keeps the calls it can make again, one for each fault, however often it recurs. Each
is then written as a test that makes the same call with what it was given, and run in a workspace of hers under her
test harness. A test is kept only when running it raises what she raised. That test is the defect repair works to
(``repair_by_selection.Defect``), so a fault of her own running reaches her repair with no person writing it.

A fault raised beneath her code, in a library, the standard library or a compiled model, came of what the world was
then: a closed process, a closed browser, a model that failed inside. The same call made again meets the world as it is
now. So where her record names the call her code made into what raised, and the same call made plainly raises nothing,
that call raises once in the test what it raised then, as a library-level fault injector does (Marinescu and Candea
2009, "LFI: A Practical and General Library-Level Fault Injector"), and what her own code does with it is what is
tested. Where the plain call raises it, it came of what her code gave, and the plain test is kept.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import re
import subprocess
import sys
import time
from concurrent.futures import Future
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.runtime.a_call_that_failed import FailedCall
from core.runtime.errors import DegradationRecord, get_degradation_tracker, record_degradation
from core.runtime.exception_evidence import is_external_failure as _raised_by_the_world
from core.runtime.executors import submit_blocking_io
from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.SelfModification.Faults")

#: Where in a workspace of hers the tests of her faults are written.
FAULT_TESTS = Path("tests") / "her_faults"

#: As long as a test of hers is given to run: as long as one of her gates is (core/agency/her_goal_at_work.py).
_RUN_SECONDS = 2400.0


@dataclass(frozen=True)
class HeardFault:
    """A fault her running raised, the call it was raised in, and when it was first and last heard."""

    call: FailedCall
    subsystem: str
    first_at: float
    last_at: float
    times: int = 1
    #: The commit of her source this process began on, where the kept call was raised; "" where it was not known.
    source: str = ""


@dataclass(frozen=True)
class Reproduction:
    """A test written for a fault, and whether running it raised what she raised."""

    fault: HeardFault
    test: str
    reproduced: bool
    output: str
    raised_line: int | None = None
    observed: bool = True


@dataclass(frozen=True)
class _FaultTestRun:
    failed: bool
    observed: bool
    output: str
    witness: dict[str, Any]


_LOCK = checked_lock("faults_she_can_reproduce.heard")
_HEARD: dict[tuple[str, str, str], HeardFault] = {}
_LISTENING = [False]
#: The commit of her source as this process began to listen, "" where it could not be read.
_BEGAN_ON = [""]
#: How many faults have been heard for the first time in this process, or for the first time on a later source, and how
#: many of those were last kept on disk.
_FIRST_HEARD = [0]
_KEPT = [0]
_PENDING_WRITE: Future[None] | None = None
#: Called when a fault is heard for the first time: her repair cycle waits on one (self_modification_engine).
_WAKERS: list[Any] = []


def _how_many_are_kept() -> int:
    """As many faults as her degradation tracker keeps records."""
    return int(getattr(get_degradation_tracker(), "_max", 500) or 500)


#: The levels at which a recorder says what it recorded is expected, not a fault (CLAUDE.md: expected backpressure is
#: logged at info). LIVE 16 November 2026 her reaper's NoSuchProcess for a child that exited mid-sweep, recorded at
#: debug, was heard as a fault every boot.
_EXPECTED = frozenset({"debug", "info"})


def hear(record: DegradationRecord) -> None:
    """A degradation listener: keep the call of each fault that can be made again (O(1), under the tracker's rule).

    A record its recorder marked as expected (``_EXPECTED``) is not a fault and is not heard."""
    if str(getattr(record, "severity", "") or "").lower() in _EXPECTED:
        return
    _undo_a_mend_that_did_not_hold(record)
    call = getattr(record, "failed_call", None)
    if not isinstance(call, FailedCall):
        _say_why_not_once(call, record)
        return
    if _raised_by_the_world(call.error_type, call.causes):
        _say_why_not_once(f"{call.error_type.rsplit('.', 1)[-1]} is the world's: a test in her workspace runs without "
                          "it", record)
        return
    with _LOCK:
        known = _HEARD.get(call.fingerprint)
        if known is not None:
            # Heard on a later source than the call kept: this call is the one to make again there.
            moved = bool(_BEGAN_ON[0]) and _BEGAN_ON[0] != known.source
            _HEARD[call.fingerprint] = HeardFault(call if moved else known.call, known.subsystem, known.first_at,
                                                  record.timestamp, known.times + 1,
                                                  _BEGAN_ON[0] if moved else known.source)
            _FIRST_HEARD[0] += moved
            return
        if len(_HEARD) >= _how_many_are_kept():
            return
        _HEARD[call.fingerprint] = HeardFault(call, record.subsystem, record.timestamp, record.timestamp,
                                              source=_BEGAN_ON[0])
        _FIRST_HEARD[0] += 1
    logger.info("A fault she can make again: %s.%s raised %s, from %s (%s:%d).", call.module, call.qualname,
                call.error_type.rsplit(".", 1)[-1], record.subsystem, call.file, call.line)
    with _LOCK:
        wakers = list(_WAKERS)
    for wake in wakers:
        try:
            wake()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("a fault's waker failed: %s", exc)


#: The goals whose mend was undone in her running process, for her loop to take back out of her source.
_UNDONE: list[str] = []


def _undo_a_mend_that_did_not_hold(record: DegradationRecord) -> None:
    from core.self_modification.into_the_running_process import undo_if_it_faulted

    undone = undo_if_it_faulted(getattr(record, "raised_in", None), record.error_type,
                                getattr(record, "failed_call", None))
    if undone is None or not undone.goal:
        return
    try:
        # Kept on her record at once, so an undo is taken back out of her source even across a restart.
        from core.agency.her_goal_at_work import note_on_offer

        raised_in = ".".join(getattr(record, "raised_in", None) or ())
        note_on_offer(undone.goal, undone={"at": time.time(), "because": f"{raised_in} raised "
                                           f"{str(record.error_type).rsplit('.', 1)[-1]} after it was loaded"})
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning("her undone mend %s was not written on her record: %s", undone.goal, exc)
    with _LOCK:
        if undone.goal not in _UNDONE:
            _UNDONE.append(undone.goal)
        wakers = list(_WAKERS)
    for wake in wakers:
        try:
            wake()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("a fault's waker failed: %s", exc)


def mends_undone() -> list[str]:
    """The goals whose mend did not hold in her running process and is still in her source, oldest first; each is
    taken off the list as it is read."""
    with _LOCK:
        taken = list(_UNDONE)
        _UNDONE.clear()
    return taken


def when_a_fault_is_first_heard(wake: Any) -> bool:
    """Call ``wake()`` each time a fault is heard for the first time (at most as many wakers as the tracker allows
    listeners); whether it was added."""
    with _LOCK:
        if wake in _WAKERS or len(_WAKERS) >= 8:
            return False
        _WAKERS.append(wake)
        return True


#: Each reason a fault could not be kept, said once: how much of her running can be made again, and what stops the rest.
_SAID_WHY_NOT: set[str] = set()


def _say_why_not_once(why: Any, record: DegradationRecord) -> None:
    reason = str(why or "").strip()
    if not reason:
        return
    with _LOCK:
        if reason in _SAID_WHY_NOT or len(_SAID_WHY_NOT) >= _how_many_are_kept():
            return
        _SAID_WHY_NOT.add(reason)
    logger.info("Not a fault she can make again: %s (%s from %s).", reason, record.error_type, record.subsystem)


def listen() -> bool:
    """Hear every degradation this process records, after the faults kept from her last run; whether this began it.

    The records her tracker already holds are heard too. LIVE 16 November 2026 a drill's planted fault was raised as
    her repair monitor started, before her autonomy module began listening, and was never heard. Listening begins
    before the held records are read, so none falls between; one recorded in that instant is heard twice, which only
    counts it once more.
    """
    with _LOCK:
        if _LISTENING[0]:
            return False
        _LISTENING[0] = True
    from core.agency.her_goal_at_work import source_head

    _BEGAN_ON[0] = source_head()
    recall()
    tracker = get_degradation_tracker()
    began = bool(tracker.add_listener(hear))
    for record in tracker.recent(limit=_how_many_are_kept()):
        hear(record)
    return began


def where_heard_faults_are_kept() -> Path:
    """Her state, beside her goal records: a fault heard before a restart is still hers to mend after it."""
    from core.runtime.state_ownership import state_root

    return state_root() / "her_faults" / "heard.json"


def _as_row(fault: HeardFault) -> dict[str, Any]:
    return {**dataclasses.asdict(fault), "call": dataclasses.asdict(fault.call)}


def _call_from(kept: Any) -> FailedCall:
    """A failed call as her state keeps it, the call that gave it what it refused among it."""
    call = dict(kept)
    call["keywords"] = tuple((str(key), str(value)) for key, value in call.get("keywords") or ())
    call["receiver_state"] = tuple((str(key), str(value)) for key, value in call.get("receiver_state") or ())
    for name in ("positional", "positional_names", "below", "causes"):
        call[name] = tuple(str(part) for part in call.get(name) or ())
    call["codes"] = tuple((str(key), str(value)) for key, value in call.get("codes") or ())
    call["caller"] = _call_from(call["caller"]) if isinstance(call.get("caller"), dict) else None
    return FailedCall(**call)


def _from_row(row: Any) -> HeardFault | None:
    try:
        return HeardFault(call=_call_from(row["call"]), subsystem=str(row["subsystem"]), first_at=float(row["first_at"]),
                          last_at=float(row["last_at"]), times=int(row["times"]), source=str(row.get("source") or ""))
    except (KeyError, TypeError, ValueError) as exc:
        logger.debug("a kept fault could not be read back: %s", exc)
        return None


def recall() -> int:
    """The faults kept from her last run, heard again; how many were new to this process."""
    path = where_heard_faults_are_kept()
    try:
        rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    except (OSError, ValueError) as exc:
        record_degradation("faults_she_can_reproduce", exc, severity="warning",
                           action=f"could not read {path}; faults heard before this run are not mended")
        return 0
    added = 0
    with _LOCK:
        for fault in filter(None, (_from_row(row) for row in rows if isinstance(row, dict))):
            if _raised_by_the_world(fault.call.error_type, fault.call.causes):
                continue  # kept before this was read; still the world's
            if fault.call.fingerprint not in _HEARD and len(_HEARD) < _how_many_are_kept():
                _HEARD[fault.call.fingerprint] = fault
                added += 1
    if added:
        logger.info("%d fault(s) she heard before this run are hers to mend in it.", added)
    return added


def _publish_heard_faults(heard_by: int, snapshot: tuple[HeardFault, ...]) -> None:
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    payload = json.dumps([_as_row(fault) for fault in snapshot], indent=1)
    with local_internal_governed_scope("faults_she_can_reproduce.keep", domain="file_write",
                                       receipt_prefix="her-heard-faults",
                                       constraints={"artifact": "aura.her_heard_faults.v1", "operation": "write"}):
        get_file_write_gateway().write_text(where_heard_faults_are_kept(), payload,
                                            source="faults_she_can_reproduce")
    with _LOCK:
        _KEPT[0] = heard_by


async def keep_what_was_heard() -> bool:
    """Ensure pending observations reach disk, with at most one snapshot publication in flight."""
    global _PENDING_WRITE
    with _LOCK:
        requested = _FIRST_HEARD[0]

    while True:
        with _LOCK:
            if _KEPT[0] >= requested:
                return False
            write = _PENDING_WRITE
            submitted = write is None or write.done()
            if submitted:
                write = submit_blocking_io(
                    copy_context().run, _publish_heard_faults, _FIRST_HEARD[0], tuple(_HEARD.values()),
                    label="faults_she_can_reproduce.keep",
                )
                _PENDING_WRITE = write
        # A caller can leave while the worker still owns publication. A newer snapshot must wait for it.
        settled = asyncio.wrap_future(write)
        settled.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        await asyncio.shield(settled)
        if submitted:
            return True


def faults_heard() -> list[HeardFault]:
    """The faults heard so far that can be made again, the most frequent first."""
    with _LOCK:
        heard = list(_HEARD.values())
    return sorted(heard, key=lambda fault: (-fault.times, fault.first_at))


def forget_for_test() -> None:
    global _PENDING_WRITE
    with _LOCK:
        assert _PENDING_WRITE is None or _PENDING_WRITE.done()
        _PENDING_WRITE = None
        _HEARD.clear()
        _SAID_WHY_NOT.clear()
        _UNDONE.clear()
        _FIRST_HEARD[0] = _KEPT[0] = 0
        _BEGAN_ON[0] = ""


def name_of(fault: HeardFault) -> str:
    """The test's file name: the function, and a digest of the fault, so the same fault is written once."""
    call = fault.call
    digest = hashlib.sha256(repr(call.fingerprint).encode("utf-8")).hexdigest()[:10]
    stem = re.sub(r"[^a-z0-9]+", "_", call.qualname.lower()).strip("_")[:60] or "call"
    return f"test_fault_{stem}_{digest}.py"


#: SQLite's primary result codes for a database another connection held, SQLITE_BUSY (5) and SQLITE_LOCKED (6): what
#: the call's own arguments do not carry, made again by holding the database from a second connection while the call
#: runs. The primary code is the low byte of the extended one, so SQLITE_BUSY_SNAPSHOT (517) and SQLITE_LOCKED_SHAREDCACHE
#: (262) are each the same thing held (https://www.sqlite.org/rescode.html).
_HELD_DATABASE = frozenset({5, 6})
_HELD_NAMES = frozenset({"SQLITE_BUSY", "SQLITE_LOCKED"})


def _a_held_database(codes: tuple[tuple[str, str], ...]) -> bool:
    for name, value in codes:
        if name == "sqlite_errorcode" and value.lstrip("-").isdigit() and int(value) & 0xFF in _HELD_DATABASE:
            return True
        if name == "sqlite_errorname" and any(value == held or value.startswith(held + "_") for held in _HELD_NAMES):
            return True
    return False

_RECORDED_AGAIN = '''

class _RecordedFaultAgain(AssertionError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def _records():
    """Her degradation tracker's records, or none where her runtime is not there to keep them."""
    return list(get_degradation_tracker().recent(limit=500)) if get_degradation_tracker is not None else []


def _recorded_since(before):
    """Return the complete identity witnessed by the degradation tracker."""
    seen = {id(record) for record in before}
    for record in _records():
        if id(record) in seen or getattr(record, "severity", None) in {"debug", "info"}:
            continue
        saved = getattr(record, "failed_call", None)
        kind = getattr(record, "exception_class", "") or getattr(saved, "error_type", "")
        where = getattr(record, "raised_in", None)
        if where and getattr(saved, "file", None):
            yield {"kind": kind, "module": where[0], "function": where[1],
                   "file": saved.file, "line": saved.line, "recorded": True,
                   "causes": getattr(saved, "causes", None), "codes": getattr(saved, "codes", None)}
'''

_COMPLETE_CALL = '''

ITERATION = {iteration!r}


def _body_of(function):
    if function is None or inspect.iscode(function):
        return function
    return getattr(inspect.unwrap(getattr(function, "__func__", function)), "__code__", None)


def _complete_call(value, function=None):
    \"\"\"Use what the replayed call gave as her code uses it. It is awaited where it is awaitable. Where the function's
    body is a generator, as her record says or as its code is now, the body runs only as it is iterated: it is run to its
    end, or entered and left where a context manager wraps it (contextlib.contextmanager).\"\"\"
    flags = getattr(_body_of(function), "co_flags", 0)
    iteration = ITERATION or ("async" if flags & inspect.CO_ASYNC_GENERATOR else
                              "sync" if flags & inspect.CO_GENERATOR else None)
    if iteration == "async":
        if inspect.isasyncgen(value):
            async def drain():
                async for _ in value:
                    pass

            return asyncio.run(drain())
        if hasattr(value, "__aenter__") and hasattr(value, "__aexit__"):
            async def enter():
                async with value:
                    pass

            return asyncio.run(enter())
        raise TypeError("the replay no longer returns an async generator")
    if iteration == "sync":
        if inspect.isgenerator(value):
            for _ in value:
                pass
            return None
        if hasattr(value, "__enter__") and hasattr(value, "__exit__"):
            with value:
                pass
            return None
        raise TypeError("the replay no longer returns a generator")
    if inspect.isawaitable(value):
        async def wait():
            return await value

        return asyncio.run(wait())
    return value
'''


def _completion_source(call: FailedCall) -> str:
    """How the written test uses what the call gives, as her code used it. LIVE 17 December 2026 a fault in a function
    a context manager wraps (building._a_browser, contextlib.asynccontextmanager) was heard before her record kept how a
    call is iterated, and its test got the manager back, ran none of the function, and passed."""
    return _COMPLETE_CALL.format(iteration=call.iteration)


#: Past the five seconds Python's sqlite3 waits for a held database by default (sqlite3.connect's ``timeout``).
_HELD_SECONDS = 6.0

_HELD_BY_ANOTHER = f'''

def _held_by_another(real=sqlite3.connect):
    """Each database the call opens, held first by another connection that takes its write lock and lets it go after
    {_HELD_SECONDS} seconds: what SQLite said happened when she raised this."""
    def connect(database, *args, **kwargs):
        name = os.fspath(database) if isinstance(database, (str, bytes, os.PathLike)) else ""
        if name and name not in (":memory:", b":memory:"):
            holder = real(name, timeout=0, isolation_level=None, check_same_thread=False, uri=kwargs.get("uri", False))
            try:
                holder.execute("BEGIN EXCLUSIVE")
                timer = threading.Timer({_HELD_SECONDS}, holder.close)
                timer.daemon = True
                timer.start()
            except sqlite3.Error:
                holder.close()
        return real(database, *args, **kwargs)
    return connect
'''


def where_it_met_the_world(call: FailedCall) -> tuple[tuple[str, ...], str] | None:
    """The call her code made into code not hers that the fault was raised in: the last two parts of its file's path and
    its qualified name, from the frames her record keeps below hers (``FailedCall.below``); None where it was raised in
    her own code. Two parts, so that it is found again wherever her environment's files are kept."""
    if not call.below:
        return None
    place, _, qualname = call.below[0].rpartition(" ")
    path = Path(place.rpartition(":")[0])
    return (tuple(path.parts[-2:]), qualname) if qualname and path.name else None


_MET_THE_WORLD = """

MET_AT = {met!r}
HERS = {hers!r}
RAISED = {raised!r}
CAUSES = {causes!r}
CODES = {codes!r}
_MET = []


def _made(spelled, said):
    module, _, name = spelled.rpartition(".")
    made = importlib.import_module(module or "builtins")
    for part in name.split("."):
        made = getattr(made, part)
    try:
        return made(said)
    except TypeError:
        # One that takes more than words to make (UnicodeDecodeError) is made with them only.
        error = made.__new__(made)
        BaseException.__init__(error, said)
        return error


def _as_it_was_raised():
    error = held = _made(*RAISED)
    for cause in CAUSES:
        held.__cause__ = held = _made(cause, "")
    for name, value in CODES:
        try:
            setattr(error, name, int(value) if value.lstrip("-").isdigit() else value)
        except (AttributeError, TypeError):
            pass
    return error


def _raised_where_she_met_it(before):
    \"\"\"The call her code made into what raised raises what it raised then, once, as it is entered after her function
    is. After, and not beneath: her code may make it from a task of its own (asyncio.wait_for), whose frames start
    from the event loop.\"\"\"
    entered = []

    def calls(frame, event, _arg):
        if event != "call":
            return None
        code = frame.f_code
        if code.co_qualname == HERS[1] and code.co_filename.endswith(HERS[0]):
            entered.append(True)
        elif entered and code.co_qualname == MET_AT[1] and Path(code.co_filename).parts[-len(MET_AT[0]):] == MET_AT[0]:
            sys.settrace(before)
            _MET.append(_as_it_was_raised())
            raise _MET[0]
        return None
    return calls


def _let_out(error):
    \"\"\"Where what was raised where her code met the world came out of her function, her function raised it: the same
    error, however many functions of hers it now passes through below the one it was heard in.\"\"\"
    if not _MET or error is not _MET[0]:
        return
    from core.runtime.exception_evidence import exception_evidence

    held = error.__traceback__
    while held is not None:
        frame = held.tb_frame
        if frame.f_code.co_qualname == HERS[1] and frame.f_code.co_filename.endswith(HERS[0]):
            causes, codes = exception_evidence(error)
            evidence = {{"kind": f"{{type(error).__module__}}.{{type(error).__qualname__}}",
                        "module": frame.f_globals.get("__name__"), "function": HERS[1], "file": HERS[0],
                        "line": held.tb_lineno, "recorded": False, "causes": causes, "codes": codes}}
            raise _RecordedFaultAgain("it let out what was raised where it met the world", evidence) from error
        held = held.tb_next
"""


def test_source(fault: HeardFault, *, played_back: bool = False) -> str:
    """A test that makes the call again and fails if it raises what she raised, or records it again: her code catches
    and records most of its faults (CLAUDE.md, record_degradation), and a test that only waited for a raise passed on
    every one of those (LIVE 17-21 November 2026: "Not mended: its test did not raise what she raised", 5 of 12 stalls).
    A fault SQLite named as a held database is made again with the database held. With ``played_back``, one raised
    beneath her code is raised again where her code met it (``where_it_met_the_world``).

    The same fault gives the same test, however often it is heard: how often is kept with what she heard. LIVE 27 November
    2026 the test was written again into her workspace at each hearing with its count changed, and a workspace with a
    commit of hers on it could not then be brought up to her source, as a tree with changes in it is not rebased."""
    call = fault.call
    owner, _, rest = call.qualname.partition(".")
    callee = f"{owner}.{rest}" if rest else owner
    when = time.strftime("%d %B %Y %H:%M", time.localtime(fault.first_at))
    said = call.error_message.replace('"""', "'''")
    kind = _error_name(call)
    held = _a_held_database(call.codes)
    met = where_it_met_the_world(call) if played_back and not held else None
    head = (
        f'"""A fault from her own running, made again: {call.module}.{call.qualname} raised {call.error_type}.\n\n'
        f"Heard from {fault.subsystem}, first at {when}: {said}\n"
        f"Raised at {call.file}:{call.line}. Written by core/self_modification/faults_she_can_reproduce.py.\n"
        '"""\n'
    )
    imports = ["import asyncio\nimport inspect\n",
               "import os\nimport sqlite3\nimport threading\n\n" if held else "",
               "import importlib\nimport sys\nfrom pathlib import Path\n\n" if met else "",
               "try:\n    from core.runtime.errors import get_degradation_tracker\n"
               "except ImportError:  # a workspace without her runtime keeps no records\n"
               "    get_degradation_tracker = None\n"]
    if call.receiver_class:
        # A method: its instance rebuilt as it was when it raised, without its __init__ (test carving).
        root = call.receiver_class.split(".")[0]
        state = "{" + ", ".join(f"{name!r}: {value}" for name, value in call.receiver_state) + "}"
        method = "receiver." + call.qualname.rsplit(".", 1)[-1]
        imports.append(f"from {call.receiver_module} import {root}\n")
        made = (f"    receiver = {call.receiver_class}.__new__({call.receiver_class})\n"
                f"    receiver.__dict__.update({state})\n"
                f"    _complete_call({call.call_source(method)}, {method})\n")
    else:
        imports.append(f"from {call.module} import {owner}\n")
        made = f"    _complete_call({call.call_source(callee)}, {callee})\n"
    world = ""
    if met:
        world = _MET_THE_WORLD.format(met=met, hers=(call.file, call.qualname), raised=(call.error_type, call.error_message),
                                      causes=tuple(call.causes), codes=tuple(call.codes))
        # A test that never goes where her code met the world tells nothing of what her code does there, and says so.
        made = ("    tracing = sys.gettrace()\n    sys.settrace(_raised_where_she_met_it(tracing))\n    try:\n"
                + "".join("    " + line for line in made.splitlines(keepends=True))
                + "    except BaseException as error:\n        _let_out(error)\n        raise\n"
                + "    finally:\n        sys.settrace(tracing)\n"
                + "    if not _MET:\n"
                + "        raise AssertionError(f'with what it was given, her code never reached {MET_AT[1]}, where it met the world')\n")
    return (
        head + "".join(imports) + _RECORDED_AGAIN + _completion_source(call) + (_HELD_BY_ANOTHER if held else "") + world
        + "\n\n"
        f"def {Path(name_of(fault)).stem}({'monkeypatch' if held else ''}):\n"
        + ("    monkeypatch.setattr(sqlite3, \"connect\", _held_by_another())\n" if held else "")
        + "    before = _records()\n"
        + made
        + "    reported = [item for item in _recorded_since(before)\n"
        + f"                if (item['module'], item['function'], item['file']) == ({call.module!r}, {call.qualname!r}, {call.file!r})]\n"
        + f"    again = [item for item in reported if item['kind'] == {call.error_type!r}]\n"
        + "    if again:\n"
        + f"        raise _RecordedFaultAgain('it recorded {kind} again', again[0])\n"
        + "    if reported:\n"
        + "        raise _RecordedFaultAgain('it recorded a different fault instead', reported[0])\n"
    )


#: What a check that may be wrong is tried with, and how, in the test of what it still refuses.
_TRIED_WITH = """

class _Over(BaseException):
    \"\"\"A try of the check is over: not an Exception, so nothing the function catches keeps it going.\"\"\"


def _others(value, inside=True):
    \"\"\"Values near one it was given: less of it, more of it, none of it, and with an end of it changed.\"\"\"
    if isinstance(value, bool):
        yield not value
    elif isinstance(value, (int, float)):
        yield from (0, 1, -1, value - 1, value + 1, -value)
    elif isinstance(value, (str, bytes, list, tuple)):
        yield from (value[:0], value[:1], value[:-1], value + value[:1], value + value)
        for at in sorted({0, len(value) - 1}) if value and inside and isinstance(value, (list, tuple)) else ():
            for other in _others(value[at], False):
                yield type(value)([*value[:at], other, *value[at + 1:]])
    elif isinstance(value, (set, frozenset)):
        yield from (type(value)(), type(value)(list(value)[:1]), type(value)(list(value)[1:]))
    elif isinstance(value, dict):
        yield from ({}, dict(list(value.items())[:1]), dict(list(value.items())[1:]))
        for key in list(value)[:1] if inside else ():
            for other in _others(value[key], False):
                yield {**value, key: other}
    elif value is None:
        yield from (False, 0, "", [], {})
    if value is not None:
        yield None


def _refuses(call, code):
    \"\"\"Whether ``call`` gets as far as where the error is made. It is stopped there, or on the first line past it.\"\"\"
    came_to = []

    def lines(frame, event, _arg):
        if event == "line" and frame.f_lineno >= MADE_AT[0]:
            came_to.append(frame.f_lineno <= MADE_AT[1])
            raise _Over
        return lines

    def calls(frame, _event, _arg):
        return lines if frame.f_code is code else None

    before = sys.gettrace()
    sys.settrace(calls)
    try:
        _complete_call(call(), code)
    except (Exception, _Over):
        pass
    finally:
        sys.settrace(before)
    return came_to[:1] == [True]
"""


def still_refuses_test(fault: HeardFault) -> str:
    """Where the test that a fault's check still refuses something is written, from the top of her source."""
    return (FAULT_TESTS / name_of(fault).replace("test_fault_", "test_still_refuses_", 1)).as_posix()


def still_refuses_source(fault: HeardFault, rests: Any) -> str:
    """A test that the check of a refusal still refuses something, tried with what the fault was given and with values
    near it; "" where the call cannot be made with others. ``rests`` is what the refusal rests on in the code the test is
    run on, which is what says that trying it does nothing else (what_a_refusal_rests_on.could_be_the_check).

    LIVE 26 November 2026 her loop added a condition after a check so that it could never refuse. The statement that
    refuses was still there, the fault's test passed, and no test that touched the file was one that refused."""
    call = fault.call
    given = {**dict(zip(call.positional_names, call.positional, strict=False)), **dict(call.keywords)}
    fields = dict(call.receiver_state) if call.receiver_class else {}
    others = [name for name in rests.given if name in given]
    other_fields = [field for name in rests.held for field in [name.partition(".")[2]] if field in fields]
    if not rests.could_be_the_check or call.star_args or call.star_kwargs or not (others or other_fields):
        return ""
    owner, _, rest = call.qualname.partition(".")
    if call.receiver_class:
        imported = f"from {call.receiver_module} import {call.receiver_class.split('.')[0]}\n"
        receiver = (f"    receiver = {call.receiver_class}.__new__({call.receiver_class})\n"
                    "    receiver.__dict__.update({name: make() for name, make in FIELDS.items()})\n"
                    "    receiver.__dict__.update({name: value for name, value in fields.items()})\n"
                    f"    called = receiver.{call.qualname.rsplit('.', 1)[-1]}\n")
    else:
        imported = f"from {call.module} import {owner}\n"
        receiver = f"    called = {owner}{'.' + rest if rest else ''}\n"
    made = {name: f"lambda: {value}" for name, value in given.items()}
    held = {name: f"lambda: {value}" for name, value in fields.items()}
    return (
        f'"""What {call.module}.{call.qualname} refuses, it still refuses some of. Written by\n'
        'core/self_modification/faults_she_can_reproduce.py, for her own search, and never committed.\n"""\n'
        f"import asyncio\nimport inspect\nimport sys\n\n{imported}\n"
        f"MADE_AT = {tuple(rests.made_at)!r}\n"
        f"POSITIONAL = {tuple(call.positional_names)!r}\n"
        "GIVEN = {" + ", ".join(f"{name!r}: {value}" for name, value in made.items()) + "}\n"
        "FIELDS = {" + ", ".join(f"{name!r}: {value}" for name, value in held.items()) + "}\n"
        + _completion_source(call) + _TRIED_WITH + "\n\n"
        "def _refuses_with(given, fields):\n" + receiver +
        "    values = {**{name: make() for name, make in GIVEN.items()}, **given}\n"
        "    positional = [values.pop(name) for name in POSITIONAL]\n"
        "    code = inspect.unwrap(getattr(called, \"__func__\", called)).__code__\n"
        "    return _refuses(lambda: called(*positional, **values), code)\n\n\n"
        f"def {Path(still_refuses_test(fault)).stem}():\n"
        "    tried = [({}, {})]\n"
        f"    for name in {others!r}:\n"
        "        tried += [({name: other}, {}) for other in _others(GIVEN[name]())]\n"
        f"    for name in {other_fields!r}:\n"
        "        tried += [({}, {name: other}) for other in _others(FIELDS[name]())]\n"
        "    assert any(_refuses_with(given, fields) for given, fields in tried), \"it refuses nothing it was tried with\"\n"
    )


def _error_name(call: FailedCall) -> str:
    return call.error_type.rsplit(".", 1)[-1]


async def reproduce(fault: HeardFault, workspace: Path) -> Reproduction:
    """Write the fault's test in ``workspace`` and run it there; reproduced when it raises what she raised. Where the
    plain call does not, and the fault was raised beneath her code, the test that plays it back there is the one kept."""
    import asyncio

    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    folder = Path(workspace) / FAULT_TESTS
    path = folder / name_of(fault)
    test = (FAULT_TESTS / name_of(fault)).as_posix()
    gateway = get_file_write_gateway()
    call = fault.call
    tries = (False,) if _a_held_database(call.codes) or where_it_met_the_world(call) is None else (False, True)
    for played_back in tries:
        with local_internal_governed_scope("faults_she_can_reproduce.test", domain="file_write",
                                           receipt_prefix="her-fault-test",
                                           constraints={"artifact": "aura.her_fault_test.v1", "operation": "write"}):
            await gateway.ensure_directory_async(folder, source="faults_she_can_reproduce")
            await gateway.write_text_async(path, test_source(fault, played_back=played_back),
                                           source="faults_she_can_reproduce")
        run = await asyncio.to_thread(_run_the_test, test, Path(workspace))
        made = _what_the_run_made(fault, test, run)
        if made.reproduced:
            break
    return made


def _what_the_run_made(fault: HeardFault, test: str, run: _FaultTestRun) -> Reproduction:
    output, witness = run.output, run.witness
    call = fault.call
    same_call = (
        run.observed and run.failed and witness.get("kind") == call.error_type and witness.get("file") == call.file
        and witness.get("module") == call.module and witness.get("function") == call.qualname
    )
    reproduced = same_call and (witness.get("causes"), witness.get("codes")) == (
        list(call.causes), [list(code) for code in call.codes],
    )
    if same_call and not reproduced:
        output = f"The same function raised the same outer exception with different or missing causal evidence.\n{output}"
    elif witness.get("recorded") and witness.get("kind") != call.error_type:
        output = f"The replay recorded {witness.get('kind')} instead of {call.error_type}.\n{output}"
    line = witness.get("line")
    return Reproduction(fault, test, reproduced, output,
                        line if reproduced and type(line) is int else None, observed=run.observed)


def made_again(call: FailedCall, output: str) -> bool:
    """Whether a failed run of a fault's test made the fault again: it recorded the same kind of fault in the same
    function (the test checks that place itself), or it raised the same kind with the same function of hers innermost
    in its traceback. The kind alone is not enough: her browser's fetch, run in a workspace with no network, raises a
    RuntimeError too, for another reason than the 403 she heard. The function, not the line, is compared, since her
    source moves under a fault heard days before."""
    kind = _error_name(call)
    if f"it recorded {kind} again" in output:
        return True
    if not re.search(rf"\b{re.escape(kind)}\b", output):
        return False
    function = call.qualname.rsplit(".", 1)[-1]
    return not call.file or re.search(rf"{re.escape(call.file)}:\d+: in {re.escape(function)}\b", output) is not None


def raised_again_at(call: FailedCall, output: str) -> int | None:
    """The line the function raised at when its fault was made again, by the run's own traceback; None where it was
    recorded and not raised, which leaves no line."""
    function = call.qualname.rsplit(".", 1)[-1]
    lines = re.findall(rf"{re.escape(call.file)}:(\d+): in {re.escape(function)}\b", output) if call.file else []
    return int(lines[-1]) if lines else None


def _run_the_test(test: str, workspace: Path) -> _FaultTestRun:
    """Run the single carved test and get an independent exception witness."""
    import tempfile

    from core.governance_context import local_internal_governed_scope
    from core.runtime.subprocess_gateway import get_subprocess_gateway
    from core.self_modification.a_checks_environment import a_checks_environment

    witness_program = Path(__file__).resolve().parents[2] / "tools" / "aura_repair_fault_witness.py"
    with tempfile.TemporaryDirectory(prefix="aura-fault-witness-") as scratch:
        receipt = Path(scratch) / "exception.json"
        trial = Path(scratch) / "trial.json"
        env = a_checks_environment(log_dir=str(Path(scratch) / "logs"), AURA_FAULT_WITNESS=str(receipt),
                                   AURA_REPAIR_TRIAL_WITNESS=str(trial))
        argv = [
            "nice", "-n", "10", sys.executable, str(witness_program),
            "-q", "-p", "no:cacheprovider", "--tb=short", test,
        ]
        deadline = time.monotonic() + _RUN_SECONDS

        def trial_deadline(_pid: int) -> str:
            return "fault witness wall-time budget exhausted" if time.monotonic() >= deadline else ""

        try:
            with local_internal_governed_scope(
                "faults_she_can_reproduce.run", domain="tool_execution", receipt_prefix="her-fault-run",
                constraints={"artifact": "aura.her_fault_run.v1", "operation": "check"},
            ):
                done = get_subprocess_gateway().run(
                    argv, cwd=workspace, env=env, timeout=_RUN_SECONDS, capture_output=True,
                    source="faults_she_can_reproduce.run", accelerator_capability="none",
                    stop_when=trial_deadline, stdin_devnull=True,
                )
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            record_degradation("faults_she_can_reproduce", exc, severity="warning",
                               action=f"could not run {test}; the fault is not counted as reproduced")
            return _FaultTestRun(False, False, f"the test could not be run: {type(exc).__name__}: {exc}", {})
        output = ((done.stdout or "") + (done.stderr or "")).strip()[-3000:]
        try:
            evidence = json.loads(trial.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            evidence = None
        called = evidence.get("called") if isinstance(evidence, dict) else None
        observed = (done.returncode in (0, 1) and isinstance(called, list) and len(called) == 1
                    and isinstance(called[0], str) and called[0].partition("::")[0] == test
                    and evidence.get("exit_status") == done.returncode)
        try:
            witness = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            witness = None
        return _FaultTestRun(done.returncode == 1, observed, output, witness if isinstance(witness, dict) else {})


def as_defect(reproduction: Reproduction) -> Any:
    """The reproduced fault as repair by selection takes a defect: its test, the file it was raised in, its failure."""
    from core.self_modification.repair_by_selection import Defect

    if not reproduction.reproduced:
        raise ValueError("only a fault whose test raises what she raised is a defect")
    return Defect(tests=(reproduction.test,), files=(reproduction.fault.call.file,), seen=reproduction.output)


__all__ = [
    "FAULT_TESTS",
    "HeardFault",
    "Reproduction",
    "as_defect",
    "faults_heard",
    "hear",
    "keep_what_was_heard",
    "listen",
    "mends_undone",
    "name_of",
    "raised_again_at",
    "reproduce",
    "recall",
    "still_refuses_source",
    "still_refuses_test",
    "test_source",
    "when_a_fault_is_first_heard",
    "where_it_met_the_world",
    "where_heard_faults_are_kept",
]
