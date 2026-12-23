"""Canonical AtomicWriter — single durable-write gateway.

Postgres-grade durability requires that every persistent write is:

    write to a temp file in the same directory
    flush + fsync the file
    fsync the parent directory
    atomic rename over the target

Crash points (between any of those steps) must leave the target either
unchanged (old committed state) or fully replaced (new committed state).

This module exposes:

- atomic_write_bytes(path, payload)
- atomic_write_text(path, text)
- atomic_append_text(path, text)
- atomic_write_json(path, obj, schema_version)
- atomic_hardlink_replace(source, target)
- durable_replace(source, target)
- durable_unlink(path)

with explicit schema-version envelopes so loaders can detect ancient
records and refuse rather than silently misread.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import stat
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.AtomicWriter")

PathLike = str | Path

DEFAULT_TEMP_PREFIX = ".aura_atomic_"
_interprocess_locks: dict[Path, _ReentrantFileLockState] = {}
_interprocess_locks_guard = threading.Lock()


class _ReentrantFileLockState:
    """One process-local owner for a path-backed advisory lock."""

    def __init__(self) -> None:
        self.thread_lock = threading.RLock()
        self.depth = 0
        self.fd: int | None = None


class AtomicWriteError(RuntimeError):
    """Raised when an atomic write cannot complete."""


class AppendOutcomeUnknownError(AtomicWriteError):
    """An append may have written bytes before its durability could be confirmed."""

    def __init__(self, message: str, *, extent: AppendExtent | None = None) -> None:
        super().__init__(message)
        self.extent = extent


class FileDurabilityError(OSError):
    """The filesystem could not confirm a requested sync."""


#: True when this platform's fsync() leaves data in the drive's own write
#: cache, so that only F_FULLFSYNC actually reaches stable storage.
#:
#: This is macOS behaviour and it is documented, not suspected: fsync(2) there
#: pushes to the device and returns, and Apple's guidance is to use
#: fcntl(F_FULLFSYNC) when the write must survive power loss. Aura runs on
#: macOS, so until now every "durable" write in the runtime — mind-state
#: backups and hash-chained ledgers included — was durable against process
#: death but not against power loss, and nothing said so.
_FSYNC_NEEDS_FULLSYNC = sys.platform == "darwin" and hasattr(fcntl, "F_FULLFSYNC")

#: Set once when F_FULLFSYNC is asked for and the filesystem refuses it.
#: Network and some virtual filesystems return EINVAL/ENOTSUP; retrying per
#: call would pay the failed syscall forever.
_fullsync_unsupported = False


def _fsync_file(fd: int, *, full: bool = False, require_sync: bool = False) -> None:
    # Every durable write in the runtime funnels through here, which makes
    # it the one place worth instrumenting: fsync is the blocking call that
    # froze the live event loop for 20 minutes, and it is IO stall by
    # definition. PSI accounts the wait; lockdep reports (once per call
    # site) if we are about to block while holding a lock.
    #
    # `full` requests F_FULLFSYNC — a real flush of the drive cache rather
    # than a handoff to it. It is opt-in rather than the default precisely
    # because of that 20-minute freeze: F_FULLFSYNC is far slower, and making
    # every write in the runtime pay for power-loss durability would trade a
    # silent correctness gap for a loud liveness one. Callers that hold
    # something they cannot reconstruct ask for it; everyone else does not.
    from core.runtime.lockdep import assert_no_locks_held, report_blocking_on_loop
    from core.runtime.pressure_stall import Resource, stall

    global _fullsync_unsupported

    assert_no_locks_held("fsync")
    report_blocking_on_loop("fsync")
    want_full = full and _FSYNC_NEEDS_FULLSYNC and not _fullsync_unsupported
    used_full = False
    started = time.perf_counter()
    with stall(Resource.IO):
        if want_full:
            try:
                fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
                used_full = True
            except OSError as exc:
                # The filesystem does not implement it. Fall through to plain
                # fsync rather than losing the write, and stop asking.
                _fullsync_unsupported = True
                logger.warning(
                    "F_FULLFSYNC unsupported on this filesystem (%s); durable "
                    "writes fall back to fsync and are no longer power-loss safe",
                    exc,
                )
        if not used_full:
            try:
                os.fsync(fd)
            except (AttributeError, OSError) as exc:
                # The warning above already said the write is no longer
                # power-loss safe. This says the weaker fsync did not land
                # either, which is a different and worse thing.
                if require_sync:
                    raise FileDurabilityError("file sync failed") from exc
                logger.warning("Neither full nor plain fsync reached the disk: %s", exc)
    try:
        from core.observability.histograms import record

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        record("Aura.Fsync.DurationMs", elapsed_ms)
        if used_full:
            # Separate channel: the whole point of opting in is that the cost
            # is different, and a merged histogram would hide it.
            record("Aura.Fsync.FullDurationMs", elapsed_ms)
    except Exception:  # noqa: BLE001 — telemetry never blocks durability
        logger.debug("fsync histogram recording failed", exc_info=True)


def _fsync_dir(directory: Path, *, full: bool = False, require_sync: bool = False) -> None:
    if not hasattr(os, "O_DIRECTORY"):
        if require_sync:
            raise FileDurabilityError("directory sync is unsupported")
        return
    try:
        dir_fd = os.open(str(directory), os.O_DIRECTORY)
    except (FileNotFoundError, PermissionError, OSError) as exc:
        # A directory entry that is never synced is a rename that can be
        # lost on power failure, which is the whole claim of this module.
        if require_sync:
            raise FileDurabilityError(f"could not open directory for sync: {directory}") from exc
        logger.warning("Directory %s was not synced after a rename: %s", directory, exc)
        return
    try:
        _fsync_file(dir_fd, full=full, **({"require_sync": True} if require_sync else {}))
    except FileDurabilityError as exc:
        raise FileDurabilityError(f"directory sync failed: {directory}") from exc
    finally:
        os.close(dir_fd)


def confirm_file_durability(path: PathLike, *, max_bytes: int, power_safe: bool = False) -> None:
    """Sync an existing regular file and its directory before accepting it."""
    from core.runtime.file_read_gateway import open_stable_readonly_binary

    target = Path(path)
    with open_stable_readonly_binary(target, max_bytes=max_bytes) as (stream, _):
        _fsync_file(stream.fileno(), full=power_safe, require_sync=True)
        _fsync_dir(target.parent, full=power_safe, require_sync=True)


def ensure_private_directory(path: PathLike, *, durable: bool = True, restrict_existing: bool = True) -> Path:
    """Create a durability directory and restrict it to the current user.

    ``durable=False`` skips the fsync of the parent. Use it when the directory
    holds nothing worth recovering — a lock file, a probe, a cache — because
    the fsync is a blocking disk operation and callers reach this while
    holding locks.

    With ``restrict_existing=False``, keep the mode of a directory supplied
    by the caller. A newly created directory remains private.
    """

    directory = Path(path)
    # The parent is fsynced only when this call made the directory. A
    # directory that was already there changed nothing in its parent, and
    # the fsync was paid on every save that asked first: three at the tool
    # sandbox, one before each world-model checkpoint, all on the event loop
    # thread (live, 2026-09-19).
    created = not directory.is_dir()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if restrict_existing:
        directory.chmod(0o700)
    if durable and created:
        _fsync_dir(directory.parent)
    return directory


async def async_ensure_private_directory(path: PathLike) -> Path:
    import asyncio

    return await asyncio.to_thread(ensure_private_directory, path)


@contextmanager
def interprocess_file_lock(path: PathLike, *, private_parent: bool = True) -> Iterator[None]:
    """Serialize a multi-file transaction across threads and processes.

    ``flock`` semantics for separately opened descriptors vary by platform and
    are not a substitute for a process-local mutex. The registry closes that
    gap while preserving re-entrant use by the same thread.
    """

    requested = Path(path).expanduser()
    target = requested.parent.resolve(strict=False) / requested.name
    with _interprocess_locks_guard:
        state = _interprocess_locks.setdefault(target, _ReentrantFileLockState())
    state.thread_lock.acquire()
    try:
        if state.depth == 0:
            # durable=False: this directory exists to hold a lock file, which
            # is worthless after a crash. Fsyncing its parent to take a lock
            # put a blocking disk operation inside every first acquisition —
            # and callers reach here already holding their own locks, which is
            # how lockdep found it.
            ensure_private_directory(target.parent, durable=False, restrict_existing=private_parent)
            flags = os.O_RDWR | os.O_CREAT
            if hasattr(os, "O_CLOEXEC"):
                flags |= os.O_CLOEXEC
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            # Held from here, so that one waiting on another process is seen to be in use.
            fd = state.fd = os.open(str(target), flags, 0o600)
            try:
                os.fchmod(fd, 0o600)
                fcntl.flock(fd, fcntl.LOCK_EX)
            except BaseException:  # noqa: BLE001 - never leak fd on interruption
                state.fd = None
                os.close(fd)
                raise
        state.depth += 1
        try:
            yield
        finally:
            state.depth -= 1
            if state.depth == 0:
                held_fd = state.fd
                state.fd = None
                if held_fd is not None:
                    try:
                        fcntl.flock(held_fd, fcntl.LOCK_UN)
                    finally:
                        os.close(held_fd)
    finally:
        state.thread_lock.release()


def a_file_lock_is_in_use() -> bool:
    """Whether a file lock is held now, or waited for from another process. Its lock file is open until it is let go,
    and that is often by a thread nobody waits for."""
    with _interprocess_locks_guard:
        return any(state.fd is not None for state in _interprocess_locks.values())


def wait_for_file_locks(timeout: float) -> bool:
    """Wait until no file lock is in use, for at most ``timeout`` seconds; whether none is."""
    ends = time.monotonic() + timeout
    while a_file_lock_is_in_use():
        if time.monotonic() >= ends:
            return False
        time.sleep(0.01)
    return True


def _validated_file_mode(mode: int) -> int:
    if isinstance(mode, bool) or not isinstance(mode, int):
        raise TypeError("file mode must be an integer")
    if mode < 0 or mode & ~0o777:
        raise ValueError("file mode must contain only rwx permission bits")
    return mode


def atomic_write_bytes(
    path: PathLike,
    payload: bytes,
    *,
    durable: bool = True,
    power_safe: bool = False,
    require_sync: bool = False,
    mode: int = 0o600,
) -> None:
    """Atomically replace `path` with `payload`.

    ``durable=False`` keeps the write atomic (readers never observe a torn
    file) but skips both fsyncs. Probe files, caches, and other content that
    is worthless after a crash must use it: under memory-pressure thrash a
    single fsync has blocked the live event loop for 20 minutes.

    ``power_safe=True`` additionally requests F_FULLFSYNC, which is the only
    thing on macOS that flushes the drive's own write cache. Plain ``durable``
    survives process death; only ``power_safe`` survives power loss. It is
    opt-in because it is markedly slower, and the same 20-minute freeze is the
    reason not to make it the default for every write in the runtime. Reach for
    it when losing the write would lose something unreconstructable — mind
    state, ledger commitments, identity material.

    With ``require_sync``, a failed file or directory sync raises. A directory
    sync can fail after the replacement is visible.
    """
    if require_sync and not durable:
        raise ValueError("require_sync needs a durable write")
    sync_options = {"require_sync": True} if require_sync else {}
    target = Path(path)
    file_mode = _validated_file_mode(mode)
    parent = target.parent
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    fd, tmp_path_str = tempfile.mkstemp(prefix=DEFAULT_TEMP_PREFIX, dir=str(parent))
    tmp_path = Path(tmp_path_str)
    try:
        os.fchmod(fd, file_mode)
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            if durable:
                _fsync_file(fh.fileno(), full=power_safe, **sync_options)
        os.replace(tmp_path, target)
        if durable:
            # The rename must reach stable storage too, or a power loss can
            # leave the old name pointing at nothing on some filesystems.
            _fsync_dir(parent, full=power_safe, **sync_options)
    except OSError:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError as exc:
            # The write is failing and its error is re-raised below; this
            # names the temporary file that is now left behind.
            logger.warning("Temporary %s could not be removed: %s", tmp_path, exc)
        raise


def atomic_write_bytes_if_absent(
    path: PathLike,
    payload: bytes,
    *,
    durable: bool = True,
    mode: int = 0o600,
) -> bool:
    """Publish complete bytes exactly once without replacing an existing path.

    A fully written temporary file is hard-linked into place. ``link(2)`` is
    atomic and fails with ``EEXIST``, so concurrent publishers can verify the
    winning content without any reader observing a partial file.
    """

    target = Path(path)
    file_mode = _validated_file_mode(mode)
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path_str = tempfile.mkstemp(prefix=DEFAULT_TEMP_PREFIX, dir=str(parent))
    tmp_path = Path(tmp_path_str)
    published = False
    try:
        os.fchmod(fd, file_mode)
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            if durable:
                _fsync_file(fh.fileno())
        try:
            os.link(tmp_path, target, follow_symlinks=False)
            published = True
        except FileExistsError:
            # not a failure: this publishes only if the name is free, and
            # False is how the caller hears that it was taken.
            published = False
        if durable:
            _fsync_dir(parent)
        return published
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            # not a failure: the link above consumed it, which is the
            # ordinary path through here.
            pass


def atomic_write_text(
    path: PathLike,
    text: str,
    *,
    encoding: str = "utf-8",
    durable: bool = True,
    power_safe: bool = False,
    require_sync: bool = False,
    mode: int = 0o600,
) -> None:
    atomic_write_bytes(
        path,
        text.encode(encoding),
        durable=durable,
        power_safe=power_safe,
        mode=mode,
        **({"require_sync": True} if require_sync else {}),
    )


@dataclass
class _Replacement:
    payload: bytes | Callable[[], bytes]
    durable: bool
    power_safe: bool
    mode: int
    completion: Future[None] | None = None


@dataclass
class _Appends:
    texts: list[str]
    encoding: str
    completion: Future[None] | None = None


@dataclass
class _PendingWrites:
    jobs: deque[_Replacement | _Appends] = field(default_factory=deque)
    draining: bool = False


_BEHIND: dict[Path, _PendingWrites] = {}
_BEHIND_LOCK = checked_lock("core.runtime.atomic_writer.behind")


def _submit_write_behind(path: PathLike, job: _Replacement | _Appends, *, defer: bool = False) -> bool:
    import asyncio

    if not defer:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            job.completion = Future()
    key = Path(path).absolute()
    with _BEHIND_LOCK:
        schedule = key not in _BEHIND
        pending = _BEHIND.setdefault(key, _PendingWrites())
        preceding = pending.jobs[-1] if pending.jobs else None
        if job.completion is None and preceding is not None and preceding.completion is None:
            if isinstance(job, _Replacement) and isinstance(preceding, _Replacement):
                pending.jobs[-1] = job
                return False
            if isinstance(job, _Appends) and isinstance(preceding, _Appends) and job.encoding == preceding.encoding:
                preceding.texts.extend(job.texts)
                return False
        pending.jobs.append(job)
    if job.completion is not None:
        # Claim the drain if its worker has yet to start. A caller already on
        # that pool must not wait for its own queued work to become runnable.
        _drain_behind(key, pending)
        job.completion.result()
        return True
    if schedule:
        from core.runtime.executors import start_teardown_thread, submit_blocking_io

        try:
            submit_blocking_io(_drain_behind, key, pending, label=f"write_behind:{key.name}")
        except RuntimeError:
            start_teardown_thread(_drain_behind, key, pending, name=f"write_behind:{key.name}:shutdown")
    return False


def atomic_write_bytes_behind(
    path: PathLike,
    payload: bytes,
    *,
    durable: bool = True,
    power_safe: bool = False,
    mode: int = 0o600,
) -> bool:
    """Write now, or, on a thread that is running an event loop, soon and off it.

    For synchronous saves that async code reaches through ordinary calls: a
    preference file updated as a choice is made, three calls below an
    ``async def``. Both kinds of caller share a single drain per path.
    Adjacent deferred replacements coalesce. Off the loop a caller waits
    for its own replacement and receives its write errors. The durability
    options have the same meaning as in ``atomic_write_bytes``. Returns True
    when this replacement was written before returning.
    """
    return _submit_write_behind(path, _Replacement(bytes(payload), durable, power_safe, mode))


def atomic_write_text_behind(
    path: PathLike,
    text: str | Callable[[], str],
    *,
    encoding: str = "utf-8",
    durable: bool = True,
    power_safe: bool = False,
    mode: int = 0o600,
    defer: bool = False,
) -> bool:
    """Write text, or read a fresh snapshot when the path's writer is ready.

    Supply ``defer=True`` when a foreground worker may enqueue the save and
    continue. Snapshot functions must read state without making other writes.
    """
    if isinstance(text, str):
        payload: bytes | Callable[[], bytes] = text.encode(encoding)
    else:
        read = text

        def encode_snapshot() -> bytes:
            return read().encode(encoding)

        payload = encode_snapshot
    return _submit_write_behind(path, _Replacement(payload, durable, power_safe, mode), defer=defer)


def atomic_write_json_behind(
    path: PathLike,
    obj: Any,
    *,
    schema_version: int,
    schema_name: str | None = None,
    indent: int | None = 2,
    power_safe: bool = False,
) -> bool:
    """``atomic_write_json``'s envelope, written behind the loop when on it."""
    return atomic_write_text_behind(
        path,
        _json_envelope(path, obj, schema_version=schema_version, schema_name=schema_name, indent=indent),
        power_safe=power_safe,
    )


def _drain_behind(key: Path, pending: _PendingWrites) -> bool:
    with _BEHIND_LOCK:
        if _BEHIND.get(key) is not pending or pending.draining:
            return False
        pending.draining = True
    while True:
        with _BEHIND_LOCK:
            if not pending.jobs:
                del _BEHIND[key]
                return True
            job = pending.jobs.popleft()
        try:
            if isinstance(job, _Replacement):
                payload = job.payload() if callable(job.payload) else job.payload
                atomic_write_bytes(
                    key, payload, durable=job.durable, power_safe=job.power_safe, mode=job.mode,
                )
            else:
                atomic_append_text(key, "".join(job.texts), encoding=job.encoding)
        except Exception as exc:  # noqa: BLE001 - a failed job must settle without stranding later writes
            if job.completion is not None:
                job.completion.set_exception(exc)
            else:
                from core.runtime.errors import record_degradation

                record_degradation(
                    "atomic_writer", exc, action=f"a deferred write to {key.name} failed",
                    enforce_failure_policy=False,
                )
        else:
            if job.completion is not None:
                job.completion.set_result(None)


def atomic_append_text_behind(path: PathLike, text: str, *, encoding: str = "utf-8") -> bool:
    """Append now, or, on a thread that is running an event loop, soon and off it.

    Synchronous and deferred appends share the same ordering as replacements.
    Adjacent deferred appends with one encoding are batched without dropping
    any text. Returns True when the append was made before returning.

    For the day runs of 1 and 3 November: her OOM shed log and her reasoning
    memory each fsynced on the event loop from a coroutine, and every task
    waited on the disk while they did.
    """
    return _submit_write_behind(path, _Appends([text], encoding))


def flush_writes_behind(*, wait_s: float = 10.0) -> int:
    """Write everything still held, on this thread, and wait out writes in flight.

    Returns how many paths were drained here. Paths with an active owner stay
    with that owner. After taking over queued drains, wait up to ``wait_s`` for
    active writers to finish.
    """
    with _BEHIND_LOCK:
        pending = tuple(_BEHIND.items())
    drained = sum(_drain_behind(key, owner) for key, owner in pending)
    deadline = time.monotonic() + max(0.0, wait_s)
    while time.monotonic() < deadline:
        with _BEHIND_LOCK:
            if not _BEHIND:
                break
        time.sleep(0.005)
    return drained


def atomic_hardlink_replace(
    source: PathLike,
    target: PathLike,
    *,
    durable: bool = True,
) -> bool:
    """Atomically make ``target`` another name for a regular ``source`` file.

    Immutable multi-gigabyte artifacts often need a compatibility filename.
    Rewriting their bytes doubles storage and I/O; a hard link preserves the
    exact inode while still giving legacy readers a stable path. Readers see
    either the prior target or the complete source inode.

    Returns ``True`` when the target changed and ``False`` when it already
    names the source inode.
    """

    source_path = Path(source)
    target_path = Path(target)
    source_identity = source_path.lstat()
    if source_path.is_symlink() or not stat.S_ISREG(source_identity.st_mode):
        raise AtomicWriteError("hard-link source must be a regular file")
    if target_path.exists() and not target_path.is_symlink():
        try:
            if os.path.samefile(source_path, target_path):
                return False
        except OSError:
            # not a failure: two paths that cannot be compared are not
            # known to be the same file, and the link below decides.
            pass

    parent = target_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=DEFAULT_TEMP_PREFIX, dir=str(parent))
    temporary = Path(temporary_name)
    os.close(fd)
    temporary.unlink()
    try:
        os.link(source_path, temporary, follow_symlinks=False)
        linked_identity = temporary.lstat()
        if (
            not stat.S_ISREG(linked_identity.st_mode)
            or linked_identity.st_dev != source_identity.st_dev
            or linked_identity.st_ino != source_identity.st_ino
        ):
            raise AtomicWriteError("hard-link source changed during publication")
        os.replace(temporary, target_path)
        if durable:
            _fsync_dir(parent)
        return True
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            # not a failure: the rename above consumed it, which is the
            # ordinary path through here.
            pass


async def async_atomic_write_bytes(
    path: PathLike,
    payload: bytes,
    *,
    durable: bool = True,
    power_safe: bool = False,
    mode: int = 0o600,
) -> None:
    """Event-loop-safe atomic write: the fsync happens on a worker thread.

    Under memory-pressure thrash a single on-loop fsync has frozen the live
    event loop for ~20 minutes (12 recorded crashes). Async callers must use
    this lane; the sync functions are for threads and sync bootstrap only.

    ``power_safe`` is available here for the same reason it exists at all, and
    matters MORE on this lane: F_FULLFSYNC is the slower call, so it is exactly
    the one that must never run on the event loop. Going through the thread is
    what makes power-loss durability affordable for async callers.
    """
    import asyncio

    await asyncio.to_thread(
        atomic_write_bytes,
        path,
        payload,
        durable=durable,
        power_safe=power_safe,
        mode=mode,
    )


async def async_atomic_write_bytes_if_absent(
    path: PathLike,
    payload: bytes,
    *,
    durable: bool = True,
    mode: int = 0o600,
) -> bool:
    import asyncio

    return await asyncio.to_thread(
        atomic_write_bytes_if_absent,
        path,
        payload,
        durable=durable,
        mode=mode,
    )


async def async_atomic_write_text(
    path: PathLike,
    text: str,
    *,
    encoding: str = "utf-8",
    durable: bool = True,
    power_safe: bool = False,
    mode: int = 0o600,
) -> None:
    await async_atomic_write_bytes(
        path,
        text.encode(encoding),
        durable=durable,
        power_safe=power_safe,
        mode=mode,
    )


async def async_atomic_append_text(
    path: PathLike, text: str, *, encoding: str = "utf-8"
) -> None:
    import asyncio

    await asyncio.to_thread(atomic_append_text, path, text, encoding=encoding)


@dataclass(frozen=True, slots=True)
class AppendExtent:
    """Bytes appended to one inode, including any separator needed before the record."""

    device: int
    inode: int
    offset: int
    separated: bool


def atomic_append_text(path: PathLike, text: str, *, encoding: str = "utf-8") -> None:
    """Durably append text without reading or rewriting the existing target."""
    _append_text(path, text.encode(encoding), line=False)


def atomic_append_line(path: PathLike, text: str) -> AppendExtent:
    """Append a UTF-8 record without merging it into an unterminated last line."""
    return _append_text(path, (text + "\n").encode("utf-8"), line=True)


def confirm_appended_line(path: PathLike, text: str, extent: AppendExtent) -> None:
    """Confirm the identity, bytes, and durability of a previously written line."""
    from core.runtime.file_read_gateway import open_stable_readonly_binary

    target = Path(path)
    expected = (("\n" if extent.separated else "") + text + "\n").encode("utf-8")
    with open_stable_readonly_binary(target, max_bytes=sys.maxsize, share_append_lock=True) as (stream, identity):
        if (identity.device, identity.inode) != (extent.device, extent.inode):
            raise AppendOutcomeUnknownError("The journal changed before its append was confirmed", extent=extent)
        stream.seek(extent.offset)
        if stream.read(len(expected)) != expected:
            raise AppendOutcomeUnknownError("The expected line is absent from its recorded extent", extent=extent)
        _fsync_file(stream.fileno(), require_sync=True)
        _fsync_dir(target.parent, require_sync=True)
        current = target.lstat()
        if (current.st_dev, current.st_ino) != (extent.device, extent.inode):
            raise AppendOutcomeUnknownError("The journal was replaced during sync", extent=extent)


def _append_text(path: PathLike, payload: bytes, *, line: bool) -> AppendExtent:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_APPEND | getattr(os, "O_CLOEXEC", 0)
    flags |= os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK if line else os.O_WRONLY
    try:
        fd = os.open(str(target), flags, 0o600)
    except OSError as exc:
        raise AtomicWriteError(f"cannot open append target: {target}") from exc
    attempted = False
    completed_extent = None
    try:
        # Each append opens its own file description. The inode lock
        # serializes those writers even when they use different paths.
        fcntl.flock(fd, fcntl.LOCK_EX)
        state = os.fstat(fd)
        if line and not stat.S_ISREG(state.st_mode):
            raise AtomicWriteError("a line can only be appended to a regular file")
        separated = bool(line and state.st_size and os.pread(fd, 1, state.st_size - 1) != b"\n")
        if separated:
            payload = b"\n" + payload
        written = 0
        while written < len(payload):
            attempted = True
            count = os.write(fd, payload[written:])
            if count <= 0:
                raise OSError("append did not write its remaining bytes")
            written += count
        completed_extent = AppendExtent(state.st_dev, state.st_ino, state.st_size, separated)
        _fsync_file(fd, require_sync=line)
    except OSError as exc:
        if line and attempted:
            raise AppendOutcomeUnknownError(
                f"the append to {target} could not be confirmed", extent=completed_extent,
            ) from exc
        raise AtomicWriteError(f"cannot append to target: {target}") from exc
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError as exc:
            logger.warning("Append lock would not release on %s: %s", target, exc)
        os.close(fd)
    try:
        _fsync_dir(target.parent, require_sync=line)
    except OSError as exc:
        if line:
            raise AppendOutcomeUnknownError(
                f"the append to {target} could not be confirmed", extent=completed_extent,
            ) from exc
        raise
    return AppendExtent(state.st_dev, state.st_ino, state.st_size, separated)


def atomic_write_json(
    path: PathLike,
    obj: Any,
    *,
    schema_version: int,
    schema_name: str | None = None,
    indent: int | None = 2,
    power_safe: bool = False,
    require_sync: bool = False,
) -> None:
    """Atomically write a JSON envelope `{schema, version, payload}`.

    ``power_safe=True`` requests F_FULLFSYNC for records that cannot be
    reconstructed if the machine loses power — identity, commitments, ledger
    state. See :func:`atomic_write_bytes` for why it is not the default.
    """
    text = _json_envelope(
        path, obj, schema_version=schema_version, schema_name=schema_name, indent=indent
    )
    asked: dict[str, Any] = {"require_sync": True} if require_sync else {}
    atomic_write_text(path, text, power_safe=power_safe, **asked)


def _json_envelope(
    path: PathLike,
    obj: Any,
    *,
    schema_version: int,
    schema_name: str | None,
    indent: int | None,
) -> str:
    if not isinstance(schema_version, int) or schema_version < 1:
        raise AtomicWriteError("schema_version must be a positive int")
    target = Path(path)
    inferred_schema = schema_name or target.stem or target.name or "atomic_json"
    envelope = {
        "schema": inferred_schema,
        "schema_name": inferred_schema,
        "schema_version": schema_version,
        "payload": obj,
    }
    return json.dumps(envelope, indent=indent, sort_keys=True, default=str)


async def async_atomic_write_json(
    path: PathLike,
    obj: Any,
    *,
    schema_version: int,
    schema_name: str | None = None,
    indent: int | None = 2,
    power_safe: bool = False,
) -> None:
    """Event-loop-safe atomic_write_json: serialization + fsync on a worker thread."""
    import asyncio

    await asyncio.to_thread(
        atomic_write_json,
        path,
        obj,
        schema_version=schema_version,
        schema_name=schema_name,
        indent=indent,
        power_safe=power_safe,
    )


def durable_replace(source: PathLike, target: PathLike) -> None:
    """Atomically move ``source`` over ``target`` and fsync both directories."""

    source_path = Path(source)
    target_path = Path(target)
    if not os.path.lexists(source_path):
        raise FileNotFoundError(f"durable replace source does not exist: {source_path}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source_path, target_path)
    _fsync_dir(source_path.parent)
    if target_path.parent != source_path.parent:
        _fsync_dir(target_path.parent)


def durable_move_to_empty_path(source: PathLike, target: PathLike) -> None:
    """Rename atomically only if the destination name is still unoccupied."""
    import ctypes
    import errno

    source_path, target_path = Path(source), Path(target)
    libc = ctypes.CDLL(None, use_errno=True)
    source_name, target_name = os.fsencode(source_path), os.fsencode(target_path)
    if sys.platform == "darwin" and (rename := getattr(libc, "renamex_np", None)) is not None:
        rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        status = rename(source_name, target_name, 0x00000004)  # RENAME_EXCL
    elif sys.platform == "linux" and (rename := getattr(libc, "renameat2", None)) is not None:
        rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        status = rename(-100, source_name, -100, target_name, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, "exclusive rename is unavailable", str(target_path))
    if status != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target_path))
    _fsync_dir(source_path.parent)
    if target_path.parent != source_path.parent:
        _fsync_dir(target_path.parent)


async def async_durable_replace(source: PathLike, target: PathLike) -> None:
    import asyncio

    await asyncio.to_thread(durable_replace, source, target)


def durable_unlink(path: PathLike, *, missing_ok: bool = False) -> bool:
    """Delete a file/symlink and fsync its parent directory."""

    target = Path(path)
    if not os.path.lexists(target):
        if missing_ok:
            return False
        raise FileNotFoundError(target)
    if target.is_dir() and not target.is_symlink():
        raise IsADirectoryError(target)
    os.unlink(target)
    _fsync_dir(target.parent)
    return True


async def async_durable_unlink(path: PathLike, *, missing_ok: bool = False) -> bool:
    import asyncio

    return await asyncio.to_thread(durable_unlink, path, missing_ok=missing_ok)


def read_json_envelope(path: PathLike) -> dict[str, Any]:
    target = Path(path)
    raw = target.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict) or "schema_version" not in data:
        raise AtomicWriteError(
            f"file at {target} is not a versioned envelope (missing schema_version)"
        )
    return data


def json_payload(path: PathLike) -> Any:
    """What was written to ``path``: the payload of the envelope ``atomic_write_json`` writes, or the whole of a file
    written without one. A reader handed the envelope itself finds none of its own keys at the top, and until 15
    December 2026 three of them were: her influence ledger, her durable learning ledger and her release certificates
    were each written and never read back."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "schema_version" in data and "payload" in data:
        return data["payload"]
    return data


def cleanup_partial_writes(directory: PathLike) -> int:
    """Remove leftover temp files from interrupted writes. Returns count."""
    parent = Path(directory)
    if not parent.exists():
        return 0
    removed = 0
    for child in parent.iterdir():
        if child.name.startswith(DEFAULT_TEMP_PREFIX):
            try:
                child.unlink()
                removed += 1
            except OSError:
                continue
    return removed
