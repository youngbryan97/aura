"""A program is started on macOS without a copy of the process that starts it.

Python starts a program by copying the whole process (fork) and having the copy become the program. The copy shares her
memory until either writes to it, so from then on every page she writes has to be fetched again, one at a time, under one
lock. On Linux Python avoids this (vfork); on macOS it does so only where the caller keeps every file open, names no
folder to start in and gives the program's full path.

MEASURED 13 December 2026, live: she started 87 programs in a minute (git, osascript, ls). In a look of hers at a board
57 s long, 9,751,114 pages were waited for where her table has 524,288, and 46% of the processor time was the system's.
Offline, a table of 16,384 pages with nine programs started beside it waited for 176,095 pages started by copying, and
2,112 started directly.

macOS can start a program directly (posix_spawn), in a folder, in a session or group of its own, and with no file open in
it but those it is given. ``start_programs_without_a_copy`` has ``subprocess.Popen`` do that wherever the call asks for
nothing more. A call that does (another user, a umask, code to run in the copy) and one macOS refuses go the way they
went, so what is raised for a missing program or folder is what Python raises.
"""
from __future__ import annotations

import ctypes
import inspect
import logging
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Iterable
from functools import lru_cache, wraps
from typing import Any

logger = logging.getLogger("Aura.Runtime.ProgramsStartedWithoutACopy")

__all__ = ["start_programs_without_a_copy", "started_directly"]

# spawn.h, macOS.
_SETPGROUP, _SETSIGDEF, _SETSID, _CLOEXEC_DEFAULT = 0x0002, 0x0004, 0x0400, 0x4000

#: What ``Popen._execute_child`` is given, in order (Python 3.11 to 3.14). Given anything else, it is left as it is.
_GIVEN = ("self", "args", "executable", "preexec_fn", "close_fds", "pass_fds", "cwd", "env", "startupinfo",
          "creationflags", "shell", "p2cread", "p2cwrite", "c2pread", "c2pwrite", "errread", "errwrite",
          "restore_signals", "gid", "gids", "uid", "umask", "start_new_session", "process_group")


@lru_cache(maxsize=1)
def _system() -> ctypes.CDLL:
    system = ctypes.CDLL(None)
    system._NSGetEnviron.restype = ctypes.POINTER(ctypes.c_void_p)
    return system


def _checked(code: int) -> None:
    if code:
        raise OSError(code, os.strerror(code))


def _words(words: Iterable[Any]) -> ctypes.Array[ctypes.c_char_p]:
    """Words as a program is given them. One with an end of its own inside would be cut there without a word."""
    encoded = [os.fsencode(word) for word in words]
    if any(b"\0" in word for word in encoded):
        raise ValueError("embedded null byte")
    return (ctypes.c_char_p * (len(encoded) + 1))(*encoded, None)


def _where_it_is(program: Any, env: Any) -> bytes | None:
    """The program's full path, looked for where a shell would. None where it has none that does not depend on the folder
    it is started in."""
    named = os.fsencode(program)
    if os.path.dirname(named):
        return named if os.path.isabs(named) else None
    for folder in os.get_exec_path(env):
        at = os.path.join(os.fsencode(folder), named)
        if os.path.isabs(at) and os.path.isfile(at) and os.access(at, os.X_OK):
            return at
    return None


def _start(path: bytes, argv: list[Any], env: Any, *, becomes: list[tuple[int, int]], keeps: Iterable[int],
           closes_the_rest: bool, cwd: Any, signals: list[int], session: bool, group: int) -> int:
    """Start ``path`` directly and return its process id. Each of ``becomes`` is one of her files and what it is to be in
    the program; ``keeps`` are files it is given as they are."""
    system = _system()
    words = _words(argv)
    surroundings: Any = (_words(os.fsencode(k) + b"=" + os.fsencode(v) for k, v in env.items()) if env is not None
                         else ctypes.c_void_p(system._NSGetEnviron().contents.value))
    attributes, actions, pid = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_int()
    _checked(system.posix_spawnattr_init(ctypes.byref(attributes)))
    try:
        _checked(system.posix_spawn_file_actions_init(ctypes.byref(actions)))
        try:
            flags = (_CLOEXEC_DEFAULT if closes_the_rest else 0) | (_SETSID if session else 0)
            if signals:
                flags |= _SETSIGDEF
                as_begun = ctypes.c_uint32(sum(1 << (number - 1) for number in signals))
                _checked(system.posix_spawnattr_setsigdefault(ctypes.byref(attributes), ctypes.byref(as_begun)))
            if group >= 0:
                flags |= _SETPGROUP
                _checked(system.posix_spawnattr_setpgroup(ctypes.byref(attributes), ctypes.c_int(group)))
            _checked(system.posix_spawnattr_setflags(ctypes.byref(attributes), ctypes.c_short(flags)))
            if cwd is not None:
                _checked(system.posix_spawn_file_actions_addchdir_np(ctypes.byref(actions), os.fsencode(cwd)))
            for hers, its in becomes:
                _checked(system.posix_spawn_file_actions_adddup2(ctypes.byref(actions), hers, its))
            for kept in keeps:
                _checked(system.posix_spawn_file_actions_addinherit_np(ctypes.byref(actions), kept))
            _checked(system.posix_spawn(ctypes.byref(pid), path, ctypes.byref(actions), ctypes.byref(attributes), words,
                                        surroundings))
        finally:
            system.posix_spawn_file_actions_destroy(ctypes.byref(actions))
    finally:
        system.posix_spawnattr_destroy(ctypes.byref(attributes))
    return int(pid.value)


def _given_to_it(number: int) -> bool:
    """Whether one of her three standard files is open and is passed on to what she starts."""
    try:
        return os.get_inheritable(number)
    # not a failure: it is closed, and the program begins without it
    except OSError:
        return False


def started_directly(by_copying: Callable[..., None]) -> Callable[..., None]:
    """``Popen._execute_child`` starting the program directly where it can, and as ``by_copying`` does where it
    cannot."""

    @wraps(by_copying)
    def _execute_child(self: Any, args: Any, executable: Any, preexec_fn: Any, close_fds: bool, pass_fds: Any, cwd: Any,
                       env: Any, startupinfo: Any, creationflags: int, shell: bool, p2cread: int, p2cwrite: int,
                       c2pread: int, c2pwrite: int, errread: int, errwrite: int, restore_signals: bool, gid: Any,
                       gids: Any, uid: Any, umask: int, start_new_session: bool, process_group: int) -> None:
        def as_before() -> None:
            by_copying(self, args, executable, preexec_fn, close_fds, pass_fds, cwd, env, startupinfo, creationflags,
                       shell, p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite, restore_signals, gid, gids, uid,
                       umask, start_new_session, process_group)

        hers = (p2cread, c2pwrite, errwrite)
        if (preexec_fn is not None or gid is not None or gids is not None or uid is not None or umask >= 0
                # One of hers that is itself a standard file could be written over before it is passed on.
                or any(0 <= number <= 2 for number in hers) or (shell and isinstance(args, os.PathLike))):
            return as_before()
        argv = [args] if isinstance(args, (str, bytes, os.PathLike)) else list(args)
        if shell:
            argv = [executable or "/bin/sh", "-c", *argv]
        program = executable or (argv[0] if argv else "")
        try:
            path = _where_it_is(program, env)
            if path is None:
                return as_before()
        # not a failure: what cannot be started so is started as before, which raises what Python raises
        except (TypeError, ValueError):
            return as_before()
        # Told before it is done, as Python tells it, so that a hook that refuses it is heeded.
        sys.audit("subprocess.Popen", program, argv, cwd, env)
        try:
            pid = _start(path, argv, env,
                         becomes=[(number, its) for its, number in enumerate(hers) if number != -1],
                         keeps=[*(its for its, number in enumerate(hers) if number == -1 and _given_to_it(its)),
                                *(int(number) for number in pass_fds)],
                         closes_the_rest=close_fds, cwd=cwd,
                         signals=[signal.SIGPIPE, signal.SIGXFSZ] if restore_signals else [],
                         session=start_new_session, group=process_group)
        # not a failure: what cannot be started so is started as before, which raises what Python raises
        except (OSError, TypeError, ValueError):
            return as_before()
        self.pid = pid
        self._child_created = True
        self._close_pipe_fds(p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite)
        return None

    return _execute_child


def start_programs_without_a_copy() -> bool:
    """From here on this process starts programs directly where it can. Whether it does: only on macOS, and only where
    Python starts them as it is known to."""
    by_copying = getattr(subprocess.Popen, "_execute_child", None)
    if sys.platform != "darwin" or by_copying is None:
        return False
    if getattr(by_copying, "__wrapped__", None) is not None:
        return True
    given = tuple(inspect.signature(by_copying).parameters)
    if given != _GIVEN:
        logger.warning("programs are still started by copying this process: Python's way of it has changed (%s)",
                       ", ".join(given))
        return False
    subprocess.Popen._execute_child = started_directly(by_copying)  # type: ignore[attr-defined]
    logger.info("programs are started without a copy of this process")
    return True
