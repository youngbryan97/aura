"""Whether any call gets past a check of hers, by running the tests that could (Master Todo F15).

A check that refuses one call and lets others by tells two kinds of call apart, and what it refused is what should
change. One that no call is known to get past may be wrong itself, as ``if len(rows) > 0`` is before "there are no rows".

This is a pytest plugin. It watches one function while the tests run. A call has got past when a condition of the check
was reached, the error was not made, and the function came back. The first test where one does is said at the end of the
run. A run that was cut short says nothing, and shows nothing.

It is loaded into the test process of her workspace, as forcing_session.py is, under a name of its own. So what it needs
there is Python's own.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

__all__ = ["PastACheck", "pytest_invocation", "what_got_past"]

#: The module name the plugin is loaded under in a test process.
PLUGIN = "aura_what_gets_past"
#: The environment variable that says what to watch.
SPEC = "AURA_WHAT_GETS_PAST"
#: How the line of the run's output that says what got past begins.
SAYS = "aura-what-got-past:"
#: Where Python lets a tool of hers watch from; the rest are for debuggers, coverage and profilers.
_SLOTS = (4, 3)


def pytest_invocation(*, file: Path, qualname: str, checked_at: Sequence[int], made_at: tuple[int, int]) -> tuple[list[str], dict[str, str]]:
    """The pytest arguments and environment that load this plugin, to watch the check at those lines of ``qualname``."""
    from core.runtime.her_writes import governed

    shim = Path(tempfile.mkdtemp(prefix="aura-gets-past-"))
    governed("write_text", shim / f"{PLUGIN}.py",
             "import importlib.util as _u\n"
             f"_s = _u.spec_from_file_location({PLUGIN!r}, {str(Path(__file__))!r})\n"
             "_m = _u.module_from_spec(_s)\n"
             "_s.loader.exec_module(_m)\n"
             "pytest_sessionstart, pytest_sessionfinish = _m.pytest_sessionstart, _m.pytest_sessionfinish\n"
             "pytest_terminal_summary = _m.pytest_terminal_summary\n", source="what_gets_past_a_check")
    spec = {"file": os.path.realpath(file), "qualname": qualname, "checked_at": sorted(checked_at), "made_at": list(made_at)}
    path = os.pathsep.join(p for p in (str(shim), os.environ.get("PYTHONPATH", "")) if p)
    return ["-p", PLUGIN], {SPEC: json.dumps(spec), "PYTHONPATH": path}


def what_got_past(output: str) -> str | None:
    """The test a call got past in, by a run's output; "" where none did, and None where that is not known: nothing was
    watched, or the run did not come to its end."""
    said = [line.partition(SAYS)[2] for line in output.splitlines() if line.startswith(SAYS)]
    try:
        return str(json.loads(said[-1])["past"]) if said else None
    except (KeyError, TypeError, ValueError):
        return None


class PastACheck:
    """Watches one function, and says when a call has got past its check."""

    def __init__(self, spec: dict[str, Any], past: Callable[[], None]) -> None:
        self.file, self.qualname, self.past = spec["file"], spec["qualname"], past
        self.checked_at = frozenset(spec["checked_at"])
        # Where a check and what it makes are on one line, its lines say only that it was reached. What it raises does
        # not come back, and that is how it is told.
        self.made_at = frozenset(range(spec["made_at"][0], spec["made_at"][1] + 1)) - self.checked_at
        self.tool: int | None = None
        #: The calls now running: whether each has reached the check, and whether it made the error.
        self._calls: dict[int, list[bool]] = {}
        self._same_file: dict[str, bool] = {}

    def begin(self) -> bool:
        """Watch; whether Python had somewhere to watch from."""
        monitoring = sys.monitoring
        self.tool = next((slot for slot in _SLOTS if monitoring.get_tool(slot) is None), None)
        if self.tool is None:
            return False
        monitoring.use_tool_id(self.tool, PLUGIN)
        events = monitoring.events
        for event, told in ((events.PY_START, self._starts), (events.LINE, self._runs), (events.PY_RETURN, self._comes_back)):
            monitoring.register_callback(self.tool, event, told)
        monitoring.set_events(self.tool, events.PY_START)
        return True

    def end(self) -> None:
        tool, self.tool = self.tool, None
        if tool is not None:
            sys.monitoring.set_events(tool, 0)
            sys.monitoring.free_tool_id(tool)

    def _is_it(self, code: Any) -> bool:
        if code.co_qualname != self.qualname:
            return False
        name = code.co_filename
        if name not in self._same_file:
            self._same_file[name] = os.path.realpath(name) == self.file
        return self._same_file[name]

    def _starts(self, code: Any, _offset: int) -> Any:
        if not self._is_it(code):
            return sys.monitoring.DISABLE
        events = sys.monitoring.events
        sys.monitoring.set_local_events(self.tool, code, events.LINE | events.PY_RETURN)
        # One that ended by raising leaves its place to the next call that is given it.
        self._calls[id(sys._getframe(1))] = [False, False]
        return None

    def _runs(self, _code: Any, line: int) -> Any:
        call = self._calls.get(id(sys._getframe(1)))
        if call is not None:
            call[0] = call[0] or line in self.checked_at
            call[1] = call[1] or line in self.made_at
        return None

    def _comes_back(self, _code: Any, _offset: int, _value: Any) -> Any:
        reached, made = self._calls.pop(id(sys._getframe(1)), (False, False))
        if reached and not made:
            self.past()
        return None


#: What is being watched, the first test a call got past in, and whether the run came to its end.
_NOW: dict[str, Any] = {}


def pytest_sessionstart(session: Any) -> None:
    given = os.environ.get(SPEC, "")
    if not given or session.config.option.collectonly:
        return
    _NOW.clear()

    def past() -> None:
        _NOW.setdefault("past", os.environ.get("PYTEST_CURRENT_TEST", "").partition(" ")[0] or "a fixture")

    watching = PastACheck(json.loads(given), past)
    if watching.begin():
        _NOW["watching"] = watching


def pytest_sessionfinish(session: Any, exitstatus: int) -> None:
    watching = _NOW.pop("watching", None)
    if watching is not None:
        watching.end()
        # They all ran, whether or not they passed. A run stopped part way, or one with tests it could not read, did not.
        _NOW["ended"] = int(exitstatus) in (0, 1, 5)


def pytest_terminal_summary(terminalreporter: Any) -> None:
    if _NOW.get("past") or _NOW.get("ended"):
        terminalreporter.write_line(SAYS + json.dumps({"past": _NOW.get("past", "")}))
