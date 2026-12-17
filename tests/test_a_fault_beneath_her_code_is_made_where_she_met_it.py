"""A fault raised beneath her code is made again where her code met it (Master Todo F15).

Seven of her goals to mend her own code stood stalled on "its test did not raise what she raised" because the fault came
of what the world was then, and her test made the same call into the world as it is now. Four of the seven named the call
her code made into what raised: a compiled model that failed inside (twice), a closed worker process and a closed
browser. Where her record keeps that call, the test now has it raise once what it raised then, and what her own code does
with it is what is tested. Measured on her 32 heard faults on 17 December, it made one more again than before, the
browser; with what their calls were given, her code no longer reaches the call in the other four, and their tests now say
so. Every module here is made up.
"""
from __future__ import annotations

import asyncio
import sys
import textwrap

import pytest

from core.runtime import a_call_that_failed
from core.runtime.exception_evidence import exception_evidence
from core.self_modification import faults_she_can_reproduce as faults

pytestmark = pytest.mark.unit

_ERRORS = textwrap.dedent('''
    from pathlib import Path
    from types import SimpleNamespace

    from core.runtime.exception_evidence import exception_evidence


    class _Record:
        def __init__(self, error, raised_in, file, line):
            causes, codes = exception_evidence(error)
            self.error_type = type(error).__qualname__
            self.exception_class = f"{type(error).__module__}.{type(error).__qualname__}"
            self.raised_in = raised_in
            self.failed_call = SimpleNamespace(file=file, line=line, causes=causes, codes=codes)


    class _Tracker:
        def __init__(self):
            self.records = []

        def recent(self, *, limit=20):
            return self.records[-limit:]


    _TRACKER = _Tracker()


    def get_degradation_tracker():
        return _TRACKER


    def record_degradation(subsystem, error, **_):
        tb = error.__traceback__
        root = Path(__file__).resolve().parents[2]
        hers = None
        while tb is not None:
            path = Path(tb.tb_frame.f_code.co_filename).resolve()
            if path.is_relative_to(root) and path.relative_to(root).parts[0] == "planted_pkg":
                hers = tb
            tb = tb.tb_next
        frame = hers.tb_frame
        file = Path(frame.f_code.co_filename).resolve().relative_to(root).as_posix()
        _TRACKER.records.append(_Record(error, (frame.f_globals["__name__"], frame.f_code.co_qualname),
                                       file, hers.tb_lineno))
''')
#: What stands for a library: it works now, as the world does when the test is run.
_OUTSIDE = textwrap.dedent('''
    def measure(name):
        return _inner(name)


    def _inner(name):
        return len(name)


    def close(name):
        return None


    async def measure_later(name):
        return len(name)
''')
_PLANTED = textwrap.dedent('''
    import asyncio
    import contextlib
    import sys
    from pathlib import Path

    from core.runtime.errors import record_degradation

    # Where her libraries are: under site-packages, which is not hers.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".venv" / "lib" / "site-packages"))
    from outside_lib import thing  # noqa: E402


    def read_it(name):
        try:
            return thing.measure(name)
        except RuntimeError as exc:
            record_degradation("planted", exc)
            return None


    def read_it_bare(name):
        return thing.measure(name) + 1


    def read_nothing(name):
        return len(name)


    async def read_it_in_a_task(name):
        return await asyncio.wait_for(thing.measure_later(name), 5)


    async def _measured(name):
        return thing.measure(name)


    async def read_it_through_another(name):
        return await _measured(name)


    @contextlib.contextmanager
    def held(text):
        yield int(text)


    @contextlib.asynccontextmanager
    async def held_later(text):
        yield int(text)


    @contextlib.asynccontextmanager
    async def a_session(name):
        try:
            yield name
        finally:
            try:
                thing.close(name)
            except RuntimeError as exc:
                record_degradation("planted", exc)
''')


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    (tree / "planted_pkg").mkdir(parents=True)
    (tree / "planted_pkg" / "__init__.py").write_text("")
    (tree / "planted_pkg" / "planted.py").write_text(_PLANTED)
    library = tree / ".venv" / "lib" / "site-packages" / "outside_lib"
    library.mkdir(parents=True)
    (library / "__init__.py").write_text("")
    (library / "thing.py").write_text(_OUTSIDE)
    (tree / "core" / "runtime").mkdir(parents=True)
    for name in ("core/__init__.py", "core/runtime/__init__.py"):
        (tree / name).write_text("")
    (tree / "core" / "runtime" / "errors.py").write_text(_ERRORS)
    (tree / "core" / "runtime" / "exception_evidence.py").write_text(
        (a_call_that_failed._ROOT / "core" / "runtime" / "exception_evidence.py").read_text())
    monkeypatch.setattr(a_call_that_failed, "_ROOT", tree.resolve())
    monkeypatch.syspath_prepend(str(tree))
    monkeypatch.setattr(faults, "where_heard_faults_are_kept", lambda: tmp_path / "state" / "heard.json")
    faults.forget_for_test()
    # Another test's planted module of the same name may already be imported in this process.
    planted = ("planted_pkg.planted", "planted_pkg", "outside_lib.thing", "outside_lib")
    for name in planted:
        sys.modules.pop(name, None)
    yield tree
    for name in planted:
        sys.modules.pop(name, None)
    faults.forget_for_test()


def _heard(tree, function, *, below=True, error="builtins.RuntimeError", causes=(), codes=()):
    outside = tree / ".venv" / "lib" / "site-packages" / "outside_lib" / "thing.py"
    call = a_call_that_failed.FailedCall(
        module="planted_pkg.planted", qualname=function, file="planted_pkg/planted.py", line=8, error_type=error,
        error_message="the model failed inside", keywords=(("name", "'abc'"),),
        below=(f"{outside}:3 measure", f"{outside}:7 _inner") if below else (), causes=causes, codes=codes)
    return faults.HeardFault(call, "planted", 0.0, 0.0)


def test_where_it_met_the_world_is_the_call_into_what_raised_by_the_end_of_its_path():
    call = a_call_that_failed.FailedCall(
        module="m", qualname="f", file="m.py", line=1, error_type="builtins.RuntimeError", error_message="",
        below=("/opt/python/lib/python3.12/site-packages/torch/utils/_contextlib.py:124 "
               "context_decorator.<locals>.decorate_context", "/x/y.py:9 inner"))
    assert faults.where_it_met_the_world(call) == (("utils", "_contextlib.py"), "context_decorator.<locals>.decorate_context")
    assert faults.where_it_met_the_world(a_call_that_failed.FailedCall(
        module="m", qualname="f", file="m.py", line=1, error_type="builtins.ValueError", error_message="")) is None


@pytest.mark.parametrize("function", ["read_it", "read_it_bare"])
def test_a_fault_raised_beneath_her_code_is_made_again_where_her_code_met_it(workspace, function):
    """Recorded where it was caught, or raised out of the call: either way the call into the library raises it again."""
    reproduced = asyncio.run(faults.reproduce(_heard(workspace, function), workspace))
    assert reproduced.reproduced, reproduced.output
    # Without the frames below hers, the call meets the library as it is now, which works.
    assert not asyncio.run(faults.reproduce(_heard(workspace, function, below=False), workspace)).reproduced


def test_a_call_her_code_makes_from_a_task_of_its_own_is_made_to_raise(workspace):
    """Her mend of 15 December (79d7fccca) closes her browser in a task with a time limit; the call is in no frame
    beneath hers."""
    outside = workspace / ".venv" / "lib" / "site-packages" / "outside_lib" / "thing.py"
    call = a_call_that_failed.FailedCall(
        module="planted_pkg.planted", qualname="read_it_in_a_task", file="planted_pkg/planted.py", line=30,
        error_type="builtins.RuntimeError", error_message="the model failed inside", keywords=(("name", "'abc'"),),
        below=(f"{outside}:15 measure_later",))
    reproduced = asyncio.run(faults.reproduce(faults.HeardFault(call, "planted", 0.0, 0.0), workspace))
    assert reproduced.reproduced, reproduced.output


def test_what_it_let_out_is_hers_though_it_now_passes_through_another_function_of_hers(workspace):
    """Heard where her function called the library itself; since then a function of hers stands between them, as
    close_trial_resource came to stand between building._a_browser and Browser.close on 15 December (79d7fccca)."""
    reproduced = asyncio.run(faults.reproduce(_heard(workspace, "read_it_through_another"), workspace))
    assert reproduced.reproduced and "it let out what was raised where it met the world" in reproduced.output
    assert reproduced.raised_line is not None


def test_it_is_raised_once_so_a_mend_that_tries_again_passes(workspace):
    caught = '''    except RuntimeError as exc:
        record_degradation("planted", exc)
        return None
'''
    assert _PLANTED.count(caught) == 1
    (workspace / "planted_pkg" / "planted.py").write_text(
        _PLANTED.replace(caught, "    except RuntimeError:\n        return thing.measure(name)\n"))
    assert not asyncio.run(faults.reproduce(_heard(workspace, "read_it"), workspace)).reproduced


def test_a_call_that_no_longer_goes_into_what_raised_is_not_made_to_and_says_so(workspace):
    made = asyncio.run(faults.reproduce(_heard(workspace, "read_nothing"), workspace))
    assert not made.reproduced and "her code never reached measure, where it met the world" in made.output, made.output


@pytest.mark.parametrize("function", ["held", "held_later"])
def test_a_function_a_context_manager_wraps_is_run_though_her_record_kept_no_iteration(workspace, function):
    """LIVE 17 December 2026: the test of building._a_browser got its manager back, ran none of it, and passed."""
    call = a_call_that_failed.FailedCall(module="planted_pkg.planted", qualname=function, file="planted_pkg/planted.py",
                                         line=30, error_type="builtins.ValueError", error_message="invalid literal",
                                         keywords=(("text", "'many'"),))
    assert call.iteration is None
    heard = faults.HeardFault(call, "planted", 0.0, 0.0)
    assert asyncio.run(faults.reproduce(heard, workspace)).reproduced
    (workspace / "planted_pkg" / "planted.py").write_text(_PLANTED.replace("yield int(text)", "yield text"))
    assert not asyncio.run(faults.reproduce(heard, workspace)).reproduced, "mended, it is run and passes"


def test_a_close_that_failed_as_a_session_ended_is_made_again_as_it_ends(workspace):
    outside = workspace / ".venv" / "lib" / "site-packages" / "outside_lib" / "thing.py"
    call = a_call_that_failed.FailedCall(
        module="planted_pkg.planted", qualname="a_session", file="planted_pkg/planted.py", line=40,
        error_type="builtins.RuntimeError", error_message="Connection closed while reading from the driver",
        keywords=(("name", "'abc'"),), below=(f"{outside}:14 close",))
    reproduced = asyncio.run(faults.reproduce(faults.HeardFault(call, "planted", 0.0, 0.0), workspace))
    assert reproduced.reproduced and "it recorded RuntimeError again" in reproduced.output, reproduced.output


def test_what_it_was_raised_from_and_its_codes_are_raised_with_it(workspace):
    causes, codes = ("builtins.OSError",), (("sqlite_errorname", "SQLITE_IOERR"), ("sqlite_errorcode", "10"))
    heard = _heard(workspace, "read_it_bare", causes=causes, codes=codes)
    assert asyncio.run(faults.reproduce(heard, workspace)).reproduced
    other = _heard(workspace, "read_it_bare", causes=("builtins.ValueError",), codes=codes)
    source = faults.test_source(other, played_back=True)
    assert "CAUSES = ('builtins.ValueError',)" in source and "CODES = (('sqlite_errorname', 'SQLITE_IOERR')" in source


def test_an_error_that_takes_more_than_words_to_make_is_made_with_its_words(workspace):
    heard = _heard(workspace, "read_it_bare", error="builtins.UnicodeDecodeError")
    namespace: dict = {}
    exec(compile(faults.test_source(heard, played_back=True), "written.py", "exec"), namespace)  # noqa: S102 - the test it writes
    made = namespace["_as_it_was_raised"]()
    assert type(made) is UnicodeDecodeError and made.args == ("the model failed inside",)
    assert namespace["MET_AT"] == ((".venv", "lib", "site-packages", "outside_lib", "thing.py")[-2:], "measure")
    assert exception_evidence(made) == ((), ())


def test_a_database_another_connection_held_is_still_held_and_not_played_back(workspace):
    heard = _heard(workspace, "read_it_bare", codes=(("sqlite_errorcode", "5"),))
    source = faults.test_source(heard, played_back=True)
    assert "_held_by_another" in source and "_raised_where_she_met_it" not in source


def test_where_the_plain_call_raises_it_the_plain_test_is_kept(workspace):
    """A library that raised because of what her code gave it raises again when given it: that is the test kept, so a
    mend may change what it is given and not only catch what it raises."""
    (workspace / ".venv" / "lib" / "site-packages" / "outside_lib" / "thing.py").write_text(
        _OUTSIDE.replace("return len(name)", "raise RuntimeError('the model failed inside')"))
    heard = _heard(workspace, "read_it_bare")
    reproduced = asyncio.run(faults.reproduce(heard, workspace))
    assert reproduced.reproduced
    written = (workspace / reproduced.test).read_text()
    assert "_raised_where_she_met_it" not in written
