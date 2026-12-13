"""A program is started on macOS without a copy of the process that starts it
(core/runtime/programs_started_without_a_copy.py).

LIVE 13 December 2026 she started 87 programs a minute, each by copying her whole process first. Every page she wrote
afterwards had to be fetched again: up to 70% of the processor time of a look at a board was the system's.
"""
from __future__ import annotations

import asyncio
import mmap
import os
import resource
import subprocess
import sys

import pytest

import core.runtime.programs_started_without_a_copy as started

pytestmark = [pytest.mark.unit, pytest.mark.skipif(sys.platform != "darwin", reason="Linux starts programs so already")]

SAYS = "import os,sys; sys.stdout.write({0}); sys.stdout.flush()"


@pytest.fixture
def directly(monkeypatch):
    """Programs started directly, with a count of those that were and those that went the way they did before."""
    ways = {"directly": 0, "as before": 0}
    before = getattr(subprocess.Popen._execute_child, "__wrapped__", subprocess.Popen._execute_child)
    start = started._start

    def counted(*args, **kwargs):
        pid = start(*args, **kwargs)
        ways["directly"] += 1
        return pid

    def as_before(*args, **kwargs):
        ways["as before"] += 1
        return before(*args, **kwargs)

    monkeypatch.setattr(started, "_start", counted)
    monkeypatch.setattr(subprocess.Popen, "_execute_child", started.started_directly(as_before))
    return ways


def _python(says: str, **how) -> str:
    return subprocess.run([sys.executable, "-c", SAYS.format(says)], capture_output=True, text=True, check=True,
                          **how).stdout


def test_what_a_program_is_given_reaches_it(directly, tmp_path) -> None:
    assert _python("os.getcwd()", cwd=tmp_path) == os.path.realpath(tmp_path)
    assert _python("os.environ['HERS']", env={**os.environ, "HERS": "said"}) == "said"
    os.environ["HERS_TOO"] = "kept"
    try:
        assert _python("os.environ['HERS_TOO']") == "kept"
    finally:
        del os.environ["HERS_TOO"]
    assert _python("sys.stdin.read()[::-1]", input="abc") == "cba"
    assert subprocess.run("echo $0; echo two >&2", shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True).stdout == "/bin/sh\ntwo\n"
    assert subprocess.run(["sh", "-c", "exit 7"]).returncode == 7, "found where a shell would look for it"
    assert directly == {"directly": 6, "as before": 0}


def test_no_file_of_hers_is_open_in_it_but_those_it_is_given(directly, tmp_path) -> None:
    (tmp_path / "hers").write_text("read through")
    private, given = os.open(tmp_path / "hers", os.O_RDONLY), os.open(tmp_path / "hers", os.O_RDONLY)
    os.set_inheritable(private, True)
    open_there = f"str([f for f in ({private}, {given}) if not os.system('true <&%d 2>/dev/null' % f)])"
    try:
        assert _python(open_there) == "[]"
        assert _python(open_there, pass_fds=(given,)) == f"[{given}]"
        assert _python(f"os.read({given}, 99).decode()", pass_fds=(given,)) == "read through"
        assert _python(open_there, close_fds=False) == f"[{private}]"
    finally:
        os.close(private)
        os.close(given)
    assert directly["as before"] == 0


def test_it_has_a_session_or_a_group_of_its_own_where_asked(directly) -> None:
    who = "'%d %d %d' % (os.getpid(), os.getpgid(0), os.getsid(0))"
    pid, group, session = map(int, _python(who, start_new_session=True).split())
    assert pid == group == session
    pid, group, session = map(int, _python(who, process_group=0).split())
    assert pid == group and session == os.getsid(0)
    assert directly == {"directly": 2, "as before": 0}


def test_what_python_raises_is_still_raised(directly, tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no-such-program"):
        subprocess.run(["no-such-program"])
    with pytest.raises(FileNotFoundError, match="no-such-folder"):
        subprocess.run(["/usr/bin/true"], cwd=tmp_path / "no-such-folder")
    (tmp_path / "not-a-program").write_text("")
    with pytest.raises(PermissionError):
        subprocess.run([tmp_path / "not-a-program"])
    with pytest.raises(ValueError, match="null byte"):
        subprocess.run(["/usr/bin/true", "a\0b"])
    assert directly["directly"] == 0


def test_what_macos_cannot_be_asked_for_goes_the_way_it_went(directly) -> None:
    assert _python("oct(os.umask(0))", umask=0o27) == "0o27"
    assert _python("os.environ['SET_THERE']", preexec_fn=lambda: os.putenv("SET_THERE", "yes")) == "yes"
    assert directly == {"directly": 0, "as before": 2}


def test_a_program_started_from_her_event_loop_is_started_so_too(directly) -> None:
    async def run() -> bytes:
        child = await asyncio.create_subprocess_exec("/bin/echo", "heard", stdout=asyncio.subprocess.PIPE)
        return (await child.communicate())[0]

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        assert runner.run(run()) == b"heard\n"
    assert directly == {"directly": 1, "as before": 0}


def test_her_memory_is_not_fetched_again_once_a_program_is_started(directly) -> None:
    page, pages = resource.getpagesize(), 4096
    with mmap.mmap(-1, page * pages, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON) as hers:

        def waited_for() -> int:
            began = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
            for at in range(0, page * pages, page):
                hers[at] = 1
            return resource.getrusage(resource.RUSAGE_SELF).ru_minflt - began

        assert waited_for() >= pages, "written for the first time"
        subprocess.run(["/usr/bin/true"])
        assert waited_for() < pages / 8
        subprocess.run(["/usr/bin/true"], umask=0o22)
        assert waited_for() >= pages, "copied, as every program was started before"


def test_it_is_taken_up_once_and_left_alone_where_python_starts_programs_another_way(monkeypatch) -> None:
    before = getattr(subprocess.Popen._execute_child, "__wrapped__", subprocess.Popen._execute_child)
    monkeypatch.setattr(subprocess.Popen, "_execute_child", before)
    assert started.start_programs_without_a_copy() and started.start_programs_without_a_copy()
    assert subprocess.Popen._execute_child.__wrapped__ is before
    other = lambda self, args: None  # noqa: E731
    monkeypatch.setattr(subprocess.Popen, "_execute_child", other)
    assert not started.start_programs_without_a_copy() and subprocess.Popen._execute_child is other
