"""Programs she writes to work for her apart from her own running: kept, given to macOS, run in its sandbox, read back.

Bryan, 28 November 2026: "the point is to write separate programs to accomplish tasks for her so that its less
computational/event load". No test here gives macOS anything: launchctl is stood in for, and a run is started the way
macOS starts it, by the runner, in macOS's own sandbox.
"""
from __future__ import annotations

import dataclasses
import json
import plistlib
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.agency import her_agents, run_her_agent
from core.agency.her_agents import Agent
from core.runtime import resource_observation

OF_THIS_MACHINE = resource_observation.HostResourceObserver()

needs_the_sandbox = pytest.mark.skipif(shutil.which("sandbox-exec") is None, reason="macOS's sandbox is not on this machine")


@pytest.fixture
def hers(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path / "state"))
    from core.runtime import state_ownership

    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path / "state")
    monkeypatch.setattr(her_agents, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    asked: list[tuple[str, ...]] = []

    def launchctl(*argv):
        asked.append(argv)
        return True, ""

    monkeypatch.setattr(her_agents, "_launchctl", launchctl)
    # A run here is a real program, which what stands in for the machine in other tests cannot see.
    monkeypatch.setattr(resource_observation, "get_resource_observer", lambda: OF_THIS_MACHINE)
    return tmp_path, asked


def _program(tmp_path: Path, body: str) -> str:
    path = tmp_path / "made" / "main.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_an_agent_is_kept_and_given_to_macos_to_run_when_she_set_it(hers):
    tmp_path, asked = hers
    agent = her_agents.set_up(Agent("Count the notes!", "count my notes each morning", _program(tmp_path, "print(1)"),
                                    at=[{"Hour": 7, "Minute": 30}], most_s=30))
    assert agent.name == "count-the-notes" and agent.label == "com.aura.agent.count-the-notes"
    assert her_agents.load("count-the-notes").purpose == "count my notes each morning"
    plist = plistlib.loads((tmp_path / "LaunchAgents" / "com.aura.agent.count-the-notes.plist").read_bytes())
    assert plist["ProgramArguments"][-3:] == ["-m", "core.agency.run_her_agent", "count-the-notes"]
    assert plist["StartCalendarInterval"] == [{"Hour": 7, "Minute": 30}] and plist["ProcessType"] == "Background"
    assert plist["EnvironmentVariables"]["AURA_STATE_ROOT"] == str(tmp_path / "state")
    assert asked[-1][0] == "bootstrap" and asked[-1][-1].endswith("com.aura.agent.count-the-notes.plist")
    assert "(deny network*)" in (agent.folder / "sandbox.sb").read_text(), "kept for when she keeps one to itself"


@pytest.mark.parametrize(("over", "why"), [
    ({"program": "/nowhere/main.py"}, "there is no program"),
    ({"every_s": -10}, "less than nothing"),
    ({"at": [{"Hour": "seven"}]}, "is not a time of day"),
])
def test_an_agent_that_cannot_run_as_set_is_not_given_to_macos(hers, over, why):
    tmp_path, asked = hers
    with pytest.raises(ValueError, match=why):
        her_agents.set_up(Agent(**{"name": "x", "purpose": "p", "program": _program(tmp_path, "print(1)"), **over}))
    assert asked == []


def test_paused_it_is_taken_from_macos_and_put_away_it_is_kept_where_it_can_be_had_back(hers):
    tmp_path, asked = hers
    her_agents.set_up(Agent("tide", "the tide", _program(tmp_path, "print(1)"), every_s=3600))
    assert her_agents.pause("tide").paused and asked[-1][0] == "bootout"
    assert not (tmp_path / "LaunchAgents" / "com.aura.agent.tide.plist").exists()
    assert her_agents.run_now("tide") is False, "a paused agent is not run"
    where = her_agents.put_away("tide")
    assert Path(where, "agent.json").is_file() and her_agents.load("tide") is None


@needs_the_sandbox
def test_a_run_she_keeps_to_itself_writes_nowhere_but_its_own_folder_and_reaches_no_network(hers):
    tmp_path, _asked = hers
    outside = tmp_path / "outside.txt"
    body = (f"from pathlib import Path\nPath('kept.txt').write_text('mine')\n"
            f"try:\n    Path({str(outside)!r}).write_text('no')\nexcept OSError:\n    print('refused outside')\n"
            "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 80), timeout=2)\nexcept OSError:\n    print('no network')\n"
            "print('{\"tides\": 2}')\n")
    agent = her_agents.set_up(Agent("tide", "the tide", _program(tmp_path, body), every_s=3600, most_s=60, confined=True))
    assert run_her_agent.main(["run_her_agent", "tide"]) == 0
    (run,) = her_agents.found_since(0.0)
    assert run["ok"] and run["agent"] == "tide" and run["purpose"] == "the tide"
    assert run["said"].splitlines() == ["refused outside", "no network", '{"tides": 2}']
    assert (agent.folder / "kept.txt").read_text() == "mine" and not outside.exists()
    assert her_agents.found_since(run["at"]) == []


@needs_the_sandbox
def test_a_run_that_overruns_its_time_is_stopped_and_says_so(hers):
    tmp_path, _asked = hers
    her_agents.set_up(Agent("slow", "slow", _program(tmp_path, "import time\ntime.sleep(30)\n"), most_s=1))
    run_her_agent.main(["run_her_agent", "slow"])
    (run,) = her_agents.found_since(0.0)
    assert not run["ok"] and "longer than the 1 s it was given" in run["error"]


# ── what a run may hold ─────────────────────────────────────────────────────
# Each of these says only this much is left, so what runs away is stopped while it holds next to nothing of this machine.
LEFT = 60_000_000


@pytest.fixture
def little_is_left(hers, monkeypatch):
    said = {"available_bytes": LEFT}
    little = SimpleNamespace(memory=lambda **how: dataclasses.replace(OF_THIS_MACHINE.memory(**how), **said),
                             process_tree=OF_THIS_MACHINE.process_tree, process=OF_THIS_MACHINE.process)
    monkeypatch.setattr(resource_observation, "get_resource_observer", lambda: little)
    return said


def _ran(tmp_path: Path, name: str, body: str) -> dict:
    her_agents.set_up(Agent(name, name, _program(tmp_path, body), most_s=20))
    began = time.monotonic()
    run_her_agent.main(["run_her_agent", name])
    assert time.monotonic() - began < 15.0, "it was not stopped, and ended by itself"
    (run,) = her_agents.found_since(0.0)
    return run


@pytest.mark.parametrize(("name", "body"), [
    ("grows", "import time\nheld = []\nfor _ in range(20):\n    held.append(bytearray(b'x') * 10_000_000)\n    time.sleep(0.1)\ntime.sleep(18)\n"),
    ("prints on and on", "import time\nwhile True:\n    print('x' * 1_000_000)\n    time.sleep(0.01)\n"),
])
def test_a_run_that_holds_more_than_is_left_is_stopped_and_says_so(hers, little_is_left, name, body):
    run = _ran(hers[0], name.replace(" ", "-"), body)
    assert not run["ok"] and "it held" in run["error"] and "only 0.06 GB of memory was left" in run["error"] and "stopped" in run["error"]


def _ends_within(seconds: float, pid: int) -> bool:
    import psutil

    by = time.monotonic() + seconds
    while time.monotonic() < by:
        if not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("over", ["what it holds", "its time"])
def test_everything_a_run_began_is_stopped_with_it(hers, little_is_left, over):
    """Each in a session of its own, which macOS leaves going when what began it ends."""
    grows = over == "what it holds"
    if not grows:
        little_is_left.clear()
    last = f"import time; held = bytearray(b'x') * {150_000_000 if grows else 1}; time.sleep(15)"
    middle = (f"import subprocess, sys, pathlib; p = subprocess.Popen([sys.executable, '-c', {last!r}], start_new_session=True); "
              "pathlib.Path('last').write_text(str(p.pid)); p.wait()")
    body = (f"import os, subprocess, sys, pathlib\npathlib.Path('first').write_text(str(os.getpid()))\n"
            f"p = subprocess.Popen([sys.executable, '-c', {middle!r}], start_new_session=True)\n"
            "pathlib.Path('middle').write_text(str(p.pid))\np.wait()\n")
    agent = her_agents.set_up(Agent("begins", "begins", _program(hers[0], body), most_s=20 if grows else 2))
    run_her_agent.main(["run_her_agent", "begins"])
    (run,) = her_agents.found_since(0.0)
    assert ("it held" if grows else "longer than the 2 s it was given") in run["error"]
    for which in ("first", "middle", "last"):
        assert _ends_within(3.0, int((agent.folder / which).read_text())), f"the {which} was left going"


def test_a_run_that_holds_little_goes_on_however_little_is_left(hers, little_is_left):
    run = _ran(hers[0], "small", "import time\ntime.sleep(1)\nprint('done')\n")
    assert run["ok"] and run["said"] == "done\n" and run["error"] == ""


def test_a_run_whose_memory_cannot_be_read_is_stopped(hers, little_is_left):
    little_is_left["available"] = False
    run = _ran(hers[0], "unread", "import time\ntime.sleep(18)\n")
    assert not run["ok"] and "could not be read, and it was stopped" in run["error"]


def test_what_is_kept_of_what_it_printed_is_the_end_of_it(hers, monkeypatch):
    monkeypatch.setattr(run_her_agent, "_kept_chars", lambda: 5)
    run = _ran(hers[0], "ends", "import sys\nsys.stdout.buffer.write(('a' * 5000 + 'é€𝔸zy').encode())\nprint('no', file=sys.stderr)\nsys.exit(3)\n")
    assert (run["ok"], run["said"], run["error"], run["code"]) == (False, "é€𝔸zy", "no\n", 3)


def test_one_that_ended_while_it_was_measured_is_not_stopped():
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    def slowly(pid: int) -> str:
        time.sleep(1.5)
        return "it held too much"

    done = get_subprocess_gateway().run([sys.executable, "-c", "import time; time.sleep(0.6); print('done')"], timeout=30.0, read_only=True,
                                        source="test.ended_while_measured", accelerator_capability="none", stop_when=slowly)
    assert done.returncode == 0 and done.stdout == "done\n"


def test_a_run_asks_for_her_only_by_its_last_line(monkeypatch):
    assert run_her_agent.asks_for_her('working\n{"wake": true}\n')
    assert not run_her_agent.asks_for_her('{"wake": true}\nthen more')
    assert not run_her_agent.asks_for_her('{"wake": "yes"}')
    assert not run_her_agent.asks_for_her("")


def test_what_her_agents_found_comes_back_in_order(hers):
    tmp_path, _asked = hers
    agent = her_agents.set_up(Agent("a", "first", _program(tmp_path, "print(1)"), every_s=3600))
    for at, said in ((20.0, "later"), (10.0, "earlier")):
        (agent.folder / "found" / f"{int(at * 1000)}.json").write_text(json.dumps({"at": at, "ok": True, "said": said}))
    assert [run["said"] for run in her_agents.found_since(0.0)] == ["earlier", "later"]
    assert [run["said"] for run in her_agents.found_since(10.0)] == ["later"]


def test_on_her_own_time_what_her_agents_came_back_with_is_something_she_found(hers, tmp_path):
    from core.agency.her_own_time import HerOwnTime
    from core.agency.what_she_does_next import WhatSheDoesNext

    root, _asked = hers
    agent = her_agents.set_up(Agent("tide", "the tide tables", _program(root, "print(1)"), every_s=3600))
    (agent.folder / "found" / "1000.json").write_text(json.dumps({"at": 1.0, "ok": True, "said": "two tides today"}))
    (agent.folder / "found" / "2000.json").write_text(json.dumps({"at": 2.0, "ok": False, "error": "no table"}))
    hers_time = HerOwnTime(WhatSheDoesNext(tmp_path / "c.json", seed=1), path=tmp_path / "own.json")
    assert hers_time.reads_what_her_agents_found() == 2
    assert [f["what"] for f in hers_time.found] == ["the tide tables: two tides today", "the tide tables: it failed: no table"]
    assert hers_time.found[0]["about"] == "what her agent tide came back with"
    assert hers_time.reads_what_her_agents_found() == 0, "each run is read once"


def test_her_agents_skill_sets_one_up_from_a_program_she_made(hers, monkeypatch):
    import asyncio

    from core.skills import her_agents as skill
    from core.skills.her_agents import HerAgentsSkill, times_of

    root, asked = hers
    made = Path(_program(root, "print('hi')"))
    monkeypatch.setattr(skill, "program_of", lambda name: made)
    got = asyncio.run(HerAgentsSkill().execute({"action": "set_up", "name": "greeter", "program": "greeter",
                                                "purpose": "say hi", "at_times": "07:30, 19:05"}, {}))
    assert got["ok"] and "07:30, 19:05" in got["summary"]
    assert asked[-1][0] == "bootstrap"
    listed = asyncio.run(HerAgentsSkill().execute({"action": "list"}, {}))
    assert "greeter: say hi" in listed["text"]
    assert times_of("at 7:05 and 23:59") == [{"Hour": 7, "Minute": 5}, {"Hour": 23, "Minute": 59}]
    with pytest.raises(ValueError):
        times_of("25:00")
    assert asyncio.run(HerAgentsSkill().execute({"action": "pause", "name": "greeter"}, {}))["ok"]


def test_an_agent_reaches_what_his_own_programs_reach_unless_she_keeps_it_to_itself(hers):
    """Bryan, 28 November 2026: "I dont mind them accessing whatever. She may want to run something deep or connect to one
    of my devices"."""
    tmp_path, _asked = hers
    outside = tmp_path / "outside.txt"
    her_agents.set_up(Agent("free", "free", _program(tmp_path, f"open({str(outside)!r}, 'w').write('reached')\nprint('ok')\n")))
    run_her_agent.main(["run_her_agent", "free"])
    (run,) = her_agents.found_since(0.0)
    assert run["ok"] and outside.read_text() == "reached"
    assert her_agents.load("free").most_s == 0, "as long as it takes, unless she gives it a limit"
