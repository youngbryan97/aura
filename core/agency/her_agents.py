"""Programs she writes to do work for her outside her own running, and what they come back with.

Bryan, 28 November 2026: "could she write programs to accomplish tasks she designs? That way, she can assign smaller
programs to do things outside her event loop/outside of when she's running", and then: "the point is to write separate
programs to accomplish tasks for her so that its less computational/event load".

An agent of hers is a program she made (core/making, a tool tried by its cases) and what she set it to: what it is for,
when it runs (now, every so many seconds, at times of day, or when a file changes), how long one run may take if she
gives it a limit, whether she keeps it to its own folder, and whether what it finds may open her when she is closed.
macOS runs it, as a LaunchAgent of the person's own login, at background priority, so no run of it is carried by her
process, her event loop or her model, it gives way to her and to the person, and it runs whether or not she is running.
Each run is carried out by core/agency/run_her_agent.py. It reaches what the person's own programs reach: Bryan, that
day, "I dont mind them accessing whatever. She may want to run something deep or connect to one of my devices". One she
keeps to itself runs in macOS's sandbox, writing only in its own folder and reaching no network. What a run printed is
kept in its folder, and she reads it as something she found (core/agency/her_own_time.py).
"""
from __future__ import annotations

import json
import os
import plistlib
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["Agent", "agents_dir", "all_agents", "found_since", "load", "pause", "plist_of", "put_away", "run_now",
           "sandbox_of", "set_up", "slug_of"]

#: What macOS knows her agents by: the label of each is this and its name.
LABEL_PREFIX = "com.aura.agent."
#: Where what a run printed is kept, in the agent's folder.
FOUND = "found"
#: Where an agent she no longer wants is moved: beside the others, where it can be had back.
PUT_AWAY = "put_away"


@dataclass
class Agent:
    """A program of hers, and what she set it to."""

    name: str
    #: What she made it for, in her words.
    purpose: str
    #: The program it runs, made by her making engine.
    program: str
    #: When it runs: every so many seconds; at times of day, in launchd's own keys ({"Hour": 7, "Minute": 30}); or when one
    #: of these files changes. With none of them it runs only when she asks it to.
    every_s: int = 0
    at: list[dict[str, int]] = field(default_factory=list)
    watches: list[str] = field(default_factory=list)
    #: The longest one run may take, in seconds; 0 for as long as it takes. macOS never begins a run of an agent while one
    #: is going on.
    most_s: int = 0
    #: Whether she keeps it to itself: in macOS's sandbox, writing only in its own folder and reaching no network.
    confined: bool = False
    #: Whether a run that asks for her may open her when she is closed.
    wakes: bool = False
    made_at: float = field(default_factory=lambda: time.time())
    paused: bool = False

    @property
    def label(self) -> str:
        return LABEL_PREFIX + self.name

    @property
    def folder(self) -> Path:
        return agents_dir() / self.name


def agents_dir() -> Path:
    from core.runtime.state_ownership import state_root

    return state_root() / "data" / "agents"


def launch_agents_dir() -> Path:
    """Where the person's own login keeps what macOS runs for them."""
    return Path.home() / "Library" / "LaunchAgents"


def slug_of(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")[:60]
    if not slug:
        raise ValueError("an agent needs a name with a letter or a digit in it")
    return slug


def load(name: str) -> Agent | None:
    path = agents_dir() / slug_of(name) / "agent.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return Agent(**{key: data[key] for key in Agent.__dataclass_fields__ if key in data})


def all_agents() -> list[Agent]:
    root = agents_dir()
    found = []
    for kept in sorted(root.glob("*/agent.json")) if root.is_dir() else ():
        try:
            agent = load(kept.parent.name)
        # not a failure: a folder whose record cannot be read is not an agent of hers to list.
        except (OSError, ValueError, TypeError):
            continue
        if agent is not None:
            found.append(agent)
    return found


def sandbox_of(agent: Agent) -> str:
    """macOS's sandbox for a run of an agent she keeps to itself: it may read, write only in its own folder, and reach no
    network."""
    folder = str(agent.folder.resolve()).replace('"', "")
    return "\n".join(["(version 1)", "(allow default)", "(deny file-write*)",
                      f'(allow file-write* (subpath "{folder}") (literal "/dev/null") (literal "/dev/stdout")'
                      ' (literal "/dev/stderr") (literal "/dev/tty"))', "(deny network*)", "(allow network* (remote unix-socket))"]) + "\n"


def plist_of(agent: Agent, *, python: str | None = None, root: str | None = None) -> bytes:
    """What macOS is given to run the agent: her runner, for this agent, when she set it to run."""
    from core.runtime.state_ownership import state_root

    source = root or str(Path(__file__).resolve().parents[2])
    held: dict[str, Any] = {
        "Label": agent.label,
        "ProgramArguments": [python or sys.executable, "-B", "-m", "core.agency.run_her_agent", agent.name],
        "WorkingDirectory": source,
        "EnvironmentVariables": {"AURA_STATE_ROOT": str(state_root()), "PYTHONPATH": source, "PYTHONDONTWRITEBYTECODE": "1"},
        "ProcessType": "Background",
        "LowPriorityIO": True,
        "Nice": 10,
        "RunAtLoad": False,
        "StandardOutPath": str(agent.folder / "runner.log"),
        "StandardErrorPath": str(agent.folder / "runner.log"),
    }
    if agent.every_s:
        held["StartInterval"] = int(agent.every_s)
    if agent.at:
        held["StartCalendarInterval"] = [dict(when) for when in agent.at]
    if agent.watches:
        held["WatchPaths"] = [str(Path(path).expanduser()) for path in agent.watches]
    return plistlib.dumps(held)


def _launchctl(*argv: str) -> tuple[bool, str]:
    from core.governance_context import local_internal_governed_scope
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    with local_internal_governed_scope("her_agents.launchctl", domain="tool_execution", receipt_prefix="her-agent",
                                       constraints={"artifact": "aura.her_agent.v1", "operation": argv[0] if argv else ""}):
        done = get_subprocess_gateway().run(["launchctl", *argv], timeout=30.0, capture_output=True, source="her_agents",
                                            accelerator_capability="none")
    return done.returncode == 0, (str(done.stderr or "") + str(done.stdout or "")).strip()[:500]


def _where_it_is_loaded(agent: Agent) -> str:
    return f"gui/{os.getuid()}/{agent.label}"


def _checked(agent: Agent) -> Agent:
    program = Path(agent.program)
    if not program.is_file():
        raise ValueError(f"there is no program at {program}")
    if agent.most_s < 0 or agent.every_s < 0:
        raise ValueError("a time cannot be less than nothing")
    for when in agent.at:
        if not set(when) <= {"Minute", "Hour", "Day", "Weekday", "Month"} or not all(isinstance(v, int) for v in when.values()):
            raise ValueError(f"{when} is not a time of day launchd reads")
    return agent


def set_up(agent: Agent) -> Agent:
    """Keep the agent and give it to macOS to run. Blocks: call it off her event loop."""
    from core.runtime.her_writes import governed

    agent = _checked(Agent(**{**asdict(agent), "name": slug_of(agent.name), "paused": False}))
    governed("ensure_directory", agent.folder / FOUND, source="her_agents")
    governed("write_text", agent.folder / "agent.json", json.dumps(asdict(agent), indent=1, ensure_ascii=False), source="her_agents")
    governed("write_text", agent.folder / "sandbox.sb", sandbox_of(agent), source="her_agents")
    plist = launch_agents_dir() / f"{agent.label}.plist"
    governed("write_bytes", plist, plist_of(agent), source="her_agents")
    _launchctl("bootout", _where_it_is_loaded(agent))  # a former setting of it, if there is one
    ok, said = _launchctl("bootstrap", f"gui/{os.getuid()}", str(plist))
    if not ok:
        raise RuntimeError(f"macOS did not take {agent.name}: {said}")
    return agent


def run_now(name: str) -> bool:
    """Have macOS run the agent now, apart from her; whether it took it."""
    agent = load(name)
    if agent is None or agent.paused:
        return False
    return _launchctl("kickstart", _where_it_is_loaded(agent))[0]


def pause(name: str) -> Agent | None:
    """Take the agent from macOS; it is kept, and set up again by setting it up."""
    from core.runtime.her_writes import governed

    agent = load(name)
    if agent is None:
        return None
    _launchctl("bootout", _where_it_is_loaded(agent))
    plist = launch_agents_dir() / f"{agent.label}.plist"
    if plist.exists():
        governed("delete_file", plist, source="her_agents")
    agent.paused = True
    governed("write_text", agent.folder / "agent.json", json.dumps(asdict(agent), indent=1, ensure_ascii=False), source="her_agents")
    return agent


def put_away(name: str) -> str:
    """An agent she no longer wants, paused and moved beside the others, where it can be had back; where it went."""
    from core.runtime.her_writes import governed

    agent = pause(name)
    if agent is None:
        return ""
    to = agents_dir() / PUT_AWAY / f"{agent.name}-{int(time.time())}"
    governed("ensure_directory", to.parent, source="her_agents")
    governed("move_path", agent.folder, to, source="her_agents")
    return str(to)


def found_since(at: float) -> list[dict[str, Any]]:
    """What her agents' runs came back with after ``at``, the oldest first, each with the agent's name and purpose."""
    out = []
    for agent in all_agents():
        for kept in sorted((agent.folder / FOUND).glob("*.json")):
            try:
                run = json.loads(kept.read_text(encoding="utf-8"))
            # not a failure: a run's record being written as this reads is read the next time.
            except (OSError, ValueError):
                continue
            if float(run.get("at") or 0.0) > at:
                out.append({**run, "agent": agent.name, "purpose": agent.purpose, "where": str(kept)})
    return sorted(out, key=lambda run: float(run.get("at") or 0.0))
