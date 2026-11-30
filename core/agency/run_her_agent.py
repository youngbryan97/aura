"""One run of an agent of hers, as macOS starts it: apart from her process, in its sandbox, for as long as she gave it.

``python -m core.agency.run_her_agent <name>``. What the program printed is kept in the agent's folder, under ``found``,
for her to read (core/agency/her_agents.py). A program that ends by printing a JSON object with ``"wake": true`` asks
for her; where she set the agent to wake her and she is closed, she is opened.

A run may hold as much as it likes until it and whatever it began hold more than is left for everything else, and is then
stopped (``holds_more_than_is_left``). It is a program nobody is watching, which may be running while she is closed, and
this Mac has been brought down before by programs that went on taking memory. That is the one thing it is stopped for
besides the time she gave it, and what it may reach is as it was. What it prints goes to a file as it is printed, and the
end of it is read. Until 29 November 2026 a run had no bound on its memory, and all it printed was held in memory first.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import IO, Any

__all__ = ["asks_for_her", "holds_more_than_is_left", "main", "she_is_running"]

#: What is kept of what a run printed: as much as she reads of something whole (core/conversation/history_reach.py).
def _kept_chars() -> int:
    from core.conversation.history_reach import A_SITTING_READ_WHOLE_CHARS

    return A_SITTING_READ_WHOLE_CHARS


def asks_for_her(printed: str) -> bool:
    """Whether a run's last line is a JSON object asking for her."""
    lines = [line for line in str(printed or "").splitlines() if line.strip()]
    try:
        last = json.loads(lines[-1]) if lines else None
    # not a failure: a last line that is not JSON asks for nothing.
    except ValueError:
        return False
    return isinstance(last, dict) and last.get("wake") is True


def she_is_running() -> bool:
    """Whether her runtime holds its instance lock and its process is there (core/utils/singleton.py)."""
    from core.runtime.resource_observation import get_resource_observer
    from core.utils.singleton import read_instance_lock_pid

    pid = read_instance_lock_pid("orchestrator")
    return pid is not None and get_resource_observer().process(pid) is not None


def _in_gigabytes(number: int) -> str:
    return f"{number / 1e9:.2f} GB"


def holds_more_than_is_left(pid: int, *, printed: int = 0) -> str:
    """Why a run is to be stopped for what it holds, or "" where it goes on: it, whatever it began and what it has printed
    come to more than the memory that is left for everything else. Where either cannot be read, it is stopped."""
    from core.runtime.process_footprint import darwin_phys_footprint_bytes
    from core.runtime.resource_observation import get_resource_observer

    observer = get_resource_observer()
    memory, tree = observer.memory(include_process_tree=False), observer.process_tree(pid)
    if not memory.available or not tree.available:
        return "what it held, or how much memory was left, could not be read"
    # The footprint counts what macOS has compressed, which what is resident leaves out.
    holds = printed + sum(max(one.rss_bytes, darwin_phys_footprint_bytes(one.pid)) for one in tree.processes)
    if holds <= memory.available_bytes:
        return ""
    return f"it held {_in_gigabytes(holds)}, and only {_in_gigabytes(memory.available_bytes)} of memory was left for everything else"


def _end_of(stream: IO[bytes], characters: int) -> str:
    """The end of what was printed to a file: at most that many characters, with no more read than they could take."""
    size = stream.seek(0, os.SEEK_END)
    stream.seek(max(0, size - 4 * characters))
    return stream.read().decode("utf-8", errors="replace")[-characters:]


def main(argv: list[str]) -> int:
    from core.agency.her_agents import FOUND, load
    from core.governance_context import local_internal_governed_scope
    from core.runtime.her_writes import governed
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    agent = load(argv[1]) if len(argv) > 1 else None
    if agent is None or agent.paused:
        return 0
    began = time.time()
    # One she keeps to itself runs isolated and in macOS's sandbox; any other reaches what the person's programs reach, her
    # own source among it.
    argv_of = (["sandbox-exec", "-f", str(agent.folder / "sandbox.sb"), sys.executable, "-I", "-B", agent.program] if agent.confined
               else [sys.executable, "-B", agent.program])
    env = ({"PATH": "/usr/bin:/bin", "HOME": str(agent.folder)} if agent.confined
           else {**os.environ, "PATH": os.environ.get("PATH", "") + ":/usr/local/bin:/opt/homebrew/bin"})
    run: dict[str, Any] = {"at": began, "agent": agent.name}
    with tempfile.TemporaryFile() as printed, tempfile.TemporaryFile() as complained:
        held: list[str] = []

        def stop_when(pid: int) -> str:
            why = holds_more_than_is_left(pid, printed=sum(os.fstat(one.fileno()).st_size for one in (printed, complained)))
            held[:] = [why] if why else []
            return why

        try:
            with local_internal_governed_scope("her_agents.run", domain="tool_execution", receipt_prefix="her-agent",
                                               constraints={"artifact": "aura.her_agent.v1", "operation": "run"}):
                done = get_subprocess_gateway().run(argv_of, cwd=str(agent.folder), timeout=float(agent.most_s or "inf"),
                                                    env={**env, "AURA_AGENT": agent.name}, capture_output=False, stdout=printed,
                                                    stderr=complained, text=False, stop_when=stop_when, source="her_agent_run",
                                                    accelerator_capability="none" if agent.confined else "auto")
            run.update(ok=done.returncode == 0, said=_end_of(printed, _kept_chars()), error=_end_of(complained, 2000),
                       code=done.returncode)
        except subprocess.TimeoutExpired:
            run.update(ok=False, said="", error=f"{held[0]}, and it was stopped" if held
                       else f"it ran for longer than the {agent.most_s} s it was given, and was stopped")
        except OSError as why:
            run.update(ok=False, said="", error=f"it could not be run: {why}")
    run["seconds"] = round(time.time() - began, 3)
    governed("write_text", agent.folder / FOUND / f"{int(began * 1000)}.json", json.dumps(run, ensure_ascii=False),
             source="her_agent_run")
    if agent.wakes and run.get("ok") and asks_for_her(run.get("said", "")) and not she_is_running():
        with local_internal_governed_scope("her_agents.wake", domain="tool_execution", receipt_prefix="her-agent",
                                           constraints={"artifact": "aura.her_agent.v1", "operation": "wake"}):
            get_subprocess_gateway().run(["open", "-a", "Aura"], timeout=30.0, source="her_agent_wake", accelerator_capability="none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
