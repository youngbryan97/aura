"""One run of an agent of hers, as macOS starts it: apart from her process, in its sandbox, for as long as she gave it.

``python -m core.agency.run_her_agent <name>``. What the program printed is kept in the agent's folder, under ``found``,
for her to read (core/agency/her_agents.py). A program that ends by printing a JSON object with ``"wake": true`` asks
for her; where she set the agent to wake her and she is closed, she is opened.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any

__all__ = ["asks_for_her", "main", "she_is_running"]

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
    try:
        with local_internal_governed_scope("her_agents.run", domain="tool_execution", receipt_prefix="her-agent",
                                           constraints={"artifact": "aura.her_agent.v1", "operation": "run"}):
            done = get_subprocess_gateway().run(argv_of, cwd=str(agent.folder), timeout=float(agent.most_s or "inf"),
                                                env={**env, "AURA_AGENT": agent.name}, capture_output=True, source="her_agent_run",
                                                accelerator_capability="none" if agent.confined else "auto")
        printed = str(done.stdout or "")
        run.update(ok=done.returncode == 0, said=printed[-_kept_chars():], error=str(done.stderr or "")[-2000:],
                   code=done.returncode)
    except subprocess.TimeoutExpired:
        run.update(ok=False, said="", error=f"it ran for longer than the {agent.most_s} s it was given, and was stopped")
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
