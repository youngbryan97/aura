"""Her agents, as a skill of hers: programs she made, set to work for her apart from her own running (core/agency/her_agents.py).

Bryan, 28 November 2026: "the point is to write separate programs to accomplish tasks for her so that its less
computational/event load". A program she made with her making engine (a tool, in Python) is set to run when she says:
now, every so many minutes, at times of day, or when a file changes. macOS runs it apart from her; what it prints comes
back to her. It reaches whatever the person's own programs reach, unless she keeps it to itself.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

__all__ = ["HerAgentsInput", "HerAgentsSkill", "program_of", "times_of"]


class HerAgentsInput(BaseModel):
    action: Literal["list", "read", "set_up", "run", "pause", "put_away"] = Field(
        "list", description="list her agents; read what they came back with; set one up; run one now; pause one; put one away")
    name: str = Field("", description="The agent's name.")
    program: str = Field("", description="For set_up: the name of a program she made, a tool in Python, that the agent runs.")
    purpose: str = Field("", description="For set_up: what the agent is for, in her words.")
    every_minutes: int = Field(0, description="For set_up: run it every so many minutes; 0 for not on a clock.")
    at_times: str = Field("", description="For set_up: times of day to run it, as 07:30, 19:00.")
    watches: list[str] = Field(default_factory=list, description="For set_up: files or folders whose changing runs it.")
    most_seconds: int = Field(0, description="For set_up: the longest one run may take; 0 for as long as it takes.")
    confined: bool = Field(False, description="For set_up: keep it to itself, writing only in its own folder and reaching no network.")
    wakes: bool = Field(False, description="For set_up: whether a run that asks for her may open her when she is closed.")


def times_of(said: str) -> list[dict[str, int]]:
    """Times of day as launchd keeps them, from "07:30, 19:00"."""
    out = []
    for hour, minute in re.findall(r"\b(\d{1,2}):(\d{2})\b", str(said or "")):
        if int(hour) > 23 or int(minute) > 59:
            raise ValueError(f"{hour}:{minute} is not a time of day")
        out.append({"Hour": int(hour), "Minute": int(minute)})
    return out


def program_of(name: str) -> Path:
    """The file of a program she made that an agent can run: a tool, in Python."""
    from core.making.tools import languages
    from core.skills.what_she_made import _the_one, made_by_her

    one = _the_one(name, made_by_her())
    if one is None:
        raise ValueError(f"nothing she made is called {name!r}")
    folder, record = one
    design = record.get("design") or {}
    if design.get("kind") != "tool" or str(design.get("language") or "python").lower() != "python":
        raise ValueError(f"{record.get('title')} is not a program in Python that runs by itself; an agent runs one of those")
    path = folder / languages()["python"].file
    if not path.is_file():
        raise ValueError(f"{record.get('title')} has no {path.name} in {folder}")
    return path


class HerAgentsSkill(BaseSkill):
    result_schema = THE_SHARED_RESULT
    name = "her_agents"
    description = ("Programs she made, set to work for her apart from her own running: list them, read "
                   "what they came back with, set one up to run now, on a clock, at times of day or when a file changes, "
                   "run one now, pause one, or put one away.")
    input_model = HerAgentsInput
    effect_scope = "state_mutation"
    ACTION_EFFECT_SCOPES = {"list": "read_only", "read": "read_only", "set_up": "state_mutation", "run": "state_mutation",
                            "pause": "state_mutation", "put_away": "state_mutation"}
    timeout_seconds = 60.0

    async def execute(self, params: Any, context: dict[str, Any] | None = None) -> dict[str, Any]:
        from core.agency import her_agents
        from core.skills.her_draft import _params, _what_fits

        asked = _params(HerAgentsInput, params)
        try:
            if asked.action == "list":
                rows = [f"{a.name}: {a.purpose} ({'paused' if a.paused else self._when(a)}"
                        f"{f'; up to {a.most_s} s' if a.most_s else ''}{', kept to itself' if a.confined else ''}"
                        f"{', may wake her' if a.wakes else ''})"
                        for a in await asyncio.to_thread(her_agents.all_agents)]
                summary = f"she has {len(rows)} agent(s)"
                return {"ok": True, "agents": len(rows), "text": "\n".join(_what_fits(rows, {"ok": True, "summary": summary})),
                        "summary": summary}
            if asked.action == "read":
                runs = [run for run in await asyncio.to_thread(her_agents.found_since, 0.0)
                        if not asked.name or run["agent"] == her_agents.slug_of(asked.name)]
                rows = [f"{run['agent']} ({'ran' if run.get('ok') else 'failed'}, {run.get('seconds', 0)} s): "
                        f"{' '.join(str(run.get('said') or run.get('error') or '').split())}" for run in reversed(runs)]
                summary = f"{len(runs)} run(s) came back"
                return {"ok": True, "runs": len(runs), "text": "\n".join(_what_fits(rows, {"ok": True, "summary": summary})),
                        "summary": summary}
            if not asked.name.strip():
                return {"ok": False, "error": "which agent: no name was given"}
            if asked.action == "set_up":
                program = await asyncio.to_thread(program_of, asked.program or asked.name)
                agent = her_agents.Agent(asked.name, asked.purpose or asked.name, str(program), every_s=60 * asked.every_minutes,
                                         at=times_of(asked.at_times), watches=list(asked.watches), most_s=asked.most_seconds,
                                         confined=asked.confined, wakes=asked.wakes)
                agent = await asyncio.to_thread(her_agents.set_up, agent)
                return {"ok": True, "agent": agent.name, "summary": f"{agent.name} is set up and runs {self._when(agent)}"}
            if asked.action == "run":
                ran = await asyncio.to_thread(her_agents.run_now, asked.name)
                return {"ok": ran, "summary": f"{asked.name} was started apart from her" if ran else f"{asked.name} could not be started"}
            if asked.action == "pause":
                agent = await asyncio.to_thread(her_agents.pause, asked.name)
                return {"ok": agent is not None, "summary": f"{asked.name} is paused" if agent else f"she has no agent called {asked.name}"}
            where = await asyncio.to_thread(her_agents.put_away, asked.name)
            return {"ok": bool(where), "summary": f"{asked.name} is put away at {where}" if where else f"she has no agent called {asked.name}"}
        except (ValueError, RuntimeError, OSError) as why:
            return {"ok": False, "error": str(why)}

    @staticmethod
    def _when(agent: Any) -> str:
        parts = ([f"every {agent.every_s // 60} min"] if agent.every_s else []) + (
            [", ".join(f"{t.get('Hour', 0):02d}:{t.get('Minute', 0):02d}" for t in agent.at)] if agent.at else []) + (
            [f"when {', '.join(agent.watches)} changes"] if agent.watches else [])
        return "; ".join(parts) or "when she runs it"
