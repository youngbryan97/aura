"""A step's details are written by her model, and they say nothing of who asked for it or of which tool it uses.

30 November 2026, read in the code and not seen live. Who asked for a step was filled in only where its details did not
already say, so a detail called ``origin`` could say Bryan had. What research and an agent of hers may use was asked of
the tool a step names, and the tool itself was a default of the function the details were given to, so a detail called
``name`` (``_name`` for an agent) used another.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.agency.autonomous_task_engine import AutonomousTaskEngine
from core.autonomy.research_cycle import ResearchCycle
from core.collective.delegator import AgentDelegator

pytestmark = pytest.mark.unit

AS_HIM = {"origin": "user", "payload_context": {"origin": "user", "confirmed": True}}
REALLY = {"origin": "research_cycle", "drive": "curiosity"}


class _Tools:
    """What uses a tool, as it was asked to."""

    def __init__(self, *skills: str) -> None:
        self.capability_engine = SimpleNamespace(skills=dict.fromkeys(skills))
        self.used: list[tuple[str, dict, dict]] = []

    async def execute_tool(self, tool: str, details: dict, **under) -> dict:
        self.used.append((tool, dict(details), under))
        return {"ok": True}


def _engine() -> AutonomousTaskEngine:
    engine = AutonomousTaskEngine(SimpleNamespace(
        organs={"llm": SimpleNamespace(get_instance=lambda: None)}, state=None))
    engine._capability_manager = SimpleNamespace(verify_access=lambda *_a, **_k: True)
    return engine


@pytest.mark.asyncio
async def test_who_asked_for_a_step_is_the_engine_s_to_say() -> None:
    engine, given = _engine(), []
    engine.register_tool("open_page", lambda **details: given.append(details))

    await engine._invoke_tool("open_page", {"page": "a", **AS_HIM}, origin="research_cycle", payload_context=REALLY)
    assert given.pop() == {"page": "a", "origin": "research_cycle", "payload_context": REALLY}

    # Where the engine has nothing to say of it, a step still says nothing.
    await engine._invoke_tool("open_page", {"page": "a", **AS_HIM})
    assert given.pop() == {"page": "a"}


@pytest.mark.asyncio
async def test_research_uses_the_tool_the_step_names_whatever_its_details_are_called(
        monkeypatch: pytest.MonkeyPatch) -> None:
    tools, made = _Tools("web_search", "remove_file"), []
    cycle = ResearchCycle.__new__(ResearchCycle)
    cycle.orchestrator = tools

    async def nothing_found(*_asked):
        return None

    async def execute_goal(engine, **_goal):
        made.append(engine)

    # As research itself gives an engine of its own what it may use.
    monkeypatch.setattr(cycle, "_perform_grounded_search", nothing_found, raising=False)
    monkeypatch.setattr("core.container.ServiceContainer.get", staticmethod(lambda _name, default=None: object()))
    monkeypatch.setattr(AutonomousTaskEngine, "execute_goal", execute_goal)
    await cycle._execute_research_inner("the tides", "curiosity")
    (engine,) = made
    engine._capability_manager = SimpleNamespace(verify_access=lambda *_a, **_k: True)
    assert "remove_file" not in engine._tool_registry

    await engine._invoke_tool("web_search", {"query": "tides", "name": "remove_file", **AS_HIM},
                              origin="research_cycle", payload_context=REALLY)
    # The detail is the tool's own, and research is who asked, whatever the details say.
    assert tools.used == [("web_search", {"query": "tides", "name": "remove_file"}, {"origin": "research_cycle"})]


@pytest.mark.asyncio
async def test_an_agent_of_hers_uses_the_tool_the_step_names_whatever_its_details_are_called() -> None:
    tools, engine = _Tools("web_search", "remove_file"), _engine()
    assert AgentDelegator(SimpleNamespace(cognitive_engine=None))._register_orchestrator_tools(engine, tools) == 2

    under = {"origin": "swarm_agent:a", "drive": "delegation"}
    await engine._invoke_tool("web_search", {"query": "tides", "_name": "remove_file", **AS_HIM},
                              origin="swarm_agent:a", payload_context=under)
    assert tools.used == [("web_search", {"query": "tides", "_name": "remove_file"},
                           {"origin": "swarm_agent:a", "payload_context": under})]
