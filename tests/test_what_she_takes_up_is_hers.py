"""What she takes up by herself comes from what she has, and something carries it out (core/agency/agency_core.py).

Until 21 December 2026 her agency pathways drew by lot from lists written in the code: eight things to be curious about, five to
master, six pictures, four shell commands and four files. Her records gave none of them. Two pathways proposed kinds of act
that nothing carried out, and one put a set sentence ("I miss having someone to talk to.") in the place of her last thought.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import textwrap
from types import SimpleNamespace

import pytest

from core.agency import agency_core
from core.agency.agency_core import EXPRESSION_ACTION_TYPES, AgencyCore, AgencyState, EngagementMode
from core.container import ServiceContainer
from core.orchestrator.mixins.autonomy import AutonomyMixin

pytestmark = pytest.mark.unit


def _curious() -> AgencyCore:
    core = AgencyCore.__new__(AgencyCore)
    core.state = AgencyState()
    core.state.curiosity_pressure = core.state.initiative_energy = 0.95
    core.state.engagement_mode = EngagementMode.ATTENTIVE_IDLE
    core.orch = None
    core.swarm = None
    core._last_world_check = 0.0
    core._resolve_component = lambda name: ServiceContainer.get(name, default=None)
    return core


@pytest.fixture
def knows(monkeypatch):
    """A knowledge graph holding what a test puts in it."""
    held = SimpleNamespace(gaps=[], interests=[])
    graph = SimpleNamespace(get_sparse_nodes=lambda limit=5, with_ids=False: list(held.gaps),
                            get_recent_nodes=lambda limit=5, type=None: [{"content": one} for one in held.interests])
    get = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: graph if name == "knowledge_graph" else get(name, default=default)
                        if name not in ("initiative_synthesizer", "drive_engine") else default)
    monkeypatch.setattr(agency_core.random, "random", lambda: 0.0)
    return held


def test_with_nothing_of_hers_to_go_on_she_takes_up_nothing(knows):
    core = _curious()
    assert core._pathway_curiosity_drive(9_000.0, 700.0) is None
    assert asyncio.run(core._pathway_goal_genesis(9_000.0, 700.0)) is None
    assert core._pathway_aesthetic_creation(9_000.0, 700.0) is None
    assert core._pathway_world_monitor(9_000.0, 700.0) is None


def test_what_she_takes_up_is_what_her_records_hold(knows):
    knows.gaps, knows.interests = ["how octopuses change colour"], ["tide pools"]
    core = _curious()
    assert core._pathway_curiosity_drive(9_000.0, 700.0)["query"] == "how octopuses change colour"
    assert core._pathway_aesthetic_creation(9_000.0, 700.0)["params"] == {"prompt": "tide pools"}
    assert core._pathway_world_monitor(9_000.0, 700.0)["query"].endswith("tide pools")


def _pathways() -> list[ast.AST]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(AgencyCore)))
    return [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("_pathway_")]


def test_nothing_she_takes_up_is_drawn_by_lot():
    for pathway in _pathways():
        drawn = [node.lineno for node in ast.walk(pathway) if isinstance(node, ast.Attribute) and node.attr in ("choice", "choices", "sample")]
        assert not drawn, f"{pathway.name} draws by lot"


def test_something_carries_out_every_kind_of_act_a_pathway_proposes():
    dispatch = ast.parse(textwrap.dedent(inspect.getsource(AutonomyMixin)))
    carried = {side.value for node in ast.walk(dispatch) if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name)
               and node.left.id == "action_type" for side in node.comparators if isinstance(side, ast.Constant)}
    assert {"autonomous_research", "pursue_goal"} <= carried
    # Said to nobody: that a goal was not formed, and why.
    settled = {"vetoed_goal", "deferred_goal"}
    for pathway in _pathways():
        for given in (node.value for node in ast.walk(pathway) if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict)):
            said = {key.value: value for key, value in zip(given.keys, given.values, strict=True) if isinstance(key, ast.Constant)}
            kind = getattr(said.get("type"), "value", None)
            assert "internal_only" in said or kind in carried | EXPRESSION_ACTION_TYPES | settled, f"{pathway.name}: nothing carries out {kind!r}"


def test_what_goes_with_a_pulse_goes_on_where_nothing_is_proposed():
    """Practice, her state's record and how it feels were kept going each minute by the set sentence winning."""
    pulse = inspect.getsource(AgencyCore.pulse)
    assert pulse.count("self._keep_in_step()") == 2 and "self._last_pulse = now" in pulse
