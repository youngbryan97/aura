"""An idle moment with nothing else to claim it goes to what she chooses for herself (core/agency/her_own_time.py), and her
model is not asked what to do with it. Until 7 December 2026 her model formed an interest or intent here, and the tool
calls it returned were run."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from core.orchestrator.mixins.autonomy import AutonomyMixin


class _BrainThatMustNotBeAsked:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def think(self, **kwargs):
        self.calls.append(kwargs)
        return {"content": "an interest of its own", "tool_calls": [{"name": "web_search", "args": {"query": "news"}}]}


class _HerOwnTime:
    def __init__(self, done=None, fails: Exception | None = None) -> None:
        self.done, self.fails, self.asked = done, fails, 0

    async def once(self):
        self.asked += 1
        if self.fails is not None:
            raise self.fails
        return self.done


class _Her(AutonomyMixin):
    def __init__(self, brain: _BrainThatMustNotBeAsked) -> None:
        self.cognitive_engine = SimpleNamespace(autonomous_brain=brain)
        self.conversation_history = [{"role": "user", "content": "keep improving the system"}]
        self.status = SimpleNamespace(cycle_count=0, start_time=time.time() - 240)
        self.boredom = 240
        self._last_thought_time = 0.0
        self._last_user_interaction_time = 0.0
        self.goal_hierarchy = None
        self.state_repo = None
        self.liquid_state = None
        self.knowledge_graph = None
        self.drives = None
        self.tools: list[tuple] = []

    def _emit_thought_stream(self, message):
        pass

    async def execute_tool(self, name, args, **kwargs):
        self.tools.append((name, args))
        return {"ok": True}


def _container_with(monkeypatch, hers):
    monkeypatch.setattr(
        "core.orchestrator.mixins.autonomy.ServiceContainer.get",
        lambda name, default=None: hers if name == "her_own_time" else default,
    )


@pytest.mark.asyncio
async def test_an_idle_moment_goes_to_her_own_time_and_her_model_is_not_asked(monkeypatch):
    brain, hers = _BrainThatMustNotBeAsked(), _HerOwnTime(done={"what": "find out more about tides", "got": 1.0})
    her = _Her(brain)
    _container_with(monkeypatch, hers)
    monkeypatch.setattr("core.thought_stream.get_emitter", lambda: SimpleNamespace(emit=lambda *a, **k: None))
    monkeypatch.setattr("core.orchestrator.mixins.autonomy.background_activity_reason", lambda *a, **k: None)

    await her._perform_autonomous_thought()

    assert hers.asked == 1
    assert brain.calls == []
    assert her.tools == []
    assert her.boredom == 0
    assert her._last_thought_time > 0.0


@pytest.mark.asyncio
async def test_where_she_would_rather_rest_the_moment_drifts(monkeypatch):
    her = _Her(_BrainThatMustNotBeAsked())
    _container_with(monkeypatch, _HerOwnTime(done=None))

    assert await her._on_her_own_time() is False
    assert her.boredom == 240


@pytest.mark.asyncio
async def test_without_her_own_time_or_where_it_fails_nothing_else_chooses(monkeypatch):
    brain = _BrainThatMustNotBeAsked()
    her = _Her(brain)
    _container_with(monkeypatch, None)
    assert await her._on_her_own_time() is False

    _container_with(monkeypatch, _HerOwnTime(fails=RuntimeError("journal unreadable")))
    assert await her._on_her_own_time() is False
    assert brain.calls == []
    assert her.boredom == 240


class _Opinions:
    def __init__(self) -> None:
        self.formed: list[str] = []

    async def autonomous_formation_tick(self, context: str = ""):
        self.formed.append(context)


@pytest.mark.asyncio
@pytest.mark.parametrize("hers_chose", [True, False])
async def test_an_opinion_is_firmed_up_only_when_she_chose_nothing_for_herself(monkeypatch, hers_chose):
    """Until 9 December 2026 a coin sent seven idle moments in ten to the opinion engine before her own time was asked.
    Run it many times: what happens follows from what she chose, every time."""
    hers = _HerOwnTime(done={"what": "find out more about tides", "got": 1.0} if hers_chose else None)
    opinions = _Opinions()
    monkeypatch.setattr(
        "core.orchestrator.mixins.autonomy.ServiceContainer.get",
        lambda name, default=None: {"her_own_time": hers, "opinion_engine": opinions}.get(name, default),
    )
    monkeypatch.setattr("core.thought_stream.get_emitter", lambda: SimpleNamespace(emit=lambda *a, **k: None))
    monkeypatch.setattr("core.orchestrator.mixins.autonomy.background_activity_reason", lambda *a, **k: None)

    for _ in range(20):
        await _Her(_BrainThatMustNotBeAsked())._perform_autonomous_thought()

    assert hers.asked == 20
    assert len(opinions.formed) == (0 if hers_chose else 20)
