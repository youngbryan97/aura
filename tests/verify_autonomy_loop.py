import logging
import time
from types import SimpleNamespace

import pytest

from core.orchestrator import RobustOrchestrator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TestAutonomy")


class AsyncCallRecorder:
    def __init__(self, result=None):
        self.result = result
        self.calls = []

    async def __call__(self, *args, **kwargs):
        self.calls.append(SimpleNamespace(args=args, kwargs=kwargs))
        return self.result


class CallRecorder:
    def __init__(self, result=None):
        self.result = result
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append(SimpleNamespace(args=args, kwargs=kwargs))
        return self.result


class HerOwnTimeRecorder:
    def __init__(self):
        self.asked = 0

    async def once(self):
        self.asked += 1
        return {"what": "find out more about the news", "got": 1.0}


@pytest.mark.asyncio
async def test_autonomy_loop(monkeypatch):
    """Autonomous thought gives the idle moment to her own time, and her model is not asked what to do with it."""
    monkeypatch.setenv("AURA_BACKGROUND_BOOT_GRACE_S", "0")
    orchestrator = RobustOrchestrator()
    brain_think = AsyncCallRecorder(
        result={
            "content": "I am bored.",
            "tool_calls": [{"name": "web_search", "args": {"query": "news"}}],
        }
    )
    brain = SimpleNamespace(think=brain_think)
    hers = HerOwnTimeRecorder()
    orchestrator.cognitive_engine = SimpleNamespace(autonomous_brain=brain)
    orchestrator.start_time = time.time() - 400.0
    orchestrator.status = SimpleNamespace(start_time=time.time() - 400.0)
    orchestrator._last_thought_time = time.time() - 200.0
    orchestrator._last_user_interaction_time = time.time() - 240.0
    execute_tool = AsyncCallRecorder()
    orchestrator._emit_thought_stream = CallRecorder()
    orchestrator.execute_tool = execute_tool

    monkeypatch.setattr(
        "core.orchestrator.mixins.autonomy.ServiceContainer.get",
        staticmethod(lambda name, default=None: hers if name == "her_own_time" else default),
    )

    await orchestrator._perform_autonomous_thought()

    assert hers.asked == 1
    assert brain_think.calls == []
    assert execute_tool.calls == []
