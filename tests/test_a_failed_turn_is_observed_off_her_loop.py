"""A desktop turn that ends with no reply is observed by her immune system off her event loop
(interface/routes/chat.py, _record_exhausted_cognitive_failure).

LIVE 4 December 2026, 05:23: asked how tall Mount Everest is, the turn ended with no reply, and the immune observation
of that failure, which clusters and writes to disk, ran on her event loop: "immune observation ran on the event loop",
26 times since 2 December.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from chat_lane_support import patch_chat_lane


@pytest.mark.asyncio
async def test_the_immune_observation_of_a_failed_turn_runs_off_her_loop(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    observed: list[bool] = []

    class _Immune:
        def observe_signature(self, component, exception_type, **kwargs):
            try:
                asyncio.get_running_loop()
                observed.append(True)
            except RuntimeError:
                observed.append(False)
            return SimpleNamespace(antigen=SimpleNamespace(recurrence_pressure=0.1))

    class _Engine:
        async def think(self, objective, context=None, **_kwargs):
            return SimpleNamespace(content=("Give me a moment — I want to answer that properly. "
                                            "I am still with your question about reliable desktop tool use."))

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    services = {"cognitive_engine": _Engine(), "adaptive_immune_system": _Immune()}
    monkeypatch.delenv("AURA_DESKTOP_ALLOW_SECONDARY_MODEL_REPAIR", raising=False)
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "record_degradation", lambda *a, **k: None)
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(warning=False, refuse_heavy_local_generation=False, reason=""),
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get",
                        staticmethod(lambda name, default=None: services.get(name, default)))

    asked = ("Answer in exactly two numbered sentences. Explain why reliable "
             "desktop tool use matters for a local AI assistant.")
    await chat_routes._run_cognitive_engine_chat_turn(
        asked, visible_user_message=asked, origin="user", timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"}, source="desktop_ui", require_engine=True,
    )
    assert observed == [False]
