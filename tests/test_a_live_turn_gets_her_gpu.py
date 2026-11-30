"""A live turn, from a person's first word to her last played: her background generation stands aside for it.

Her voice is made on the GPU her cortex works on. LIVE 11 November 2026, one patch of her voice took 122 ms with the
GPU quiet and 415 ms beside her goal pass, against the 160 ms it plays for (core/brain/llm_health_router_gate_owners.py).
"""
import asyncio
import threading
import time

import pytest

from core.brain import llm_health_router as router_module
from core.brain import llm_health_router_gate_owners as owners


@pytest.fixture(autouse=True)
def _no_live_turns(monkeypatch):
    monkeypatch.setattr(owners, "_LIVE_TURNS", set())


def test_a_live_turn_is_a_person_waiting_for_her_model_until_it_ends(monkeypatch):
    monkeypatch.setattr(owners, "_background_stands_aside", lambda reason: None)
    assert not owners.a_person_is_waiting_for_her_model()
    owners.a_live_turn("voice-1", True)
    assert owners.a_person_is_waiting_for_her_model() and owners.a_live_turn_is_under_way()
    owners.a_live_turn("voice-1", True)  # thinking, then speaking: still the one turn
    owners.a_live_turn("voice-1", False)
    assert not owners.a_person_is_waiting_for_her_model() and not owners.a_live_turn_is_under_way()


def test_the_turn_beginning_stops_her_background_work_and_never_a_persons_reply(monkeypatch):
    import core.brain.llm.mlx_client as mlx_client

    asked = []
    monkeypatch.setattr(mlx_client, "soft_cancel_active_generations", lambda *, reason, owner_label=None: asked.append(reason))
    monkeypatch.setattr(router_module, "_oldest_generation_gate_lease", lambda: (3, 0.0, "her_goal_at_work:pass"))
    monkeypatch.setattr(owners, "_lease_is_user_foreground", lambda lease_id, owner: False)
    owners.a_live_turn("voice-1", True)
    owners.a_live_turn("voice-1", True)  # the same turn going on asks nothing more
    assert len(asked) == 1
    owners.a_live_turn("voice-1", False)
    monkeypatch.setattr(owners, "_lease_is_user_foreground", lambda lease_id, owner: True)
    owners.a_live_turn("voice-1", True)
    assert len(asked) == 1


def test_background_generation_is_refused_while_a_live_turn_is_under_way(monkeypatch):
    from core.brain.llm_health_router import HealthAwareLLMRouter

    monkeypatch.setattr(owners, "_background_stands_aside", lambda reason: None)
    gate = threading.BoundedSemaphore(1)
    monkeypatch.setattr(router_module, "_GENERATION_GATE", gate)
    monkeypatch.setattr(router_module, "_GENERATION_GATE_ACTIVE_LEASES", {})
    monkeypatch.setattr(router_module, "_GENERATION_GATE_LEASE_DEADLINES", {})
    owners.a_live_turn("voice-1", True)
    result = asyncio.run(HealthAwareLLMRouter().generate_with_metadata(
        "a background thought", origin="parallel_thought", purpose="background_probe", foreground_request=False))
    assert result["ok"] is False and result["deferred"] is True and "a live conversation turn" in result["error"]
    assert gate.acquire(False) is True  # nothing took the gate


def _a_held_lease(monkeypatch, *, foreground=False):
    gate = threading.BoundedSemaphore(1)
    monkeypatch.setattr(router_module, "_GENERATION_GATE", gate)
    monkeypatch.setattr(router_module, "_GENERATION_GATE_ACTIVE_LEASES", {})
    monkeypatch.setattr(router_module, "_GENERATION_GATE_LEASE_DEADLINES", {})
    monkeypatch.setattr(router_module, "_GENERATION_GATE_FOREGROUND_LEASES", set())
    monkeypatch.setattr(router_module, "_GENERATION_GATE_FORCED_LEASES", set())
    assert gate.acquire(False)
    return gate, router_module._mark_generation_gate_acquired("stream_narrative", foreground=foreground)


class _LazyClient:
    def __init__(self, device):
        self.kwargs = {"device": device}


def test_background_work_that_reaches_a_cpu_model_gives_the_gate_back(monkeypatch):
    """LIVE 11 November 2026: her narrative held her GPU's gate for 80 s from her CPU model, and a voice reply waited."""
    gate, lease = _a_held_lease(monkeypatch)
    with owners.holding_the_gate(lease):
        assert owners.a_cpu_client_gives_back_the_gate(_LazyClient("cpu")) is True
        assert gate.acquire(False)  # her reply can have it now
        gate.release()
        assert owners.a_cpu_client_gives_back_the_gate(_LazyClient("cpu")) is False  # given back once
    router_module._release_generation_gate_after_call(lease)  # the router's own release after the call is harmless
    assert gate.acquire(False) and not gate.acquire(False)


def test_a_gpu_model_or_a_persons_turn_keeps_the_gate(monkeypatch):
    gate, lease = _a_held_lease(monkeypatch)
    with owners.holding_the_gate(lease):
        assert owners.a_cpu_client_gives_back_the_gate(_LazyClient("gpu")) is False
        assert owners.a_cpu_client_gives_back_the_gate(object()) is False
    assert not gate.acquire(False)
    router_module._release_generation_gate_after_call(lease)
    gate, lease = _a_held_lease(monkeypatch, foreground=True)
    with owners.holding_the_gate(lease):
        assert owners.a_cpu_client_gives_back_the_gate(_LazyClient("cpu")) is False
    assert not gate.acquire(False)
    router_module._release_generation_gate_after_call(lease)
    assert owners.a_cpu_client_gives_back_the_gate(_LazyClient("cpu")) is False  # outside any held lease


def test_a_typed_turn_has_her_model_from_when_it_comes_to_when_it_is_answered(monkeypatch):
    """LIVE 24 November 2026, 19:19: reading what a typed turn asked waited 12 s behind her own work and was given up."""
    import inspect

    from interface.routes import chat

    asked = []
    monkeypatch.setattr(owners, "_background_stands_aside", asked.append)
    with pytest.raises(RuntimeError), owners.a_turn_is_live("typed:1"):
        assert owners.a_person_is_waiting_for_her_model() and len(asked) == 1
        raise RuntimeError("the turn broke off")
    assert not owners.a_person_is_waiting_for_her_model()
    assert "a_turn_is_live(" in inspect.getsource(chat) and "reply_as_it_forms(), a_turn_is_live(" in inspect.getsource(chat)


def _a_gate(monkeypatch):
    gate = threading.BoundedSemaphore(1)
    monkeypatch.setattr(router_module, "_GENERATION_GATE", gate)
    for held in ("_GENERATION_GATE_ACTIVE_LEASES", "_GENERATION_GATE_LEASE_DEADLINES"):
        monkeypatch.setattr(router_module, held, {})
    for held in ("_GENERATION_GATE_FOREGROUND_LEASES", "_GENERATION_GATE_FORCED_LEASES"):
        monkeypatch.setattr(router_module, held, set())
    monkeypatch.setattr(owners, "_background_stands_aside", lambda reason: None)
    monkeypatch.setattr(owners, "_LOOKS_AGAIN_S", 0.01)
    return gate


def test_what_queued_behind_the_work_a_turn_stopped_does_not_take_its_place(monkeypatch):
    """LIVE 30 November 2026: three turns stopped the work that held her model, and what had queued behind that work began
    within the second. Each turn's reading waited out its 12 s behind it."""
    gate = _a_gate(monkeypatch)

    async def conversation():
        working = await router_module.acquire_external_generation_gate_lease(
            owner="work_asked_for:between_turns", timeout_s=30.0, stands_aside=True)
        queued = asyncio.create_task(router_module.acquire_external_generation_gate_lease(
            owner="her_goal_at_work:pass", timeout_s=30.0, wait_s=20.0, stands_aside=True))
        await asyncio.sleep(0.05)  # it has looked, seen nobody, and waits for the place
        owners.a_live_turn("typed:1", True)
        router_module.release_external_generation_gate_lease(working)
        await asyncio.sleep(0.1)
        assert not queued.done()
        reply = await router_module.acquire_external_generation_gate_lease(
            owner="desktop:response_generation_user", timeout_s=30.0, wait_s=1.0, foreground=True)
        assert reply is not None
        router_module.release_external_generation_gate_lease(reply)
        assert not queued.done()
        owners.a_live_turn("typed:1", False)
        took = await asyncio.wait_for(queued, timeout=5.0)
        assert took is not None
        router_module.release_external_generation_gate_lease(took)

    asyncio.run(conversation())
    assert gate.acquire(False) and not gate.acquire(False)  # every place taken was given back, once


def test_background_work_gives_up_its_wait_when_the_turn_outlasts_it(monkeypatch):
    gate = _a_gate(monkeypatch)
    owners.a_live_turn("typed:1", True)
    began = time.monotonic()
    assert asyncio.run(owners.a_place_for_background(0.05)) is False
    assert asyncio.run(owners.a_place_for_background(0.0)) is False
    assert time.monotonic() - began < 3.0  # it was given a twentieth of a second, and then none
    owners.a_live_turn("typed:1", False)
    assert asyncio.run(owners.a_place_for_background(0.0)) is True
    gate.release()
    assert gate.acquire(False) and not gate.acquire(False)


def test_a_turns_own_request_never_waits_for_its_turn_to_end(monkeypatch):
    _a_gate(monkeypatch)
    owners.a_live_turn("typed:1", True)
    lease = asyncio.run(router_module.acquire_external_generation_gate_lease(
        owner="tool_route:think_and_act", timeout_s=30.0, wait_s=0.5))
    assert lease is not None
    router_module.release_external_generation_gate_lease(lease)


def test_every_kind_of_background_work_that_takes_the_gate_itself_stands_aside():
    """Each direct taking of the gate says whether it stands aside, or is a turn's own, or makes nothing on her model."""
    import ast
    from pathlib import Path

    root = Path(owners.__file__).resolve().parents[2]
    unsaid = []
    for path in [*root.joinpath("core").rglob("*.py"), *root.joinpath("interface").rglob("*.py")]:
        source = path.read_text(encoding="utf-8", errors="replace")
        if "acquire_external_generation_gate_lease(" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call) or getattr(node.func, "id", "") != "acquire_external_generation_gate_lease":
                continue
            said = {keyword.arg for keyword in node.keywords}
            owner = ast.unparse(next(k.value for k in node.keywords if k.arg == "owner"))
            if not said & {"stands_aside", "foreground"} and owner not in {
                    "'router:restore_primary_after_deep_handoff'", "'router:unload_models'"}:
                unsaid.append(f"{path.relative_to(root)}: {owner}")
    assert not unsaid
