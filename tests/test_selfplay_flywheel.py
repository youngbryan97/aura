"""Behavior tests for the idle self-play flywheel.

The soundness-critical contracts under test with the REAL machinery:
battery generation, exact grading, and the canonical preference store all
run for real — only the LLM route and the idle gate are faked. If these
pass, a practice burst produces sound DPO contrast pairs and nothing else.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from core.learning.heldout_battery import BatterySpec, generate_battery
from core.learning.selfplay_flywheel import (
    EVAL_SEED_FLOOR,
    SEED_SPAN,
    SelfPlayFlywheel,
    reset_selfplay_flywheel_for_test,
)
from core.learning.verifiable_preference_harness import VerifiablePreferenceHarness

pytestmark = pytest.mark.unit


class ContrastRouter:
    """Answers each task correctly once, then wrongly — a guaranteed contrast."""

    def __init__(self):
        self.calls: list[dict] = []
        self._by_prompt: dict[str, int] = {}
        self._answers: dict[str, str] = {}

    def prime(self, tasks) -> None:
        for task in tasks:
            self._answers[task.prompt] = task.answer

    async def think(self, prompt: str, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        nth = self._by_prompt.get(prompt, 0)
        self._by_prompt[prompt] = nth + 1
        truth = self._answers.get(prompt, "0")
        return f"Answer: {truth}" if nth == 0 else "Answer: definitely-wrong-999983"


@pytest.fixture
def flywheel(tmp_path, monkeypatch, service_container):
    reset_selfplay_flywheel_for_test()
    store = tmp_path / "prefs.jsonl"
    harness = VerifiablePreferenceHarness(store_path=store)
    monkeypatch.setattr(
        "core.learning.verifiable_preference_harness.get_verifiable_preference_harness",
        lambda: harness,
    )
    monkeypatch.setattr(
        "core.runtime.background_policy.background_activity_allowed",
        lambda *_a, **_k: True,
    )
    state_path = tmp_path / "flywheel_state.json"
    monkeypatch.setattr(SelfPlayFlywheel, "_state_path", lambda self: state_path)

    fw = SelfPlayFlywheel()
    fw.burst_tasks = 3
    fw.attempts_per_task = 2
    fw._flywheel_test_ctx = {  # handles for tests, not runtime
        "store": store,
        "harness": harness,
        "state_path": state_path,
        "container": service_container,
    }
    yield fw
    reset_selfplay_flywheel_for_test()


def _register_router(service_container, router) -> None:
    service_container.register_instance("llm_router", router, required=False)


async def test_burst_produces_sound_contrast_pairs(flywheel):
    ctx = flywheel._flywheel_test_ctx
    router = ContrastRouter()
    router.prime(generate_battery(BatterySpec(seed=3, size=flywheel.burst_tasks)))
    _register_router(ctx["container"], router)

    stats = await flywheel._burst()

    assert stats["attempts"] == flywheel.burst_tasks * flywheel.attempts_per_task
    assert stats["correct"] == flywheel.burst_tasks  # one win per task by design
    assert stats["pairs"] >= flywheel.burst_tasks  # every task had win+loss contrast
    rows = [json.loads(l) for l in ctx["store"].read_text().splitlines() if l.strip()]
    assert len(rows) == stats["pairs"]
    for row in rows:
        assert row["chosen"] != row["rejected"]
        assert row["chosen"].startswith("Answer:")
    # every route call was explicitly background with a named origin
    assert all(c["is_background"] is True for c in router.calls)
    assert all(c["origin"] == "selfplay_flywheel" for c in router.calls)


async def test_burst_state_persists_and_cursor_advances(flywheel):
    ctx = flywheel._flywheel_test_ctx
    router = ContrastRouter()
    router.prime(generate_battery(BatterySpec(seed=3, size=flywheel.burst_tasks)))
    _register_router(ctx["container"], router)

    await flywheel._burst()
    state = json.loads(ctx["state_path"].read_text())
    assert state["seed_cursor"] == 1
    assert state["bursts"] == 1
    assert state["total_pairs"] >= flywheel.burst_tasks
    assert 0.0 <= state["correct_rate_ema"] <= 1.0


def test_seed_rotation_never_touches_eval_floor():
    for cursor in (0, 1, 996, 997, 998, 5000, 10_000_000):
        seed = 3 + (cursor % SEED_SPAN)
        assert 3 <= seed < EVAL_SEED_FLOOR


async def test_burst_yields_mid_flight_when_conversation_starts(flywheel, monkeypatch):
    ctx = flywheel._flywheel_test_ctx
    router = ContrastRouter()
    router.prime(generate_battery(BatterySpec(seed=3, size=flywheel.burst_tasks)))
    _register_router(ctx["container"], router)

    gate = {"calls": 0}

    def flip_after_two(*_a, **_k):
        gate["calls"] += 1
        return gate["calls"] <= 2

    monkeypatch.setattr(flywheel, "_still_allowed", flip_after_two)
    stats = await flywheel._burst()
    assert stats["aborted"] is True
    assert stats["attempts"] == 2  # stopped as soon as the gate flipped


async def test_empty_responses_are_not_training_signal(flywheel):
    ctx = flywheel._flywheel_test_ctx

    class SilentRouter:
        async def think(self, prompt: str, **kwargs):
            return "   "

    _register_router(ctx["container"], SilentRouter())
    stats = await flywheel._burst()
    assert stats["attempts"] == 0
    assert stats["pairs"] == 0
    assert not ctx["store"].exists() or not ctx["store"].read_text().strip()


async def test_no_router_skips_without_crashing(flywheel):
    stats = await flywheel._burst()
    assert stats == {"skipped": "no_llm_router"}


async def test_disabled_by_env(monkeypatch, service_container):
    reset_selfplay_flywheel_for_test()
    monkeypatch.setenv("AURA_SELFPLAY_FLYWHEEL", "0")
    fw = SelfPlayFlywheel()
    await fw.start()
    assert fw._task is None and fw._active is False
    reset_selfplay_flywheel_for_test()


async def test_stop_cancels_cleanly(flywheel, monkeypatch):
    monkeypatch.setenv("AURA_SELFPLAY_FLYWHEEL", "1")
    await flywheel.start()
    assert flywheel._task is not None
    await flywheel.stop()
    assert flywheel._task is None and flywheel._active is False


async def test_health_probe_reports_check_results_without_loading_state(flywheel, monkeypatch):
    from core.adaptation.autonomous_resilience import IntegrationAuditor
    from core.runtime import component_health

    now = 100.0
    monkeypatch.setattr(component_health, "monotonic", lambda: now)
    monkeypatch.setenv("AURA_SELFPLAY_FLYWHEEL", "1")
    await flywheel.start()
    task = flywheel._task
    await flywheel.start()
    assert task is flywheel._task
    assert task is not None
    probe = IntegrationAuditor._health_probe_for(flywheel)
    assert probe is not None
    def read_probe():
        with monkeypatch.context() as patch:
            patch.setattr(flywheel, "_load_state", lambda: pytest.fail("health probe read disk"))
            return probe()

    try:
        assert read_probe().score is None
        monkeypatch.setattr(flywheel, "_burst_allowed", lambda: True)
        flywheel._scheduled_health = (await flywheel._check_scheduled_practice()).at_sample()
        assert read_probe().score == 0.0
        assert "no_llm_router" in probe().reason

        now = 120.0
        monkeypatch.setattr(flywheel, "_burst_allowed", lambda: False)
        flywheel._scheduled_health = (await flywheel._check_scheduled_practice()).at_sample()
        deferred = read_probe()
        assert deferred.score == 0.0
        assert deferred.sampled_at == 100.0
        assert deferred.valid_until == 220.0
        now = 220.0
        flywheel._scheduled_health = (await flywheel._check_scheduled_practice()).at_sample()
        missed = read_probe()
        assert missed.score is None
        assert missed.sampled_at == 100.0
        assert "expired" in missed.reason
        last_practice = flywheel.get_status()["last_practice_health"]
        assert last_practice["score"] == 0.0 and "no_llm_router" in last_practice["reason"]

        monkeypatch.setattr(flywheel, "_burst_allowed", lambda: True)
        outcome = {"state_recorded": True, "attempts": 0, "aborted": True}

        async def burst():
            return outcome

        monkeypatch.setattr(flywheel, "_burst", burst)
        flywheel._scheduled_health = (await flywheel._check_scheduled_practice()).at_sample()
        assert read_probe().score is None
        now = 230.0
        outcome.update(attempts=2, aborted=False)
        flywheel._scheduled_health = (await flywheel._check_scheduled_practice()).at_sample()
        assert read_probe().score == 1.0
        assert read_probe().sampled_at == 230.0
        assert read_probe().measurement_source == "selfplay_flywheel.practice"

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert read_probe().score == 0.0
    finally:
        await flywheel.stop()
    assert read_probe().score is None


async def test_in_flight_practice_check_preserves_unexpired_completed_reading(flywheel, monkeypatch):
    from types import SimpleNamespace

    from core.learning import selfplay_flywheel
    from core.runtime import component_health
    from core.runtime.component_health import ComponentHealth

    async def no_boot_wait(_delay):
        return None

    now = 100.0
    entered = asyncio.Event()

    async def next_check():
        entered.set()
        await asyncio.Future()

    monkeypatch.setattr(component_health, "monotonic", lambda: now)
    monkeypatch.setattr(selfplay_flywheel, "asyncio", SimpleNamespace(
        sleep=no_boot_wait, CancelledError=asyncio.CancelledError,
    ))
    monkeypatch.setattr(flywheel, "_check_scheduled_practice", next_check)
    flywheel._active = True
    flywheel._scheduled_health = ComponentHealth(1.0, "previous check completed", sampled_at=90.0)
    flywheel._task = asyncio.create_task(flywheel._run())
    try:
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        assert flywheel.observe_health().score == 1.0
        assert flywheel.observe_health().sampled_at == 90.0
        now = 210.0
        assert flywheel.observe_health().score is None
    finally:
        await flywheel.stop()


async def test_correct_rate_ema_tracks_across_bursts(flywheel):
    ctx = flywheel._flywheel_test_ctx
    router = ContrastRouter()
    # prime both burst seeds (cursor 0 → seed 3, cursor 1 → seed 4)
    for seed in (3, 4):
        router.prime(generate_battery(BatterySpec(seed=seed, size=flywheel.burst_tasks)))
    _register_router(ctx["container"], router)

    await flywheel._burst()
    first = json.loads(ctx["state_path"].read_text())["correct_rate_ema"]
    assert first == 0.5  # 1 win of 2 attempts per task
    await flywheel._burst()
    second = json.loads(ctx["state_path"].read_text())["correct_rate_ema"]
    assert second == pytest.approx(0.8 * first + 0.2 * 0.5)


def test_status_reports_persisted_truth(flywheel):
    status = flywheel.get_status()
    assert status["service"] == "selfplay_flywheel"
    assert status["bursts"] == 0


# ── harvest tool discipline ───────────────────────────────────────────────────

def test_harvest_refuses_eval_floor_seeds():
    from types import SimpleNamespace

    from tools.selfplay_harvest import harvest

    args = SimpleNamespace(
        model="unused", store="unused", tasks=4, attempts=2,
        seed_start=EVAL_SEED_FLOOR, temp=0.8, max_tokens=64,
    )
    with pytest.raises(SystemExit, match="sealed held-out"):
        harvest(args)
