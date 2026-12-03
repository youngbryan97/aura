from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from core.container import ServiceContainer
from core.safety.constitutional_gate import ConstitutionalGate
from core.values.values_engine import ValueSystem


@pytest.fixture
def gate(monkeypatch):
    values = ValueSystem()
    monkeypatch.setattr(
        ServiceContainer, "get", staticmethod(lambda name, default=None: values if name == "value_system" else default)
    )
    monkeypatch.setattr(ServiceContainer, "register_instance", lambda *_args, **_kwargs: None)
    instance = ConstitutionalGate()
    monkeypatch.setattr(instance, "_log_violation", lambda _violation: None)
    return instance, values


@pytest.mark.asyncio
async def test_gate_reads_the_canonical_base_weights_and_rejects_drift(gate):
    guard, values = gate
    assert guard.observe_health().score is None
    await guard.start()
    assert guard.observe_health().score == 1.0

    values.active_modifiers["Safety"] = -0.4
    assert guard.check_modification("values.data", "value").allowed
    for key, value in values.values.copy().items():
        values.values[key] = replace(value, weight=1.0 if key == "Safety" else 0.0)
    failed = guard.check_modification("values.data", "value")
    assert not failed.allowed
    assert failed.violations[0].principle == "VALUE_DRIFT"


@pytest.mark.asyncio
async def test_missing_or_invalid_value_observation_cannot_approve_change(gate, monkeypatch):
    guard, values = gate
    await guard.start()
    monkeypatch.setattr(values, "get_base_weights", lambda: {"Curiosity": float("nan")})
    assert guard.observe_health().score is None
    denied = guard.check_modification("values.data", "weight")
    assert not denied.allowed
    assert denied.violations[0].principle == "VALUE_EVIDENCE_UNAVAILABLE"
    assert guard.get_status()["modifications_last_hour"] == 0


def test_concurrent_modification_checks_share_one_admission_budget(gate):
    guard, _values = gate
    cap = guard.MAX_MODIFICATIONS_PER_HOUR
    with ThreadPoolExecutor(max_workers=8) as pool:
        decisions = list(pool.map(lambda index: guard.check_modification(f"probe-{index}.py"), range(cap * 3)))
    assert sum(decision.allowed for decision in decisions) == cap
    assert guard.get_status()["rate_limit_remaining"] == 0
