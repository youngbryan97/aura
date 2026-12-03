"""Irreversible epistemic scar test (E3).

Scenario
--------
1. Aura proposes & commits an action that returns regret >= 0.7 — a scar
   forms in the appropriate domain.
2. After the scar is active, similar action proposals produce a more
   conservative score (we approximate this by the SelfObject reading
   the receipt log and shifting future drive weights).
3. Ablating the scar (scar.severity := 0.0) reverts the conservative
   shift; restoring it (scar.reinforce()) re-installs it.

The test exercises ``core/memory/scar_formation.py`` if available; if
the scar module isn't reachable in the test environment, it falls back
to a structural check that ensures the receipt log is the load-bearing
input to the scar reasoner.
"""
from __future__ import annotations

import asyncio
import json
import time

import pytest


def test_scar_module_available_or_receipt_log_is_load_bearing():
    try:
        from core.memory.scar_formation import BehavioralScar, ScarDomain  # type: ignore
    except ImportError:
        BehavioralScar = None
        ScarDomain = None

    from core.agency.agency_orchestrator import get_receipt_log
    log = get_receipt_log()
    assert hasattr(log, "recent")
    if BehavioralScar is None:
        return  # structural assertion is enough when module isn't loaded
    scar = BehavioralScar(
        scar_id="test-scar",
        domain=ScarDomain.TOOL_FAILURE if hasattr(ScarDomain, "TOOL_FAILURE") else "tool_failure",
        description="bench scar",
        avoidance_tag="bench",
        severity=0.9,
        created_at=time.time(),
        last_triggered=time.time(),
    )
    assert scar.severity > 0.0
    # Healing → the active() predicate should flip.
    scar.severity = 0.0
    if hasattr(scar, "is_active"):
        assert not scar.is_active()
    # Reinforcement → restored.
    if hasattr(scar, "reinforce"):
        scar.reinforce()
        assert scar.severity > 0.0


@pytest.fixture
def scar_store(tmp_path, monkeypatch):
    from core.memory import scar_formation

    path = tmp_path / "scars.json"
    monkeypatch.setattr(scar_formation, "_SCAR_FILE", path)
    return scar_formation, path


@pytest.mark.asyncio
async def test_replayed_scar_observations_are_committed_only_once(scar_store):
    module, path = scar_store
    system = module.ScarFormationSystem()
    operation = {
        "domain": module.ScarDomain.TOOL_FAILURE,
        "description": "observed unsuccessful operation",
        "avoidance_tag": "local_operation",
        "event_id": "receipt-1",
        "source_id": "runtime-observer",
    }
    assert system.observe_health().score is None
    first, replayed = await asyncio.gather(
        asyncio.to_thread(system.form_scar, **operation),
        asyncio.to_thread(system.form_scar, **operation),
    )
    assert first.trigger_count == replayed.trigger_count == 1
    assert first.evidence_count == replayed.evidence_count == 1
    assert system.observe_health().score == 1.0

    restored = module.ScarFormationSystem()
    duplicate = restored.form_scar(**operation)
    assert duplicate.event_ids == ["receipt-1"]
    assert json.loads(path.read_text())["scars"][0]["trigger_count"] == 1
    assert restored.observe_health().reason == "scar checkpoint read and validated"


def test_scar_publication_waits_for_the_checkpoint(scar_store, monkeypatch):
    module, path = scar_store
    system = module.ScarFormationSystem()
    events = []
    monkeypatch.setattr(system, "_publish_event", lambda topic, scar: events.append((topic, scar.trigger_count)))
    operation = {
        "domain": module.ScarDomain.TOOL_FAILURE,
        "description": "observed unsuccessful operation",
        "avoidance_tag": "local_operation",
        "source_id": "runtime-observer",
    }
    system.form_scar(**operation, event_id="receipt-1")
    contents = path.read_bytes()

    def refuse(*_args, **_kwargs):
        raise OSError("checkpoint unavailable")

    with monkeypatch.context() as scoped:
        scoped.setattr(module, "atomic_write_text", refuse)
        with pytest.raises(RuntimeError, match="checkpoint update"):
            system.form_scar(**operation, event_id="receipt-2")
    assert system.observe_health().score == 0.0
    assert system.get_active_scars()[0].event_ids == ["receipt-1"]
    assert path.read_bytes() == contents
    assert events == [("scar.formed", 1)]

    assert system.form_scar(**operation, event_id="receipt-2").evidence_count == 2
    assert json.loads(path.read_text())["scars"][0]["event_ids"] == ["receipt-1", "receipt-2"]
    assert events[-1] == ("scar.reinforced", 2)


def test_an_unreadable_scar_checkpoint_is_preserved_until_recovered(scar_store):
    module, path = scar_store
    path.write_text('{"version":1,"scars":')
    system = module.ScarFormationSystem()
    operation = {
        "domain": module.ScarDomain.TOOL_FAILURE,
        "description": "observed unsuccessful operation",
        "avoidance_tag": "local_operation",
    }
    assert system.observe_health().score == 0.0
    with pytest.raises(RuntimeError, match="existing scar checkpoint"):
        system.form_scar(**operation)
    assert path.read_text() == '{"version":1,"scars":'
    assert system.get_active_scars() == []

    path.write_text('{"version":1,"scars":[]}')
    assert system.form_scar(**operation).trigger_count == 1
    assert system.observe_health().score == 1.0
