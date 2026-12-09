"""The heartbeat refreshes survival pressure without repeating a threat event."""

from types import SimpleNamespace

import pytest

from core.consciousness import heartbeat, neurochemical_system
from core.consciousness.existential_stakes import OPERATIONAL_THREAT_CAP

pytestmark = pytest.mark.unit


def test_heartbeat_samples_pressure_without_accumulating_threat_impulses(monkeypatch):
    chemistry = neurochemical_system.NeurochemicalSystem()
    stakes = SimpleNamespace(level=OPERATIONAL_THREAT_CAP)
    stakes.update = lambda: stakes.level
    services = {"neurochemical_system": chemistry, "existential_stakes": stakes}
    monkeypatch.setattr(heartbeat, "optional_service", lambda name, default=None: services.get(name, default))
    now = 100.0
    monkeypatch.setattr(neurochemical_system, "time", SimpleNamespace(monotonic=lambda: now))
    heart = heartbeat.CognitiveHeartbeat.__new__(heartbeat.CognitiveHeartbeat)
    heart._scheduled_interval = 1.0
    norepinephrine = chemistry.chemicals["norepinephrine"]

    for _ in range(10):
        heart._update_existential_pressure()
        now += 1
    assert chemistry.body_exposure()["cortisol"] == 0.0

    stakes.level = 0.9
    for _ in range(30):
        heart._update_existential_pressure()
        now += 1
        assert chemistry.body_exposure()["cortisol"] == pytest.approx(0.4)
    assert norepinephrine.phasic_burst == 0.0
    chemistry.observe_body_exposure(threat=0.6, strain=0.1, rest=0.0, valid_for_s=3)
    assert chemistry.body_exposure()["cortisol"] == pytest.approx(0.44)

    # Recovery removes the assessed survival pressure immediately while the
    # independent body observation keeps its own validity.
    stakes.level = 0.4
    heart._update_existential_pressure()
    assert chemistry.body_exposure()["cortisol"] == pytest.approx(0.4)
    now += 4
    assert chemistry.body_exposure() == {}

    # A discrete event still follows the phasic path. The same persistent
    # exposure can also be re-observed after a gap.
    chemistry.on_threat(0.8)
    assert norepinephrine.phasic_burst > 0.0
    stakes.level = 1.0
    heart._update_existential_pressure()
    assert chemistry.body_exposure()["cortisol"] == pytest.approx(0.6)
    now += 2.1
    assert chemistry.body_exposure() == {}
