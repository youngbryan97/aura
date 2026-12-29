"""The voice and the choice of lane read the chemistry that is running, from a real chemistry and not a stand-in."""

from __future__ import annotations

import pytest

from core.consciousness.neurochemical_system import NeurochemicalSystem
from core.container import ServiceContainer
from core.voice.substrate_voice_engine import _extract_neurochemicals

pytestmark = pytest.mark.unit


def test_a_surge_reaches_the_voice(monkeypatch):
    chemistry = NeurochemicalSystem()
    monkeypatch.setattr(
        ServiceContainer, "get", classmethod(lambda cls, name, default=None: chemistry if name == "neurochemical_system" else default)
    )
    before = _extract_neurochemicals()
    assert set(before) == set(chemistry.chemicals) and len(before) >= 8
    chemistry.chemicals["dopamine"].surge(0.4)
    after = _extract_neurochemicals()
    assert after["dopamine"] > before["dopamine"] and after["dopamine"] == chemistry.chemicals["dopamine"].effective


def test_without_a_chemistry_there_is_no_reading(monkeypatch):
    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: default))
    assert _extract_neurochemicals() == {}
