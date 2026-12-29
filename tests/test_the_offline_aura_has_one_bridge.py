"""The Aura an experiment runs has the bridge its consciousness system started, and no second one.

From 7 September to 28 December bring-up made another. The second one's mesh, chemistry and field took the first one's
places in the container, the first stayed registered as the bridge, and the voice read its field, which stood still.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import core.consciousness.consciousness_bridge as bridge_module
import core.consciousness.system as system_module
import core.service_registration as registration
from core.container import ServiceContainer
from core.subject import organism as subject_organism

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("it_came_up", [True, False])
def test_bring_up_takes_the_bridge_that_is_there(monkeypatch, it_came_up):
    started = SimpleNamespace(_task=None) if it_came_up else None

    class System:
        def __init__(self, orchestrator, *, offline_organism=False) -> None:
            self.bridge = None

        async def start(self) -> None:
            self.bridge = started

    def another(*_args):
        raise AssertionError("a second bridge was made")

    monkeypatch.setattr(system_module, "ConsciousnessSystem", System)
    monkeypatch.setattr(bridge_module, "ConsciousnessBridge", another)
    monkeypatch.setattr(registration, "register_all_services", lambda *a, **k: None)
    monkeypatch.setattr(ServiceContainer, "register_instance", lambda *a, **k: None)
    organism = asyncio.run(subject_organism.bring_up())
    assert organism.bridge is started
    assert ("consciousness_bridge" in organism.up) is it_came_up and ("consciousness_bridge" in organism.down) is not it_came_up
