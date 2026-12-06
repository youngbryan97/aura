"""The interior's channels are written as it stands when it is registered at boot, before any event reaches it
(core/interiority/telemetry.py ``at_rest``).

LIVE 6 December 2026, at each of six boots in one log, the verifier said all seven were "declared but has never been
written": they are written on each tick, a tick comes of an event, and the verifier looks at boot.
"""
from __future__ import annotations

import inspect

from core.interiority import service as interiority_service
from core.interiority import telemetry
from core.interiority.service import InteriorityService

_CHANNELS = ("interiority.faculties_fired", "interiority.declines", "interiority.tendency_conflict",
             "interiority.transmission_fidelity", "interiority.hard_constraints", "interiority.retention_claims",
             "interiority.worst_tolerance")


def test_each_channel_of_the_interior_is_written_before_anything_reaches_it(monkeypatch):
    written: dict[str, object] = {}
    import core.fsw.telemetry_dictionary as dictionary

    monkeypatch.setattr(dictionary, "write", lambda name, value: written.__setitem__(name, value))
    telemetry.at_rest(InteriorityService())
    assert set(written) == set(_CHANNELS), sorted(written)
    assert written["interiority.faculties_fired"] == 0 and written["interiority.hard_constraints"] == 0
    assert written["interiority.transmission_fidelity"] == 1.0


def test_every_channel_it_writes_at_rest_is_one_it_declares():
    from core.fsw.telemetry_dictionary import get_telemetry

    declared = {entry["name"] for entry in get_telemetry().dictionary()["channels"]}
    assert set(_CHANNELS) <= declared


def test_registering_it_writes_them():
    assert "_telemetry.at_rest(service)" in inspect.getsource(interiority_service.register_interiority)
