"""The interior's channels are written as it stands when it is registered at boot, before any event reaches it
(core/interiority/telemetry.py ``at_rest``).

LIVE 6 December 2026, at each of six boots in one log, the verifier said all seven were "declared but has never been
written": they are written on each tick, a tick comes of an event, and the verifier looks at boot. Written when the service
was registered, they were said to be silent again at the next boot: the service is registered after the verifier looks. So
they are written as well where the package declares them.
"""
from __future__ import annotations

import inspect
import subprocess
import sys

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


def test_no_channel_of_the_interior_is_silent_once_the_package_is_imported_and_before_its_service_is_up():
    """In a process of its own, as at boot: the package imported, its service not registered. Nothing of the interior is
    made to write them: a receptor bank made as the package is imported is one no test empties, and one test handed its
    bank to the next (tests/test_a_test_leaves_nothing_for_the_next.py)."""
    said = subprocess.run(
        [sys.executable, "-c", "import core.interiority; from core.fsw.telemetry_dictionary import telemetry_report; "
         "from core.interiority import receptors; "
         "print(sorted(c for c in telemetry_report()['silent_channels'] if c.startswith('interiority.')), receptors._BANK is None)"],
        capture_output=True, text=True, timeout=120, check=True)
    assert said.stdout.strip().splitlines()[-1] == "[] True", said.stdout + said.stderr
