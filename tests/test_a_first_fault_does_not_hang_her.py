"""The first fault of a process can be reported while her settings are still loading."""

from __future__ import annotations

import threading

from core.resilience import fault_evidence


def test_a_fault_reported_while_the_store_is_being_found_does_not_wait_for_itself(monkeypatch, tmp_path):
    """Finding where faults are kept loads her settings, and loading them can report a fault of its own.

    Both asked for the store. The first held its lock while it loaded the
    settings, so the second waited for it forever, on the same thread.
    """
    kept = tmp_path / "fault_evidence.json"
    reported: list[object] = []

    def settings_that_report_a_fault():
        if not reported:
            reported.append(None)
            reported.append(fault_evidence.get_fault_evidence_store())
        return kept

    monkeypatch.setattr(fault_evidence, "_store", None)
    monkeypatch.setattr(fault_evidence, "default_evidence_path", settings_that_report_a_fault)
    opened: list[object] = []
    first = threading.Thread(target=lambda: opened.append(fault_evidence.get_fault_evidence_store()), daemon=True)
    first.start()
    first.join(10)
    assert opened and opened[0] is reported[1] is fault_evidence.get_fault_evidence_store()
