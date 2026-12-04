"""Continuity across a session that is still running, and one that died.

Two defects this covers.

A consumer that guards its load with `if _record is None` never stops asking
when there is no record to find, so a run with no prior session re-read the
directory and re-announced the first awakening on every cycle. One campaign
logged it 7,886 times.

And the record was written only on graceful shutdown, although the method that
writes it has said since it was written that it should also be written
periodically. A session that crashed, or one that simply never stopped, left
nothing behind at all.
"""

from __future__ import annotations

import logging

import pytest

from core.continuity import ContinuityEngine


def test_a_missing_record_is_answered_once(monkeypatch, tmp_path, caplog) -> None:
    """The look happens once; the answer is remembered, absence included."""
    path = tmp_path / "continuity.json"
    looks = {"count": 0}

    def _path() -> object:
        looks["count"] += 1
        return path

    monkeypatch.setattr("core.continuity._get_continuity_path", _path)
    engine = ContinuityEngine()
    with caplog.at_level(logging.INFO, logger="core.continuity"):
        for _ in range(50):
            assert engine.load() is None
    assert looks["count"] == 1, "the directory was read more than once"
    announcements = [r for r in caplog.records if "First awakening" in r.getMessage()]
    assert len(announcements) == 1, f"announced {len(announcements)} times"


def test_a_forced_load_looks_again(monkeypatch, tmp_path) -> None:
    """The caller that has reason to think the file changed can still ask."""
    path = tmp_path / "continuity.json"
    looks = {"count": 0}

    def _path() -> object:
        looks["count"] += 1
        return path

    monkeypatch.setattr("core.continuity._get_continuity_path", _path)
    engine = ContinuityEngine()
    engine.load()
    engine.load(force=True)
    assert looks["count"] == 2


def test_a_checkpoint_is_not_a_clean_shutdown() -> None:
    """A record written mid-session says the session was alive, not that it stopped."""
    from core.soma.source_body import SourceBodyAwareness as SourceBody

    assert "checkpoint" not in SourceBody._CLEAN_SHUTDOWN_REASONS
    assert "graceful" in SourceBody._CLEAN_SHUTDOWN_REASONS


@pytest.mark.asyncio
async def test_the_metabolic_cycle_checkpoints_continuity(monkeypatch) -> None:
    """The periodic save the contract named is actually called, and rate limited."""
    from core.coordinators.metabolic_coordinator import MetabolicCoordinator

    saved: list[str] = []

    class _Engine:
        def save(self, reason: str = "graceful", **_: object) -> None:
            saved.append(reason)

    monkeypatch.setattr("core.continuity.get_continuity", lambda: _Engine())
    coordinator = MetabolicCoordinator.__new__(MetabolicCoordinator)
    await coordinator._continuity_checkpoint()
    assert saved == ["checkpoint"], "the first cycle left no record"
    await coordinator._continuity_checkpoint()
    assert saved == ["checkpoint"], "it wrote again inside its own interval"


@pytest.mark.asyncio
async def test_a_failed_checkpoint_is_recorded_not_swallowed(monkeypatch) -> None:
    from core.coordinators.metabolic_coordinator import MetabolicCoordinator

    noted: list[str] = []

    class _Engine:
        def save(self, **_: object) -> None:
            raise RuntimeError("no disk")

    monkeypatch.setattr("core.continuity.get_continuity", lambda: _Engine())
    monkeypatch.setattr(
        "core.coordinators.metabolic_coordinator.record_degradation",
        lambda subsystem, exc, **kw: noted.append(subsystem),
    )
    coordinator = MetabolicCoordinator.__new__(MetabolicCoordinator)
    await coordinator._continuity_checkpoint()
    assert noted == ["continuity"]


def test_checkpoints_replace_the_current_runs_contribution(monkeypatch, tmp_path):
    import json
    import time

    from core import continuity
    from core.brain.present_moment import _continuity_line
    from core.self.lifetime import read_lifetime

    path = tmp_path / "continuity.json"
    path.write_text(json.dumps({
        "last_shutdown": time.time() - 600,
        "last_shutdown_reason": "checkpoint",
        "total_uptime_seconds": 120_000_000.0,
        "session_count": 27_000,
        "last_conversation_summary": "",
        "identity_hash": "",
    }))
    monkeypatch.setattr(continuity, "_CONTINUITY_PATH", path)
    path.with_name(".continuity_hmac.key").write_bytes(b"x" * 32)
    monkeypatch.setattr(
        continuity, "_persist_continuity_record",
        lambda target, record, source: target.write_text(json.dumps(continuity._signed_record_payload(record))),
    )

    first = ContinuityEngine()
    first.load()
    prior = first.prior_run
    assert prior is not None and prior.checkpoint
    monkeypatch.setattr(continuity, "get_continuity", lambda: first)
    assert "record from an earlier run" in _continuity_line()
    assert "was 10 minutes before this start" in _continuity_line()
    assert "27,000" not in _continuity_line()
    first_context = first.get_waking_context()
    assert "stop information could not be verified" in first_context

    first._boot_monotonic -= 300
    first.save(reason="checkpoint", current_objective="Finish the durable artifact")
    first.load(force=True)
    first._boot_monotonic -= 300
    first.save(reason="checkpoint")
    first._boot_monotonic -= 40
    first.save(current_objective="Finish the durable artifact")
    measured = read_lifetime(path)
    assert measured is not None and measured.accounting_started_at is not None
    assert first.prior_run is prior
    assert first.get_waking_context() == first_context
    assert measured.session_count == 1
    assert measured.total_uptime_s == pytest.approx(640, abs=2)

    next_run = ContinuityEngine()
    monkeypatch.setattr(continuity, "get_continuity", lambda: next_run)
    from core.soma.source_body import SourceBodyAwareness

    body = SourceBodyAwareness.__new__(SourceBodyAwareness)

    assert "across 1 earlier run." in _continuity_line()
    assert "Finish the durable artifact" in next_run.get_waking_context()
    assert body._recorded_clean_shutdown()
    next_run._boot_monotonic -= 20
    next_run.save(reason="checkpoint", current_objective="Review the next artifact")
    next_run.load(force=True)
    assert "Finish the durable artifact" in next_run.get_waking_context()
    assert "Review the next artifact" not in next_run.get_waking_context()
    assert body._recorded_clean_shutdown()
    after = read_lifetime(path)
    assert after is not None
    assert after.accounting_started_at == measured.accounting_started_at
    assert after.session_count == 2
    assert after.total_uptime_s == pytest.approx(measured.total_uptime_s + 20, abs=2)


def test_a_first_run_keeps_its_startup_reading_after_its_initial_checkpoint(monkeypatch, tmp_path):
    from core import continuity

    monkeypatch.setattr(continuity, "_CONTINUITY_PATH", tmp_path / "continuity.json")
    monkeypatch.setattr(continuity, "_persist_continuity_record", lambda *args: None)
    engine = ContinuityEngine()
    engine.save(reason="checkpoint")
    assert engine.load() is not None
    assert engine.is_first_boot
    assert engine.get_waking_context() == "No earlier runtime record was available at startup."
