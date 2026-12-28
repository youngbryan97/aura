"""In a run, the decisions Aura has queued are written by the run's frames and not by the Mac's clock.

The writing thread wakes every two real seconds, and each write also forgets decisions past the folding window. Two copies
of one saved moment then came apart by how long each replay took (seed 71, 28 December).
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from core.ontogeny import experience
from core.ontogeny.experience import Episode, ExperienceSpine, Provenance
from core.subject.steppable import write_decisions_at

pytestmark = pytest.mark.unit

FRAME_S = 0.03


def _decided(n: int) -> Episode:
    return Episode(
        control_point="which-cup", features={"warmth": float(n)}, decision="blue", options=("blue", "green"),
        decider="test", provenance=Provenance.TEST,
    )


@pytest.fixture
def spine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    made = ExperienceSpine(tmp_path / "experience.db")
    monkeypatch.setattr(experience, "_spine", made)
    yield made
    made.close()


def test_a_run_takes_the_store_off_the_machines_timer(spine: ExperienceSpine) -> None:
    writer = spine._flusher
    assert writer is not None and writer.is_alive()
    write_decisions_at(0, seconds=FRAME_S)
    assert not writer.is_alive()
    assert writer not in threading.enumerate()


def test_what_is_queued_is_written_at_the_same_frames_every_time(spine: ExperienceSpine) -> None:
    def written_at(first: int) -> list[int]:
        frames = []
        for frame in range(first, first + 200):
            spine.record(_decided(frame))
            if write_decisions_at(frame, seconds=FRAME_S):
                frames.append(frame)
        return frames

    once = written_at(0)
    # Two hundred frames of 0.03 s are six seconds, and the thread writes every two.
    assert once == [66, 133, 199]
    assert written_at(0) == once


def test_a_run_before_any_decision_has_nothing_to_write(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experience, "_spine", None)
    assert write_decisions_at(66, seconds=FRAME_S) == 0
