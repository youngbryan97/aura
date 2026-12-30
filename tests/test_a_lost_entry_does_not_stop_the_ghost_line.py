"""One lost file used to stop the record of her continuity for good.

Each entry had two halves on disk: a line in a log, and a body in a folder beside it. The writer reads the last body
before it adds the next entry. With that one file gone it recorded a fault and wrote nothing, then or ever again, and a
restart changed nothing. The closure test found it on seed 109 (29 December 2026): nine of its 72 mixed swaps put the
folder of an earlier moment beside the log of a later one, and the fault reached her core.

An entry is one line now, body and all. A record kept the older way is still read, and goes on past a loss.
"""

from __future__ import annotations

import json
import shutil

import pytest

from core.ghost import ghost_line as module
from core.ghost.ghost_line import GhostLine, SelfDigest, SubstrateFingerprint
from tests.test_ghost_line import as_older_lines


@pytest.fixture()
def faults(monkeypatch) -> list[str]:
    said: list[str] = []
    monkeypatch.setattr(module, "record_degradation", lambda name, exc, **_: said.append(str(exc)))
    return said


@pytest.fixture()
def line(tmp_path):
    one = GhostLine(root=tmp_path / "ghost")
    yield one
    one.close()


def step(line: GhostLine, i: int, name: str = "Aura"):
    me = SelfDigest(name, "values", "essence", continuity_score=0.9, integration=0.5 + i / 1000)
    return line.advance(me, SubstrateFingerprint(model_artifact="stub"), now=1000.0 + 61 * i)


def test_an_entry_is_one_line_with_nothing_beside_it(line, faults) -> None:
    for i in range(3):
        step(line, i)
    assert [path.name for path in line.root.rglob("*") if path.is_file() and path.suffix == ".json"] == []
    assert [record["body"]["seq"] for record in line._chain.last_records(3)] == [0, 1, 2]
    assert line.verify() == (True, [])
    assert faults == []


@pytest.mark.parametrize("log, memory", [("earlier", "later"), ("later", "earlier"), ("earlier", "earlier")])
def test_the_log_and_what_is_in_mind_can_come_from_two_moments(line, faults, tmp_path, log, memory) -> None:
    """Every mix of what is left of the record: the log is the authority, and the next entry is written after its last."""
    for i in range(3):
        step(line, i)
    earlier = GhostLine(root=line.root)
    kept = tmp_path / "log"
    shutil.copy(line._chain.path, kept)
    step(line, 3)
    if log == "earlier":
        shutil.copy(kept, line._chain.path)
    writer = earlier if memory == "earlier" else line
    assert step(writer, 9).seq == (3 if log == "earlier" else 4)
    assert writer.verify() == (True, [])
    assert faults == []
    earlier.close()


def test_a_record_kept_the_older_way_goes_on_in_the_new(line, faults) -> None:
    for i in range(3):
        step(line, i)
    as_older_lines(line)
    again = GhostLine(root=line.root)
    assert again.last_frame.seq == 2
    assert step(again, 3).verdict == "continuous"
    assert [frame.seq for frame in again.recent_frames(4)] == [0, 1, 2, 3]
    assert again.verify() == (True, [])
    assert faults == []
    again.close()


def test_a_lost_file_of_an_older_record_is_said_once_and_the_record_goes_on(line, faults) -> None:
    for i in range(4):
        step(line, i)
    as_older_lines(line)
    line._frame_path(3).unlink()
    again = GhostLine(root=line.root)

    frame = step(again, 4)
    assert frame.seq == 4
    assert "body of entry 3 is lost; judged against entry 2" in frame.notes[0]
    assert len(faults) == 1
    assert [step(again, i).seq for i in range(5, 8)] == [5, 6, 7]
    assert len(faults) == 1, "the loss is said once, not at every entry after it"

    ok, problems = again.verify()
    assert not ok and [problem["seq"] for problem in problems] == [3], "going on doesn't hide what was lost"
    again.close()


def test_an_entry_still_held_in_mind_stands_in_for_its_lost_file(line, faults) -> None:
    for i in range(3):
        step(line, i)
    as_older_lines(line)
    line._frame_path(2).unlink()
    frame = step(line, 3)
    assert "as it was held in mind" in frame.notes[0]
    assert len(faults) == 1


def test_a_changed_self_is_still_seen_across_a_lost_entry(line, faults) -> None:
    for i in range(3):
        step(line, i)
    as_older_lines(line)
    line._frame_path(2).unlink()
    again = GhostLine(root=line.root)
    assert step(again, 3, name="Somebody else").is_discontinuity
    again.close()


def test_with_no_entry_left_to_read_the_thread_is_said_to_be_broken(line, faults) -> None:
    for i in range(2):
        step(line, i)
    as_older_lines(line)
    shutil.rmtree(line.frames_dir)
    again = GhostLine(root=line.root)
    frame = step(again, 2)
    assert frame.is_discontinuity and frame.seq == 2
    assert "no entry before it can be read" in frame.notes[0]
    again.close()


def test_an_edited_entry_still_stops_the_record(line, faults) -> None:
    """A loss can be gone past. A body that says something other than its hash can't."""
    for i in range(2):
        step(line, i)
    first, last = line._chain.path.read_text().splitlines()
    record = json.loads(last)
    record["body"]["cause"] = "somebody wrote here"
    line._chain.path.write_text(first + "\n" + json.dumps(record) + "\n")
    with pytest.raises(RuntimeError, match="failed receipt verification"):
        step(line, 2)
