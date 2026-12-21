"""A record too long to keep is made shorter, not thrown away.

Live, 2026-09-18: "what she learned about '2048-game' is too big to keep
(124122)" at the end of an eighty-eight-move run, and the next run began from
what the run before that had known. The longest list loses its older half
until the record fits, because these are records appended as she goes. A part
no list in it can shorten enough is kept whole beside the record, and comes
back with it.
"""

from __future__ import annotations

import json

import pytest

from core.runtime import what_she_learned


@pytest.fixture
def kept_in(tmp_path, monkeypatch):
    monkeypatch.setattr(what_she_learned, "_KEPT_IN", tmp_path)
    return tmp_path


def test_a_long_record_is_kept_with_its_newest_part(kept_in, monkeypatch):
    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", 2_000)
    record = {"moves": {"record": [f"pair {i}" for i in range(400)]}, "rule": "slides and combines"}
    assert what_she_learned.remember("a board", record) is True
    back = what_she_learned.recall("a board")
    assert back["rule"] == "slides and combines"
    kept = back["moves"]["record"]
    assert kept and kept[-1] == "pair 399"
    assert "pair 0" not in kept
    assert len(json.dumps(back)) <= 2_000


def test_short_lists_are_never_cut_to_make_room(kept_in, monkeypatch):
    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", 200)
    record = {"down_at": [0.1, 0.2, 0.3, 0.4], "note": "x" * 400}
    assert what_she_learned.remember("a board", record) is True
    back = what_she_learned.recall("a board")
    assert back["down_at"] == [0.1, 0.2, 0.3, 0.4]
    assert back["note"] == "x" * 400, "a part too big for the record is kept beside it"


def test_a_part_that_cannot_be_shortened_is_kept_beside_and_the_rest_in_the_record(kept_in, monkeypatch, caplog):
    """Live, 26 Sep: "too big to keep (1364611)" at the end of the run that
    reached 2048, and everything else it had learned went with it. Then the
    part was let go instead, and on 6 December 2026 that was her board's rules."""
    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", 2_000)
    record = {
        "places": {f"{x},{y}": x * y for x in range(40) for y in range(40)},
        "moves": {"right": {"slides and combines": 40}},
        "lattice": {"down_at": [0.3, 0.45, 0.6, 0.75]},
    }
    with caplog.at_level("INFO", logger=what_she_learned.logger.name):
        assert what_she_learned.remember("a board", record) is True
    back = what_she_learned.recall("a board")
    assert back["moves"] == record["moves"] and back["lattice"] == record["lattice"]
    assert back["places"] == record["places"]
    assert len(next(kept_in.glob("*.json")).read_text()) <= 2_000
    assert "places (" in caplog.text and "kept beside" in caplog.text, "what was kept beside is named"


def test_no_history_is_shortened_for_a_part_that_shortening_cannot_fit(kept_in, monkeypatch, caplog):
    """LIVE 21 December 2026: how long her games run, four hundred lengths, came back as seven after every game."""
    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", 2_000)
    ages = (("worth", "lengths"), ("rounds",))
    record = {"worth": {"lengths": list(range(100, 400)), "trial": {str(n): n for n in range(900)}},
              "rounds": list(range(50)), "note": "as it was"}
    with caplog.at_level("INFO", logger=what_she_learned.logger.name):
        assert what_she_learned.remember("a board", record, lists_that_age=ages) is True
    back = what_she_learned.recall("a board")
    assert {name: back[name] for name in record} == record and "lost its oldest" not in caplog.text
    # A history does not grow for ever in a part kept beside: it holds as much as a record does, its newest.
    record["worth"]["lengths"] = list(range(100, 999)) * 4
    assert what_she_learned.remember("a board", record, lists_that_age=ages) is True
    kept = what_she_learned.recall("a board")["worth"]["lengths"]
    assert len(json.dumps(kept)) <= 2_000 and kept == record["worth"]["lengths"][-len(kept):] and len(kept) > 200
    # And where shortening does fit the record, it is shortened as before.
    record = {"rounds": list(range(2_000)), "worth": {"trial": {"1": 1}, "lengths": [4, 5]}, "note": "as it was"}
    assert what_she_learned.remember("a board", record, lists_that_age=ages) is True
    back = what_she_learned.recall("a board")
    assert back["worth"] == record["worth"] and back["rounds"][-1] == 1_999 and 7 < len(back["rounds"]) < 2_000


def test_recall_reopens_a_revision_when_its_sidecars_were_retired(kept_in, monkeypatch):
    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", 200)
    old, new = {"revision": 1, "note": "x" * 400}, {"revision": 2, "note": "y" * 400}
    assert what_she_learned.remember("shared", old)
    [previous_part] = kept_in.glob("shared.part-*")
    contents = what_she_learned._record_contents
    observed = []

    def concurrently_replace(header, key, directory, **options):
        observed.append(header["revision"])
        if header["revision"] == 1:
            assert what_she_learned.remember("shared", new)
            assert not previous_part.exists()
        return contents(header, key, directory, **options)

    degraded = []
    monkeypatch.setattr(what_she_learned, "_record_contents", concurrently_replace)
    monkeypatch.setattr(what_she_learned, "record_degradation", lambda *args, **kwargs: degraded.append(args))
    assert what_she_learned.recall("shared") == new
    assert what_she_learned.recall("shared") == new
    assert observed == [1, 2] and not degraded


def test_a_repaired_sidecar_is_recalled_without_rewriting_the_header(kept_in, monkeypatch):
    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", 200)
    record = {"note": "x" * 400, "revision": 1}
    assert what_she_learned.remember("shared", record)
    [part] = kept_in.glob("shared.part-*")
    original = part.read_bytes()
    part.unlink()
    assert what_she_learned.recall("shared") == {"revision": 1}
    part.write_bytes(original)
    assert what_she_learned.recall("shared") == record


def test_verified_snapshot_reopens_when_its_parts_were_retired(kept_in, monkeypatch):
    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", 200)
    old, new = {"revision": 1, "note": "x" * 400}, {"revision": 2, "note": "y" * 400}
    assert what_she_learned.remember("shared", old)
    assert what_she_learned.keep_as_it_held("shared")
    assert what_she_learned.remember("shared", new)
    [previous_part] = (kept_in / what_she_learned._HELD).glob("shared.part-*")
    contents = what_she_learned._record_contents
    received = []

    def replace_snapshot(header, key, directory, **options):
        received.append(header["revision"])
        if header["revision"] == 1:
            assert what_she_learned.keep_as_it_held("shared")
            assert not previous_part.exists()
        return contents(header, key, directory, **options)

    monkeypatch.setattr(what_she_learned, "_record_contents", replace_snapshot)
    assert what_she_learned.as_it_held("shared") == new
    assert received == [1, 2]


def test_retiring_a_record_cannot_remove_the_next_records_parts(kept_in, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    from threading import Event

    from core.runtime.file_write_gateway import get_file_write_gateway

    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", 200)
    original = {"revision": 1, "note": "x" * 400}
    replacement = {"revision": 2, "note": "y" * 400}
    assert what_she_learned.remember("shared", original)
    gateway = get_file_write_gateway()
    delete = gateway.delete_file
    header_retired = Event()
    allow_retirement = Event()
    writer_started = Event()

    def retire(path, **options):
        removed = delete(path, **options)
        if path.name == "shared.json":
            header_retired.set()
            assert allow_retirement.wait(3)
        return removed

    def remember():
        writer_started.set()
        return what_she_learned.remember("shared", replacement)

    monkeypatch.setattr(gateway, "delete_file", retire)
    with ThreadPoolExecutor(max_workers=2) as pool:
        retirement = pool.submit(what_she_learned.forget, "shared")
        try:
            assert header_retired.wait(2)
            write = pool.submit(remember)
            assert writer_started.wait(2)
            with pytest.raises(TimeoutError):
                write.result(timeout=0.1)
        finally:
            allow_retirement.set()
        assert retirement.result(timeout=2)
        assert write.result(timeout=2)
    assert what_she_learned.recall("shared") == replacement
    assert len(list(kept_in.glob("shared.part-*"))) == 1


def test_a_binary_attachment_cannot_replace_its_record_header(kept_in):
    assert what_she_learned.remember("shared", {"revision": 1})
    assert what_she_learned.remember_beside("shared", "json", b"attachment") is False
    assert what_she_learned.recall("shared") == {"revision": 1}
