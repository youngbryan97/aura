"""A part too big for its record is kept whole beside it, packed, and comes back with it.

LIVE 6 December 2026, between 02:17 and 02:59 local, her En Croissant board record was over its bound at each keep: her
worth had grown, the lists that age were already short, and the store let go of the biggest part, "rules (35042) could
not be made smaller and was not kept", twelve times. The rules are how every piece moves. Her next sitting would have
begun not knowing how a piece moves, and nothing else she keeps holds them.
"""
from __future__ import annotations

import json

import pytest

from core.runtime import kept_smaller, what_she_learned
from core.runtime.evidence_ancestry import UNKNOWN_ROOT, note_evidence, observe_evidence

WORLD = "a board of pieces"
AGES = (("worth", "lengths"),)


@pytest.fixture
def kept_in(tmp_path, monkeypatch):
    monkeypatch.setattr(what_she_learned, "_KEPT_IN", tmp_path)
    monkeypatch.setattr(what_she_learned, "_MOST_KEPT", 3_000)
    return tmp_path


def _record() -> dict:
    """Shaped as her board record was that night: rules no list in them may shorten, worth that grew, rounds that age."""
    return {
        "app": "a board",
        "rules": {"start": {f"{r},{c}": [r // 4, str(c)] for r in (0, 1, 6, 7) for c in range(8)},
                  "seen": {str(k): {f"{r},{c}": {"offered": [1, 2, 3]} for r in range(4) for c in range(4)}
                           for k in range(6)}},
        "worth": {"weights": {str(k): [k / 10] * 40 for k in range(6)}, "lengths": [3, 4]},
        "looks": {"kinds": [f"look {n}" for n in range(6)]},
    }


def _parts(directory):
    return sorted(path.name for path in directory.iterdir() if ".part-" in path.name)


def test_the_rules_come_back_whole_and_the_record_keeps_its_bound(kept_in, caplog) -> None:
    record = _record()
    assert len(json.dumps(record)) > what_she_learned._MOST_KEPT
    with caplog.at_level("INFO", logger=what_she_learned.logger.name):
        assert what_she_learned.remember(WORLD, record, lists_that_age=AGES)
    assert what_she_learned.recall(WORLD) == {**record, "_lists_that_age": [list(age) for age in AGES]}
    assert len((kept_in / f"{what_she_learned.named(WORLD)}.json").read_text()) <= what_she_learned._MOST_KEPT
    assert "rules (" in caplog.text and "kept beside" in caplog.text
    assert "was not kept" not in caplog.text


def test_a_part_kept_beside_is_packed_and_named_for_what_it_holds(kept_in) -> None:
    record = _record()
    assert what_she_learned.remember(WORLD, record, lists_that_age=AGES)
    (name,) = _parts(kept_in)
    kept = (kept_in / name).read_bytes()
    assert len(kept) < len(json.dumps(record["rules"])) / 4
    assert json.loads(kept_smaller.as_it_was(kept)) == record["rules"]


def test_a_small_record_is_packed_in_little_room_and_to_the_same_bytes() -> None:
    """LIVE 12 December 2026 each record saved, however small, had 673 MB made ready to look back over."""
    import lzma
    import tracemalloc

    for data in (json.dumps(_record()).encode(), b"\x07" * 70_000, b"one"):
        tracemalloc.start()
        kept = kept_smaller.smaller(data)
        most = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert kept_smaller.as_it_was(kept) == data and most < 16 * 2 ** 20, most
        assert len(kept_smaller._lzma_packed(data)) == len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))


def test_a_part_that_fits_again_lets_go_of_its_file(kept_in) -> None:
    assert what_she_learned.remember(WORLD, _record(), lists_that_age=AGES)
    assert _parts(kept_in)
    smaller = {**_record(), "rules": {"start": {"0,0": [0, "0"]}}}
    assert what_she_learned.remember(WORLD, smaller, lists_that_age=AGES)
    assert _parts(kept_in) == []
    assert what_she_learned.recall(WORLD)["rules"] == smaller["rules"]


def test_a_changed_part_is_a_new_file_and_the_old_one_goes(kept_in) -> None:
    assert what_she_learned.remember(WORLD, _record(), lists_that_age=AGES)
    first = _parts(kept_in)
    changed = _record()
    changed["rules"]["start"]["0,0"] = [1, "5"]
    assert what_she_learned.remember(WORLD, changed, lists_that_age=AGES)
    second = _parts(kept_in)
    assert len(second) == 1 and second != first
    assert what_she_learned.recall(WORLD)["rules"] == changed["rules"]


def test_a_part_whose_file_is_lost_or_damaged_is_left_out_and_said(kept_in, monkeypatch) -> None:
    said = []
    monkeypatch.setattr(what_she_learned, "record_degradation", lambda *args, **kw: said.append(kw.get("action")))
    assert what_she_learned.remember(WORLD, _record(), lists_that_age=AGES)
    assert what_she_learned.recall(WORLD)["rules"] == _record()["rules"]
    (name,) = _parts(kept_in)
    (kept_in / name).write_bytes(kept_smaller.smaller(json.dumps({"start": {}}).encode()))
    back = what_she_learned.recall(WORLD)
    assert "rules" not in back, "a part that does not hold what its name says reached a reader"
    assert back["looks"] == _record()["looks"] and said and "rules" in said[0]
    (kept_in / name).unlink()
    assert "rules" not in what_she_learned.recall(WORLD)


def test_recall_cache_bounds_total_reassembled_size(kept_in, monkeypatch):
    cached = {}
    record = {"program": "abcdefghij" * 150}
    limit = len(json.dumps(record))
    monkeypatch.setattr(what_she_learned, "_RECALLED", cached)
    monkeypatch.setattr(what_she_learned, "_RECALL_BODY_LIMIT", limit)
    for world in ("first", "second"):
        assert what_she_learned.remember(world, record)
        assert what_she_learned.recall(world) == record
        assert len(cached) == 1
    assert next(iter(cached))[0].endswith("/second.json")
    large = {"program": "abcdefghij" * 600}
    assert what_she_learned.remember("larger", large)
    assert what_she_learned.recall("larger") == large
    assert next(iter(cached))[0].endswith("/second.json")


def test_the_evidence_a_record_rests_on_survives_its_parts_kept_beside(kept_in) -> None:
    with observe_evidence():
        note_evidence(frozenset({"a game she played"}))
        assert what_she_learned.remember(WORLD, _record(), lists_that_age=AGES)
    with observe_evidence() as reads:
        what_she_learned.recall(WORLD)
    assert "a game she played" in reads.snapshot() and UNKNOWN_ROOT not in reads.snapshot()


def test_a_copy_kept_as_it_held_and_put_back_carries_its_parts(kept_in) -> None:
    record = _record()
    assert what_she_learned.remember(WORLD, record, lists_that_age=AGES)
    assert what_she_learned.keep_as_it_held(WORLD)
    assert what_she_learned.as_it_held(WORLD)["rules"] == record["rules"]
    assert what_she_learned.remember(WORLD, {"app": "a board"})
    assert what_she_learned.put_back_as_it_held(WORLD)
    assert what_she_learned.recall(WORLD)["rules"] == record["rules"]


def test_what_a_record_says_nothing_of_is_read_in_its_parts_too(kept_in) -> None:
    assert what_she_learned.remember(WORLD, _record(), lists_that_age=AGES)
    assert not what_she_learned.says_nothing_of(WORLD, "offered"), "a field inside a part kept beside was missed"
    assert what_she_learned.says_nothing_of(WORLD, "nothing like this")


def test_forgetting_a_record_forgets_its_parts(kept_in) -> None:
    assert what_she_learned.remember(WORLD, _record(), lists_that_age=AGES)
    assert what_she_learned.forget(WORLD)
    assert _parts(kept_in) == [] and what_she_learned.recall(WORLD) == {}


def test_a_value_of_the_callers_own_that_looks_like_a_mark_is_left_alone(kept_in) -> None:
    record = {"note": {"_kept_beside": "part-0123456789abcdef"}}
    assert what_she_learned.remember(WORLD, record)
    assert what_she_learned.recall(WORLD) == record


def test_a_part_name_is_not_a_callers_to_keep_beside(kept_in) -> None:
    assert not what_she_learned.remember_beside(WORLD, "part-rules-0123456789abcdef", b"numbers")


def test_what_is_kept_beside_by_a_caller_is_packed_and_comes_back_exactly(kept_in) -> None:
    payload = json.dumps({"positions": [[n % 7] * 8 for n in range(400)]}).encode()
    with observe_evidence():
        note_evidence(frozenset({"a game she played"}))
        assert what_she_learned.remember_beside(WORLD, "positions", payload)
    assert (kept_in / f"{what_she_learned.named(WORLD)}.positions").stat().st_size < len(payload) / 4
    assert what_she_learned.recall_beside(WORLD, "positions") == payload


def test_what_was_kept_beside_before_packing_reads_unchanged(kept_in) -> None:
    (kept_in / f"{what_she_learned.named(WORLD)}.positions").write_bytes(b"PK\x03\x04 kept before")
    assert what_she_learned.recall_beside(WORLD, "positions") == b"PK\x03\x04 kept before"


def test_the_registered_invariant() -> None:
    assert what_she_learned._a_record_too_big_loses_no_part() == ()


def test_what_is_kept_already_is_not_written_again(kept_in) -> None:
    """Every round of practice keeps all she has of a board, and what a better one taught her there runs to tens of
    megabytes, which most rounds change nothing of."""
    data = b"what a better one said of each position " * 400
    path = kept_in / f"{what_she_learned.named(WORLD)}.taught"
    for how in ({}, {"packed_already": True}):
        assert what_she_learned.remember_beside(WORLD, "taught", data, **how)
        written = path.stat()
        assert what_she_learned.remember_beside(WORLD, "taught", data, **how)
        assert (path.stat().st_ino, path.stat().st_mtime_ns) == (written.st_ino, written.st_mtime_ns)
        assert what_she_learned.recall_beside(WORLD, "taught") == data
        # Something else of the same length is written.
        assert what_she_learned.remember_beside(WORLD, "taught", data[::-1], **how)
        assert what_she_learned.recall_beside(WORLD, "taught") == data[::-1]


def test_what_its_caller_packed_is_kept_as_it_is(kept_in) -> None:
    data = bytes(range(256)) * 300
    path = kept_in / f"{what_she_learned.named(WORLD)}.taught"
    assert what_she_learned.remember_beside(WORLD, "taught", data, packed_already=True)
    assert path.read_bytes() == data and what_she_learned.recall_beside(WORLD, "taught") == data
    # What begins as something kept smaller here does would be read back as that: it is packed after all.
    packed = kept_smaller.smaller(b"a" * 5000)
    assert what_she_learned.remember_beside(WORLD, "taught", packed, packed_already=True)
    assert what_she_learned.recall_beside(WORLD, "taught") == packed
