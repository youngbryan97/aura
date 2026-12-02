"""What was said at a time she was asked never to read again is not read, and where that cannot be told nothing is
(core/runtime/what_is_not_to_be_read.py). Everything said here is made up."""
from __future__ import annotations

import json
import sqlite3

import pytest

from core.runtime import state_ownership
from core.runtime.what_is_not_to_be_read import (
    CannotTellError,
    in_a_time_not_to_be_read,
    may_be_read,
    times_not_to_be_read,
)

pytestmark = pytest.mark.unit

FROM, UNTIL = 2000.0, 3000.0


@pytest.fixture
def record(monkeypatch, tmp_path):
    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path)
    path = tmp_path / "self" / "not_to_be_read.json"
    path.parent.mkdir()
    return path


def test_with_no_record_everything_may_be_read_and_with_one_all_but_those_times(record) -> None:
    assert times_not_to_be_read() == () and may_be_read(None) and may_be_read(FROM)
    record.write_text(json.dumps([{"from": FROM, "until": UNTIL, "why": "asked"}]))
    assert [may_be_read(at) for at in (FROM - 1, FROM, UNTIL - 1, UNTIL)] == [True, False, False, True]


@pytest.mark.parametrize("at", [None, 0.0, -5.0, float("nan"), float("inf")])
def test_what_has_no_time_anybody_can_tell_may_be_from_one_of_them(record, at) -> None:
    record.write_text(json.dumps([{"from": FROM, "until": UNTIL}]))
    assert may_be_read(at) is False


@pytest.mark.parametrize("kept", ["", "{", "{}", "null", '"2000"', "[5]", '[{"from": 2000}]', '[{"from": "then", "until": 3000}]',
                                  '[{"from": 3000, "until": 2000}]', '[{"from": NaN, "until": 3000}]',
                                  '[{"from": 2000, "until": 3000}, {"until": 9000}]'])
def test_where_the_record_cannot_be_told_nothing_may_be_read(record, kept) -> None:
    record.write_text(kept)
    with pytest.raises(CannotTellError):
        times_not_to_be_read()
    with pytest.raises(CannotTellError):
        in_a_time_not_to_be_read("at")
    assert not any(may_be_read(at) for at in (None, 1.0, FROM, 9e9))


def test_a_record_that_is_there_and_cannot_be_opened_is_not_one_with_nothing_in_it(record) -> None:
    record.mkdir()
    with pytest.raises(CannotTellError):
        times_not_to_be_read()
    assert may_be_read(1.0) is False


def test_a_query_leaves_out_what_those_rows_hold_by_the_same_rule(record) -> None:
    record.write_text(json.dumps([{"from": FROM, "until": UNTIL}, {"from": 5000, "until": 6000}]))
    unread, times = in_a_time_not_to_be_read("at")
    ats = [FROM - 1, FROM, UNTIL - 1, UNTIL, 4999, 5500.5, 6000, None, 0, -1, "when", b"\x00"]
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE said (n INTEGER, at)")
    con.executemany("INSERT INTO said VALUES (?, ?)", list(enumerate(ats)))
    came = dict(con.execute(f"SELECT n, {unread} FROM said", times).fetchall())
    for n, at in enumerate(ats):
        told = at if isinstance(at, (int, float)) else None
        assert bool(came[n]) is not may_be_read(told), at
    con.close()


def _history(tmp_path, monkeypatch, said):
    from core.conversation.persistence import ConversationPersistence

    store = ConversationPersistence(db_path=tmp_path / "conversations.db")
    monkeypatch.setattr("core.conversation.persistence.ConversationPersistence", lambda *a, **k: store)
    session = store.start_session()
    with store._connect() as con:
        for n, (role, text, at) in enumerate(said):
            con.execute("INSERT INTO turns (id, session_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                        (f"t{n}", session, role, text, at))
    return store


def test_what_was_said_then_never_leaves_her_store_and_nothing_is_joined_across_it(record, tmp_path, monkeypatch) -> None:
    from core.self import what_she_holds_over_time as held

    record.write_text(json.dumps([{"from": FROM, "until": UNTIL}]))
    store = _history(tmp_path, monkeypatch, [
        ("user", "Do limpets go home?", 1000.0), ("aura", "They do.", 1005.0),
        ("user", "And barnacles?", 1990.0),
        ("user", "SAID THEN, ASKED", 2100.0), ("aura", "SAID THEN, ANSWERED", 2105.0),
        ("aura", "They stay put.", 3001.0),
        ("user", "Do crabs?", 4000.0), ("aura", "Not as such.", 4005.0)])
    came: list[object] = []
    connect = store._connect

    class Seen:
        """Her store, with every value any query of it gives back kept."""

        def __init__(self, con):
            self.con = con

        def __enter__(self):
            self.con.__enter__()
            return self

        def __exit__(self, *exc):
            return self.con.__exit__(*exc)

        def __getattr__(self, name):
            return getattr(self.con, name)

        def execute(self, *asked):
            rows = self.con.execute(*asked).fetchall()
            came.extend(value for row in rows for value in tuple(row))
            return type("Rows", (), {"fetchall": lambda _self: rows})()

    monkeypatch.setattr(store, "_connect", lambda: Seen(connect()))
    exchanges = held._her_exchanges()
    assert [(asked, answered) for asked, answered, _who, _at in exchanges] == [
        ("Do limpets go home?", "They do."), ("Do crabs?", "Not as such.")]
    assert came and not any("SAID THEN" in str(value) for value in came)


def test_where_the_record_cannot_be_told_her_history_is_not_opened(record, tmp_path, monkeypatch) -> None:
    from core.self import what_she_holds_over_time as held

    record.write_text("{")
    opened: list[int] = []
    monkeypatch.setattr("core.conversation.persistence.ConversationPersistence", lambda *a, **k: opened.append(1))
    with pytest.raises(CannotTellError):
        held._her_exchanges()
    assert opened == []
