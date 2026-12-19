"""An idea of hers tried where the part it is about can try it, with what she foresaw kept before and what came of it
kept after (core/agency/what_she_imagines.py, F26)."""
from __future__ import annotations

import asyncio
import json
import random
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from core.agency import what_she_imagines as imagining
from core.agency.what_she_imagines import Imagined, Trying
from core.knowledge.local_corpus import LocalCorpusStore

WINDOW = ((1_000.0, 2_000.0),)
#: Her knowledge graph: a spark, what an idea joins to it, and six other things she holds.
NODES = {"spark": "tidal pool", "joined": "sea anemone", "o1": "railway timetable", "o2": "violin bow",
         "o3": "tax return", "o4": "snow tyre", "o5": "chess clock", "o6": "garden hose"}


def _graph(path, kept_at=None) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE knowledge (id TEXT, content TEXT, type TEXT, created_at REAL, metadata TEXT)")
        conn.execute("CREATE TABLE relationships (from_id TEXT, relation_type TEXT, to_id TEXT, created_at REAL)")
        conn.executemany("INSERT INTO knowledge VALUES (?, ?, 'concept', ?, '{}')",
                         [(key, words, (kept_at or {}).get(key, 3_000.0)) for key, words in NODES.items()])
        conn.executemany("INSERT INTO relationships VALUES (?, 'associated_with', ?, 3000.0)",
                         [("spark", "o1"), ("joined", "o2"), *[(f"o{i}", f"o{i + 1}") for i in range(1, 6)]])
        conn.commit()


def _library(path) -> LocalCorpusStore:
    store = LocalCorpusStore(path)
    # The spark is written of beside what the idea joins to it far more often than beside anything else.
    docs = [(f"shore {i}", "A tidal pool at low water holds a sea anemone and small crabs.", "wikipedia") for i in range(6)]
    docs += [(f"thing {key}", f"A {words} is a thing of its own.", "wikipedia") for key, words in NODES.items()]
    docs += [(f"walk {key}", f"Past the tidal pool someone left a {words}.", "wikipedia") for key, words in NODES.items()
             if key.startswith("o")]
    store.add_documents(docs)
    return store


@pytest.fixture
def hers(tmp_path, monkeypatch):
    db, library = tmp_path / "knowledge.db", _library(tmp_path / "corpus.db")
    _graph(db)
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(imagining, "_knowledge_db", lambda: db)
    monkeypatch.setattr(imagining, "_library", lambda: library)
    monkeypatch.setattr(imagining, "_times", lambda: WINDOW)
    return db


def _kept(part: str = "knowledge", joined: str = "joined") -> dict:
    return {"spark": [part, "spark"], "proposes": [["associated_with", joined]], "drops": [], "ways": ["remembered"],
            "reached": [1], "holds": 0.6, "chance": 0.2}


def test_the_library_counts_the_documents_that_hold_every_phrase_as_written(tmp_path):
    store = _library(tmp_path / "corpus.db")
    assert store.holding_every(["tidal pool"]) == 13
    assert store.holding_every(["tidal pool", "sea anemone"]) == 6
    assert store.holding_every(["pool tidal"]) == 0
    assert store.holding_every(["tidal pool", ""]) is None and store.holding_every([]) is None


def test_an_idea_is_ranked_against_everything_else_she_holds_with_the_spark(hers):
    came = imagining.in_her_library(_kept(), WINDOW, 30.0, random.Random(1))
    # What the idea joins goes with the spark more than any of the five other things she holds that are not linked to
    # it already: what her graph links the spark to (o1) has a reason to go with it, and is not what chance gives.
    assert came["rank"] == 1.0 and came["borne out"] and came["against"] == 5
    # Joined to something written of with the spark no more than the rest, it ties with four and is below one.
    even = imagining.in_her_library(_kept(joined="o3"), WINDOW, 30.0, random.Random(1))
    assert even["rank"] == pytest.approx(2.0 / 5) and not even["borne out"] and even["against"] == 5


def test_a_thing_kept_in_a_time_not_to_be_read_is_neither_tried_nor_tried_against(hers, monkeypatch):
    windowed = hers.with_name("windowed.db")
    _graph(windowed, kept_at={"joined": 1_500.0, "o6": 1_500.0})
    monkeypatch.setattr(imagining, "_knowledge_db", lambda: windowed)
    assert not imagining.can_be_tried_in_her_library(_kept(), WINDOW)
    assert "unknown" in imagining.in_her_library(_kept(), WINDOW, 30.0, random.Random(1))
    # Against the rest: the spark, what it is linked to, and the two kept in that time, are left out.
    assert imagining.in_her_library(_kept(joined="o3"), WINDOW, 30.0, random.Random(1))["against"] == 3


@pytest.mark.parametrize("both,one,other,documents,expected", [
    (0, 5, 5, 100, -1.0), (10, 10, 10, 10, 1.0), (1, 10, 10, 100, 0.0), (10, 10, 10, 100, 1.0)])
def test_how_much_more_often_two_are_written_of_together_than_chance_is_bounded(both, one, other, documents, expected):
    assert imagining._npmi(both, one, other, documents) == pytest.approx(expected)


def test_a_spark_her_library_does_not_hold_is_not_tried(hers, monkeypatch):
    monkeypatch.setitem(NODES, "spark", "nowhere written")
    unwritten = hers.with_name("unwritten.db")
    _graph(unwritten)
    monkeypatch.setattr(imagining, "_knowledge_db", lambda: unwritten)
    assert imagining.in_her_library(_kept(), WINDOW, 30.0, random.Random(1)) == {
        "unknown": "her library does not hold the spark"}


def test_with_no_time_left_nothing_is_counted_and_nothing_is_said_to_have_come_of_it(hers):
    assert "unknown" in imagining.in_her_library(_kept(), WINDOW, 0.0, random.Random(1))


def test_what_she_foresaw_is_kept_before_it_is_tried_and_what_came_of_it_after(hers, monkeypatch):
    imagining.keep(Imagined(ideas={"i1": _kept()}, times=1))
    seen_before: list[dict] = []

    def run(kept, times, budget_s, rng):
        seen_before.append(json.loads(imagining._record_path().read_text(encoding="utf-8"))["payload"]["trials"][-1])
        return {"rank": 0.9, "borne out": True, "each": {"joined": 0.9}, "against": 6}

    monkeypatch.setitem(imagining.TRIED_IN, "knowledge", Trying(lambda kept, times: True, run))
    came = imagining.tried_once("i1", 30.0)

    (before,) = seen_before
    assert before["foresaw"] == {"holds": 0.6, "chance": 0.2, "beyond chance": True} and "came" not in before
    after = imagining.load()
    (trial,) = after.trials
    assert trial["came"]["borne out"] and trial["foresaw"] == before["foresaw"]
    assert after.borne == {"remembered": [1, 1]} and imagining.as_foreseen(after) == (1, 1)
    assert came.got == 0.9 and came.evidence == ("tried:i1",)


@pytest.mark.parametrize("fail_at", [1, 2])
def test_a_trial_requires_durable_prediction_and_outcome(hers, monkeypatch, fail_at):
    from core.runtime.file_write_gateway import get_file_write_gateway

    assert imagining.keep(Imagined(ideas={"i1": _kept()}, times=1))
    gateway_type = type(get_file_write_gateway())
    write_json = gateway_type.write_json
    writes = 0
    calls = []

    def fail_one(self, *args, **kwargs):
        nonlocal writes
        writes += 1
        if writes == fail_at:
            raise OSError("disk unavailable")
        return write_json(self, *args, **kwargs)

    def run(*args):
        calls.append(1)
        return {"rank": 0.9, "borne out": True, "against": 6}

    monkeypatch.setattr(gateway_type, "write_json", fail_one)
    monkeypatch.setitem(imagining.TRIED_IN, "knowledge", Trying(lambda kept, times: True, run))
    came = imagining.tried_once("i1", 30.0)
    row = imagining.load()
    assert came.got == 0.0 and not came.put_down and not came.evidence and not row.borne
    assert len(calls) == len(row.trials) == fail_at - 1
    assert all("came" not in trial for trial in row.trials)


def test_imagining_she_cannot_keep_is_expected_to_come_to_less(hers, monkeypatch, tmp_path):
    """LIVE 17 and 18 December 2026 it was kept as put down, which teaches her nothing, and she chose it 56 times."""
    from core.agency.what_she_does_next import Option, WhatSheDoesNext

    monkeypatch.setattr(imagining, "what_she_holds", lambda: SimpleNamespace(held={}, times={}, unread=()))
    monkeypatch.setattr(imagining, "imagine", lambda *args, **kwargs: [])
    monkeypatch.setattr(imagining, "keep", lambda imagined: False)
    chooser = WhatSheDoesNext(tmp_path / "next.json", seed=0)
    option = Option("imagine:from what she holds", "imagine", "imagine from what she holds", "she can",
                    does=lambda: None)
    before, _ = chooser.expected(option)
    _, chosen = chooser.choose([option], can_rest=False)
    came = imagining.imagined_once(("world", "spark"))
    assert came.what == "the ideas could not be retained" and chooser.learn(chosen, came) < 0.0
    assert chooser.expected(option)[0] < before


def test_an_idea_its_part_cannot_try_is_not_tried(hers):
    imagining.keep(Imagined(ideas={"w1": _kept(part="world")}, times=1))
    came = imagining.tried_once("w1", 30.0)
    assert came.put_down and imagining.load().trials == []


def test_only_an_idea_its_part_can_try_is_offered_to_be_tried_and_it_chooses_nothing(hers):
    imagining.keep(Imagined(ideas={"k1": _kept(), "w1": _kept(part="world")}, times=1))
    offered = {option.id: option for option in imagining.ideas_to_take_up()}
    assert "try:k1" in offered and "try:w1" not in offered
    assert offered["try:k1"].kind == "try" and offered["try:k1"].does is not None and not offered["try:k1"].owed
    came = asyncio.run(offered["try:k1"].does())
    assert came.got == 1.0 and imagining.load().trials[-1]["came"]["borne out"]


def test_a_way_whose_ideas_were_borne_out_where_they_were_tried_is_tried_more():
    from test_she_imagines_from_what_she_holds import _alike_worlds

    held, tried = _alike_worlds(), {"remembered": 0, "otherwise": 0}
    rng = random.Random(4)
    for _ in range(400):
        imagined = Imagined(ways={"remembered": [5, 10], "otherwise": [5, 10]},
                            borne={"remembered": [9, 10], "otherwise": [1, 10]})
        imagining.imagine(held, imagined, rng, spark=("world", "spark"), room=16)
        for way in tried:
            tried[way] += imagined.ways[way][1] - 10
    assert tried["remembered"] > tried["otherwise"] > 0
