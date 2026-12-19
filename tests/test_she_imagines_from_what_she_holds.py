"""Her ways of imagining from what she holds (core/agency/what_she_imagines.py, F26)."""
from __future__ import annotations

import json
import random
import sqlite3
from contextlib import closing

import pytest

from core.agency import what_she_imagines as imagining
from core.agency.what_she_imagines import Element, Held, Idea, Imagined
from core.runtime.what_is_not_to_be_read import CannotTellError

WINDOW = ((1_000.0, 2_000.0),)


def _element(key: str, *links: tuple[str, str], part: str = "world", at: float = 5_000.0) -> Element:
    return Element(part, key, part, frozenset(links), (part, key, at))


def _graph(path, nodes, relations) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE knowledge (id TEXT, type TEXT, created_at REAL, metadata TEXT)")
        conn.execute("CREATE TABLE relationships (from_id TEXT, relation_type TEXT, to_id TEXT, created_at REAL)")
        conn.executemany("INSERT INTO knowledge VALUES (?, 'concept', ?, '{}')", nodes)
        conn.executemany("INSERT INTO relationships VALUES (?, 'associated_with', ?, ?)", relations)
        conn.commit()


def test_nothing_kept_in_a_time_not_to_be_read_reaches_what_she_imagines_from(tmp_path, monkeypatch):
    db = tmp_path / "knowledge.db"
    _graph(db, [("a", 1_500.0), ("b", 3_000.0), ("c", 3_000.0)],
           [("a", "b", 3_000.0), ("b", "c", 3_000.0), ("c", "b", 1_200.0)])
    monkeypatch.setattr(imagining, "_knowledge_db", lambda: db)
    read = {e.key: e for e in imagining.knowledge(WINDOW)}
    assert "a" not in read
    assert ("~associated_with", "a") not in read["b"].links
    # The relation kept in that time is not read either, though both its ends were kept outside it.
    assert ("~associated_with", "c") not in read["b"].links and ("associated_with", "b") not in read["c"].links
    assert read["b"].links == {("associated_with", "c")}
    every = {e.key: e for e in imagining.knowledge(())}
    assert "a" in every and ("~associated_with", "a") in every["b"].links


def test_a_record_with_no_time_is_not_read_while_some_time_is_kept(tmp_path, monkeypatch):
    db = tmp_path / "knowledge.db"
    _graph(db, [("a", None), ("b", 3_000.0)], [("a", "b", 3_000.0), ("b", "a", 3_000.0)])
    monkeypatch.setattr(imagining, "_knowledge_db", lambda: db)
    assert imagining.knowledge(WINDOW) == []


def test_where_what_is_not_to_be_read_cannot_be_told_nothing_is_read(monkeypatch):
    def cannot_tell():
        raise CannotTellError("damaged")

    read = []
    monkeypatch.setattr(imagining, "_times", cannot_tell)
    assert imagining.what_she_holds({"worlds": lambda times: read.append(times) or []}) is None
    assert read == []


def test_what_she_felt_about_a_thing_across_a_time_not_to_be_read_is_not_read(monkeypatch):
    from core.affect import feelings_about

    feelings_about.reset_for_test()
    ledger = feelings_about.get_feelings_about()
    felt = {"joy": 0.8, "trust": 0.6}
    ledger.attach(["topic:after"], felt, 0.5, 0.2, at=2_500.0)
    ledger.attach(["topic:across"], felt, 0.5, 0.2, at=500.0)
    ledger.attach(["topic:across"], felt, 0.5, 0.2, at=2_500.0)
    ledger.attach(["topic:within"], felt, 0.5, 0.2, at=1_500.0)
    ledger._objects["topic:kept before times"] = feelings_about.Profile(feelings=dict(felt), seen=3)
    monkeypatch.setattr(imagining, "_times", lambda: WINDOW)

    holding = imagining.what_she_holds({"feelings": imagining.feelings, "worlds": lambda times: [
        _element("w", ("answers right", "slides"))]})
    assert "feelings" not in holding.unread and ("world", "w") in holding.held.elements
    assert {key for part, key in holding.held.elements if part == "feelings"} == {"topic:after"}
    assert holding.held.elements[("feelings", "topic:after")].came_from[2] == 2_500.0

    every = {e.key for e in imagining.feelings(())}
    assert every == {"topic:after", "topic:across", "topic:within", "topic:kept before times"}


def test_a_part_that_cannot_say_what_it_holds_is_named_and_the_rest_read(monkeypatch):
    def broken(times):
        raise sqlite3.OperationalError("database disk image is malformed")

    monkeypatch.setattr(imagining, "_times", lambda: ())
    holding = imagining.what_she_holds({"knowledge": broken, "worlds": lambda times: [_element("w", ("r", "x"))]})
    assert "knowledge" in holding.unread and len(holding.held.elements) == 1


def _alike_worlds() -> Held:
    # Eight worlds that answer "right" by sliding also answer "left" by sliding; the spark lacks the second.
    worlds = [_element(f"w{i}", ("answers right", "slides"), ("answers left", "slides"), ("opens with", f"o{i}"))
              for i in range(8)]
    worlds += [_element(f"v{i}", ("answers up", "steps"), ("answers down", "steps")) for i in range(8)]
    return Held([*worlds, _element("spark", ("answers right", "slides"), ("opens with", "o9"))])


def test_what_she_remembers_with_it_proposes_what_alike_things_carry_and_it_holds():
    held = _alike_worlds()
    spark = held.elements[("world", "spark")]
    idea = imagining.remembered(spark, held, random.Random(1))
    assert idea.spark == spark.name and spark.name in idea.made_of and ("answers left", "slides") in idea.proposes
    assert imagining.holds(idea, held) > imagining.chance(idea, held)


def test_what_is_like_it_shares_no_link_with_it():
    held = Held([
        _element("k1", ("associated_with", "k2"), part="knowledge"), _element("k2", ("~associated_with", "k1"),
                                                                             part="knowledge"),
        _element("k3", ("associated_with", "k4"), ("associated_with", "k5"), part="knowledge"),
        _element("k4", ("~associated_with", "k3"), part="knowledge"),
        _element("k5", ("~associated_with", "k3"), part="knowledge"),
    ])
    for seed in range(20):
        idea = imagining.like_it(held.elements[("knowledge", "k1")], held, random.Random(seed))
        if idea is not None:
            partner = held.elements[idea.made_of[1]]
            assert not partner.links & held.elements[("knowledge", "k1")].links


def test_shared_refinements_preserve_relations_types_and_multiplicity():
    held = Held([
        _element("a", ("uses", "one")),
        _element("b", ("uses", "two")),
        _element("c", ("uses", "three")),
        _element("d", ("uses", "four")),
        _element("one", ("needs", "world")),
        _element("two", ("needs", "world")),
        _element("three", ("needs", "world"), ("needs", "one")),
        _element("four", ("needs", "one")),
    ])
    a, b, c, d = (held.shape(("world", key)) for key in "abcd")
    assert a == b
    assert len({next(iter(shape)) for shape in (a, c, d)}) == 3


def test_put_together_joins_the_same_thing_as_another_part_holds_it():
    held = Held([_element("search", ("came out", "as meant"), part="memory"),
                 _element("search", ("feels", "interest"), part="feelings")])
    idea = imagining.put_together(held.elements[("memory", "search")], held, random.Random(0))
    assert idea.proposes == {("feels", "interest")} and idea.made_of == (("memory", "search"), ("feelings", "search"))
    assert imagining.put_together(_element("alone", ("r", "x")), Held([_element("alone", ("r", "x"))]),
                                  random.Random(0)) is None


def test_otherwise_exchanges_one_link_and_brings_what_goes_with_the_new_one():
    carriers = [_element(f"a{i}", ("answers right", "steps"), ("answers left", "slides"), ("ends", "full"))
                for i in range(12)]
    others = [_element(f"b{i}", ("answers right", "slides"), ("answers left", "slides"), ("ends", f"e{i}"))
              for i in range(12)]
    held = Held([*carriers, *others, _element("spark", ("answers right", "slides"), ("answers left", "slides"))])
    found = [imagining.otherwise(held.elements[("world", "spark")], held, random.Random(seed)) for seed in range(40)]
    exchanged = [idea for idea in found if idea is not None and ("answers right", "steps") in idea.proposes]
    assert exchanged and all(idea.drops == {("answers right", "slides")} for idea in exchanged)
    assert all(("ends", "full") in idea.proposes for idea in exchanged)
    assert not any(("ends", "e1") in idea.proposes for idea in exchanged)


def test_an_idea_reached_again_grows_and_those_not_reached_fade():
    imagined = Imagined(ideas={"a": {"reached": [1]}, "b": {"reached": [1]}, "c": {"reached": [1]}}, times=1)
    imagined.times = 4
    imagined.ideas["a"]["reached"] += [3, 4]
    assert imagined.strength("a") > imagined.strength("b") == imagined.strength("c")
    imagined.fade(2)
    assert "a" in imagined.ideas and len(imagined.ideas) == 2
    assert imagined.strength("a") > 1.0 > imagined.strength(imagined.kept()[1])


def test_a_way_whose_ideas_never_held_is_tried_less_and_no_rule_shuts_it():
    held = _alike_worlds()
    tried = {way: 0 for way in imagining.WAYS}
    rng = random.Random(3)
    for _ in range(400):
        imagined = Imagined(ways={"remembered": [90, 100], "like it": [0, 100], "put together": [0, 0],
                                  "otherwise": [50, 100]})
        imagining.imagine(held, imagined, rng, spark=("world", "spark"), room=16)
        for way, (_, n) in imagined.ways.items():
            tried[way] += n - {"remembered": 100, "like it": 100, "put together": 0, "otherwise": 100}[way]
    assert tried["remembered"] > tried["otherwise"] > tried["like it"] > 0


def test_every_idea_she_keeps_says_where_it_came_from():
    held = _alike_worlds()
    imagined = Imagined()
    ideas = []
    rng = random.Random(5)
    for _ in range(30):
        ideas += imagining.imagine(held, imagined, rng, room=16)
    assert ideas
    for idea, h, c in ideas:
        assert idea.way in imagining.WAYS and idea.made_of[0] == idea.spark and 0.0 <= c <= 1.0 and 0.0 <= h <= 1.0
    for kept in imagined.ideas.values():
        assert kept["ways"] and kept["reached"] and kept["spark"] and kept["proposes"]


def test_what_she_imagined_is_kept_and_read_back(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(imagining, "_times", lambda: ())
    monkeypatch.setattr(imagining, "READERS", {"worlds": lambda times: list(_alike_worlds().elements.values())})
    came = imagining.imagined_once(("world", "spark"))
    written = json.loads(imagining._record_path().read_text(encoding="utf-8"))
    assert written["schema_name"] == imagining.SCHEMA and written["payload"]["times"] == 1
    again = imagining.load()
    assert again.times == 1 and again.ways == written["payload"]["ways"]
    assert 0.0 <= came.got <= 1.0 and all(item.split(":", 1)[0] in imagining.WAYS for item in came.evidence)


def test_imagining_is_offered_beside_everything_else_and_chooses_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    offered = imagining.ideas_to_take_up()
    assert [o.kind for o in offered] == ["imagine"] and offered[0].does is not None
    assert set(offered[0].known) == {"tried", "held"}


def test_an_idea_with_nothing_to_judge_it_by_does_not_hold():
    held = Held([_element("only", ("r", "x"))])
    idea = Idea("remembered", ("world", "only"), (("world", "only"),), frozenset({("r", "y")}))
    assert imagining.holds(idea, held) == 0.0


@pytest.mark.parametrize("n,out_of,rate", [(9, 20, 0.3), (1, 1, 0.5), (0, 10, 0.1), (30, 40, 0.9)])
def test_how_often_chance_would_bring_it_is_the_binomial_tail(n, out_of, rate):
    from math import comb

    exact = sum(comb(out_of, k) * rate ** k * (1 - rate) ** (out_of - k) for k in range(n, out_of + 1))
    assert imagining._as_often_by_chance(n, out_of, rate) == pytest.approx(exact, rel=1e-9)


def test_her_own_time_is_offered_imagining_from_what_she_holds_with_or_without_a_maker(tmp_path):
    from core.agency import what_she_could_do
    from core.agency.her_own_time import HerOwnTime
    from core.agency.what_she_does_next import WhatSheDoesNext

    async def nothing(*_a):
        return None

    for make in (None, nothing):
        hers = HerOwnTime(WhatSheDoesNext(tmp_path / "c.json", seed=3), tmp_path / "t.json")
        hers = what_she_could_do.begin_her_own_time(hers, carry_on=nothing, looks=nothing, tell=nothing,
                                                    here=lambda: 0.0, make=make)
        assert "imagined from what she holds" in hers._offers
