"""Where she starts imagining from (core/agency/what_she_imagines.py, F26): a board she has learned is a part she holds,
each kind of piece on it an element, and what her acts of late were about is a way of starting, drawn beside the newest
as often as the ideas begun from each held."""
from __future__ import annotations

import random
from dataclasses import dataclass

import pytest

from core.agency import what_she_imagines as imagining
from core.agency.what_she_imagines import Element, Held, Imagined
from core.runtime import what_she_learned

WINDOW = ((1_000.0, 2_000.0),)
RULES = {
    "rows": 8, "columns": 8,
    "seen": {
        "0": {"-1,0": {"offered": [1, 2, 3], "withheld": [], "took": 2}, "0,1": {"offered": [1], "withheld": [], "took": 0}},
        "1": {"-1,0": {"offered": [1], "withheld": [], "took": 0}},
        "2": {"1,1": {"offered": [], "withheld": [], "took": 0}},
    },
    "becomes": {"1": ["0"]},
    "passes": ["1"],
    "crosses": {"0": "1"},
}


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setattr(what_she_learned, "_KEPT_IN", tmp_path)
    monkeypatch.setattr(imagining, "_WORLDS_READ", {})
    assert what_she_learned.remember("a board", {"rules": RULES})
    return what_she_learned.named("a board")


def test_each_kind_of_piece_on_a_board_she_has_learned_is_read_with_what_she_saw_it_do(board):
    kinds = {e.key: e for e in imagining.worlds(())}
    assert set(kinds) == {f"{board}/0", f"{board}/1"}
    assert kinds[f"{board}/0"].links == {("steps", "-1,0"), ("goes on", "-1,0"), ("steps", "0,1"), ("does", "crosses")}
    assert kinds[f"{board}/1"].links == {("steps", "-1,0"), ("becomes", f"{board}/0"), ("does", "passes")}
    assert all(e.part == "board" and e.about == "kind" and e.came_from[1] == board for e in kinds.values())


def test_a_board_changed_in_a_time_not_to_be_read_is_not_read(board, tmp_path):
    import os

    os.utime(tmp_path / f"{board}.json", (1_500.0, 1_500.0))
    assert imagining.worlds(WINDOW) == []


@dataclass
class Act:
    id: str
    at: float


class Chooser:
    def __init__(self, acts):
        self.acts = acts

    def choices(self, last=40):
        return self.acts[-last:]


def _held() -> Held:
    def e(part, key, *links, of=None):
        return Element(part, key, "thing", frozenset(links), (part, of or key, 1.0))

    return Held([e("board", "b/0", ("steps", "n"), of="b"), e("board", "b/1", ("steps", "n"), of="b"),
                 e("world", "w", ("answers", "x")), e("source", "m", ("imports", "json"))])


def test_what_her_acts_were_about_is_what_they_name_she_holds_the_latest_counting_most(monkeypatch):
    from core.agency import what_she_does_next

    acts = [Act("practise:w", 10.0), Act("practise:b", 20.0), Act("make:nothing she holds", 30.0)]
    monkeypatch.setattr(what_she_does_next, "get_what_she_does_next", lambda: Chooser(acts))
    doing = imagining.what_she_is_doing(_held(), ())
    # Newest first: the act naming nothing she holds is rank 0, the board 1, the world 2.
    assert doing == {("board", "b/0"): 0.5, ("board", "b/1"): 0.5, ("world", "w"): pytest.approx(1 / 3)}
    acts.append(Act("practise:b", 1_500.0))
    assert imagining.what_she_is_doing(_held(), WINDOW) == doing


def test_where_she_starts_is_drawn_as_often_as_ideas_begun_there_held(monkeypatch):
    held = _held()
    doing = {("board", "b/0"): 1.0}
    imagined = Imagined(starts={"the newest": [0, 50], "what she is doing": [50, 50]})
    began = [imagining._started(held, imagined, random.Random(seed), doing)[0] for seed in range(200)]
    assert began.count("what she is doing") > 190
    imagined = Imagined(starts={"the newest": [50, 50], "what she is doing": [0, 50]})
    began = [imagining._started(held, imagined, random.Random(seed), doing)[0] for seed in range(200)]
    assert began.count("the newest") > 190
    # Where her acts name nothing she holds, the only way to start is from the newest.
    assert {imagining._started(held, Imagined(), random.Random(seed), {})[0] for seed in range(20)} == {"the newest"}


def test_what_came_of_a_start_is_kept_with_the_ideas_begun_from_it(monkeypatch):
    elements = [Element("board", f"b/{i}", "kind", frozenset({("steps", "n"), ("steps", "e"), ("does", "passes")}),
                        ("board", "b", 1.0)) for i in range(6)]
    elements.append(Element("board", "b/spark", "kind", frozenset({("steps", "n"), ("steps", "e")}), ("board", "b", 1.0)))
    # What the spark shares is drawn the more often the rarer it is, so others must carry something else.
    elements += [Element("board", f"c/{i}", "kind", frozenset({("steps", "s")}), ("board", "c", 1.0)) for i in range(8)]
    held = Held(elements)
    # Every way certain to be tried, and the newest certain to lose.
    imagined = Imagined(ways={way: [1000, 1000] for way in imagining.WAYS}, starts={"the newest": [0, 1000]})
    out = imagining.imagine(held, imagined, random.Random(1), room=10, doing={("board", "b/spark"): 1.0})
    assert out
    held_n, tried = imagined.starts["what she is doing"]
    assert tried == len(out) and held_n == sum(h > c for _, h, c in out)
    assert all("what she is doing" in imagined.ideas[idea.id]["began"] for idea, _, _ in out)


def test_a_spark_she_is_given_is_not_counted_to_any_way_of_starting():
    held = Held([Element("board", "b/0", "kind", frozenset({("steps", "n")}), ("board", "b", 1.0))])
    imagined = Imagined()
    imagining.imagine(held, imagined, random.Random(0), spark=("board", "b/0"), room=4, doing={("board", "b/0"): 1.0})
    assert imagined.starts == {}


def test_what_came_of_each_start_is_kept_and_read_back(tmp_path, monkeypatch):
    monkeypatch.setattr(imagining, "_record_path", lambda: tmp_path / "imagined.json")
    from core.runtime import file_write_gateway

    class Writer:
        def write_json(self, path, payload, **kw):
            import json

            path.write_text(json.dumps(payload))

    monkeypatch.setattr(file_write_gateway, "get_file_write_gateway", lambda: Writer())
    imagining.keep(Imagined(starts={"what she is doing": [3, 7]}))
    assert imagining.load().starts == {"what she is doing": [3, 7]}
