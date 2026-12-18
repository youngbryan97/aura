"""Things known by one set of names are found under another where all that is said of them is the same, and only there."""
from __future__ import annotations

import itertools
import random

from core.cognition.the_same_under_other_names import Named, renamed, renamings

#: Creatures of a place she knows, each with how it goes about and what it turns on or flees.
CREATURES = {
    "wolf": {"steps": frozenset({(0, 1), (1, 0)}), "hits": 6, "hunts": frozenset({Named("hare"), Named("fox")})},
    "fox": {"steps": frozenset({(0, 1), (1, 0)}), "hits": 3, "hunts": frozenset({Named("hare")})},
    "hare": {"steps": frozenset({(0, 2), (2, 0)}), "hits": 0, "hunts": frozenset()},
}


def _called(things: dict, names: dict) -> dict:
    return {names[name]: renamed(said, names) for name, said in things.items()}


def test_the_same_creatures_are_known_again_by_what_they_do() -> None:
    names = {"wolf": "d", "fox": "a", "hare": "z"}
    assert list(renamings(CREATURES, _called(CREATURES, names))) == [names]
    # Others met beside them are no reason not to know them.
    beside = {**_called(CREATURES, names), "@": {"steps": frozenset(), "hits": 1, "hunts": frozenset({Named("d")})}}
    assert list(renamings(CREATURES, beside)) == [names]


def test_one_thing_said_otherwise_is_another_thing() -> None:
    names = {"wolf": "d", "fox": "a", "hare": "z"}
    for changed in ({"hits": 7}, {"hunts": frozenset({Named("z")})}, {"steps": frozenset({(0, 1)})}):
        there = _called(CREATURES, names)
        there["d"] = {**there["d"], **changed}
        assert list(renamings(CREATURES, there)) == []
    assert list(renamings({"a": (1,)}, {"b": (True,)})) == [], "one is equal to true, and is another thing to say"


def test_controls_of_one_app_are_known_in_another_by_where_they_lead() -> None:
    here = {"Compose": ("opens", Named("New message")), "New message": ("holds", Named("Send"), Named("Discard")),
            "Send": ("ends", "kept"), "Discard": ("ends", "gone")}
    there = {"Write": ("opens", Named("Draft")), "Draft": ("holds", Named("Post it"), Named("Throw away")),
             "Post it": ("ends", "kept"), "Throw away": ("ends", "gone")}
    assert list(renamings(here, there)) == [
        {"Compose": "Write", "New message": "Draft", "Send": "Post it", "Discard": "Throw away"}]
    there["Draft"] = ("holds", Named("Throw away"), Named("Post it"))
    assert list(renamings(here, there)) == [], "what stands in an order is the same only in that order"


def test_things_alike_in_every_respect_are_each_other_and_a_name_both_know_comes_first() -> None:
    twins = {"left": ("leads to", Named("right")), "right": ("leads to", Named("left"))}
    found = list(renamings(twins, twins))
    assert found[0] == {"left": "left", "right": "right"} and len(found) == 2


def test_what_looks_alike_one_by_one_and_is_not_together_is_not_the_same() -> None:
    def ring(size: int, name: str) -> dict:
        return {f"{name}{i}": ("then", Named(f"{name}{(i + 1) % size}")) for i in range(size)}

    assert list(renamings(ring(6, "a"), {**ring(3, "b"), **ring(3, "c")})) == []
    assert len(list(renamings(ring(3, "a"), {**ring(3, "b"), **ring(3, "c")}))) == 6


def test_it_finds_what_trying_every_renaming_finds() -> None:
    chance = random.Random(5)
    matched = 0
    for _ in range(400):
        size, more = chance.randint(1, 4), chance.randint(0, 1)

        def some(names: list[str]) -> dict:
            return {name: (chance.randint(0, 1), frozenset(Named(o) for o in names if chance.random() < 0.3))
                    for name in names}

        here = some([f"h{i}" for i in range(size)])
        there = some([f"t{i}" for i in range(size + more)])
        if chance.random() < 0.6:
            there.update(_called(here, dict(zip(here, chance.sample(sorted(there), size), strict=True))))
        every = [dict(zip(here, picked, strict=True)) for picked in itertools.permutations(there, size)]
        right = [names for names in every if all(renamed(here[n], names) == there[names[n]] for n in here)]
        found = list(renamings(here, there))
        assert sorted(map(sorted, map(dict.items, found))) == sorted(map(sorted, map(dict.items, right)))
        matched += bool(right)
    assert matched > 100, "most of what is tried has something to find"
