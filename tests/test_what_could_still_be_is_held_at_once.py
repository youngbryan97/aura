"""Every way some unknowns could be is held at once, as blocks that each stand for many, until what happens rules some
out; what ruled each out is kept (core/cognition/what_could_still_be.py).

Bryan, 3 December 2026: "Why not have it represent all the states it symbolically represents simultaneously? ... As
reality moves forward, the impossible ones die"; "make it all as general as possible ... beyond chess". None of these
is a board.
"""
from __future__ import annotations

import itertools
import math

import pytest

from core.cognition.what_could_still_be import WhatCouldStillBe

pytestmark = pytest.mark.unit


def _marked(secret: tuple[int, ...], guess: tuple[int, ...]) -> tuple[int, int]:
    """How many of a guess are right in place, and how many more are right in colour only."""
    exact = sum(s == g for s, g in zip(secret, guess, strict=True))
    common = sum(min(secret.count(c), guess.count(c)) for c in set(guess))
    return exact, common - exact


def test_a_hidden_code_is_narrowed_to_what_every_answer_allows_counted_without_writing_ways_out() -> None:
    places, colours = ("1", "2", "3", "4"), range(6)
    held = WhatCouldStillBe.of({p: colours for p in places})
    assert held.ways() == 6 ** 4 and held.written() == 1
    secret = (3, 1, 4, 1)
    for guess in [(0, 0, 1, 1), (2, 3, 4, 1), (3, 1, 4, 5)]:
        answer = _marked(secret, guess)
        held.observe(places, lambda *code, g=guess, a=answer: 1.0 if _marked(code, g) == a else 0.0,
                     because=f"{guess} was marked {answer}")
        every = [c for c in itertools.product(colours, repeat=4)
                 if all(_marked(c, g) == _marked(secret, g) for g in [guess])]
        assert held.ways() <= len(every)
    left = [c for c in itertools.product(colours, repeat=4)
            if all(_marked(c, g) == _marked(secret, g) for g in [(0, 0, 1, 1), (2, 3, 4, 1), (3, 1, 4, 5)])]
    assert held.ways() == len(left) and secret in left
    assert all(held.chance(p, secret[i]) > 0 for i, p in enumerate(places))


def test_what_a_thing_is_settles_by_what_it_does_and_what_ruled_the_rest_out_is_kept() -> None:
    # Three things seen, each one of three kinds that move differently; no two alike.
    kinds = ("walks", "jumps", "flies")
    held = WhatCouldStillBe.of({thing: kinds for thing in ("a", "b", "c")})
    held.observe(("a", "b", "c"), lambda *k: 1.0 if len(set(k)) == 3 else 0.0, because="no two alike")
    assert held.ways() == 6
    held.observe(("a",), lambda k: 0.0 if k == "walks" else 1.0, because="a crossed a gap")
    held.observe(("b",), lambda k: 1.0 if k == "flies" else 0.0, because="b rose off the ground")
    assert held.settled("b") == "flies" and held.settled("a") == "jumps" and held.settled("c") == "walks"
    assert held.why_not("b", "walks") and "b rose off the ground" in held.why_not("b", "walks")


def test_a_hidden_setting_is_read_from_how_well_each_foretold_what_was_answered() -> None:
    # Another party plays at one of five settings; at each, its answer matches what a copy at that setting gives
    # four times in five, and any other answer as often as the rest.
    held = WhatCouldStillBe.of({"setting": range(1, 6)})
    true = 4
    for seen in [true, true, 3, true, true, true]:
        held.observe(("setting",), lambda s, seen=seen: 0.8 if s == seen else 0.05, because=f"it answered as {seen}")
    assert held.most_likely("setting") == true and held.chance("setting", true) > 0.95
    # Nothing was impossible, so nothing died: what each foretold weighs it.
    assert held.could_be("setting") == set(range(1, 6)) and not held.ruled_out


def test_a_space_too_large_to_write_out_is_held_by_the_few_blocks_what_happened_told_apart() -> None:
    held = WhatCouldStillBe.of({f"u{i}": range(10) for i in range(30)})
    assert held.ways() == 10 ** 30
    held.observe(("u3", "u7"), lambda a, b: 1.0 if a + b == 9 else 0.0, because="they sum to nine")
    assert held.ways() == 10 * 10 ** 28 and held.written() <= 10
    held.observe(("u3",), lambda a: 2.0 if a == 4 else 1.0, because="four was twice as likely to show this")
    assert math.isclose(held.chance("u3", 4), 2 / 11) and math.isclose(held.chance("u7", 5), 2 / 11)


def test_past_the_most_blocks_held_the_least_likely_are_set_aside_and_not_ruled_out() -> None:
    """Advice of 3 December 2026: blocks dropped for the budget are inconvenient, not impossible, and that stays
    explicit wherever something is asked to be settled."""
    held = WhatCouldStillBe.of({"x": range(8), "y": range(8)}, most_blocks=3)
    held.observe(("x", "y"), lambda x, y: 1.0 / (1 + abs(x - y)), because="near is likelier")
    assert held.written() <= 3 and not held.exact()
    # Nothing was ruled out: every value is still something x could be, and none is settled.
    assert not held.ruled_out and held.could_be("x") == set(range(8))
    assert 0.0 < held.set_aside_share < 1.0
    one = WhatCouldStillBe.of({"x": range(3)}, most_blocks=1)
    one.observe(("x",), lambda x: 5.0 if x == 0 else 1.0, because="zero is likelier")
    assert one.tracked("x") == {0} and one.settled("x") is None
    one.observe(("x",), lambda x: 1.0 if x == 0 else 0.0, because="shown to be zero")
    # What was set aside was never weighed again, so even this does not settle it: only a way ruled out is gone.
    assert one.settled("x") is None and one.why_not("x", 1) == []
    back = WhatCouldStillBe.from_record(one.as_record())
    assert back.set_aside == one.set_aside and back.set_aside_share == one.set_aside_share and not back.exact()


def test_an_answer_thought_of_later_is_held_beside_the_rest_and_all_of_it_is_kept_between_runs() -> None:
    held = WhatCouldStillBe.of({"the answer": ["Paris", "Lyon"]})
    held.observe(("the answer",), lambda a: 0.0 if a == "Lyon" else 1.0, because="an atlas says otherwise")
    held.could_also_be("the answer", "Marseille", because="her memory proposed it")
    assert held.could_be("the answer") == {"Paris", "Marseille"}
    assert held.chance("the answer", "Paris") == held.chance("the answer", "Marseille")
    held.observe(("the answer",), lambda a: 3.0 if a == "Paris" else 1.0, because="two sources name it")
    back = WhatCouldStillBe.from_record(held.as_record())
    assert back.spread("the answer") == held.spread("the answer")
    assert back.why_not("the answer", "Lyon") == ["an atlas says otherwise"]
    assert back.proposed == [("the answer", "Marseille", "her memory proposed it")]
