"""Every way some unknowns could be is held at once, as blocks that each stand for many, until what happens rules some
out; what ruled each out is kept (core/cognition/what_could_still_be.py).

Bryan, 3 December 2026: "Why not have it represent all the states it symbolically represents simultaneously? ... As
reality moves forward, the impossible ones die"; "make it all as general as possible ... beyond chess". None of these
is a board.
"""
from __future__ import annotations

import itertools
import math
import random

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
    assert 0.0 < held.off_by_at_most() < 1.0
    back = WhatCouldStillBe.from_record(held.as_record())
    assert back.aside == held.aside and back.off_by_at_most() == held.off_by_at_most() and not back.exact()
    one = WhatCouldStillBe.of({"x": range(3)}, most_blocks=1)
    one.observe(("x",), lambda x: 5.0 if x == 0 else 1.0, because="zero is likelier")
    assert one.tracked("x") == {0} and one.settled("x") is None
    # What happens still reaches what was set aside: shown to be zero, the rest are ruled out, and why is kept.
    one.observe(("x",), lambda x: 1.0 if x == 0 else 0.0, because="shown to be zero")
    assert one.settled("x") == 0 and one.why_not("x", 1) == ["shown to be zero"] and one.exact()


def test_what_happens_after_ways_are_set_aside_can_make_them_likely_and_the_shares_say_so() -> None:
    """Advice of 3 December 2026: the weight set aside when it was set aside bounds nothing, since what happens later
    can make those ways overwhelmingly likely."""
    held = WhatCouldStillBe.of({"x": range(4)}, most_blocks=1)
    held.observe(("x",), lambda x: 10.0 if x == 0 else 1.0, because="zero is likelier")
    held.observe(("x",), lambda x: 1.0, because="nothing told apart")
    assert held.tracked("x") == {0} and math.isclose(held.off_by_at_most(), 3 / 13)
    # Read back, what happened before cannot be weighed again over what was set aside.
    read_back = WhatCouldStillBe.from_record(held.as_record())
    for h in (held, read_back):
        h.observe(("x",), lambda x: 1000.0 if x == 3 else 1.0, because="three is far likelier")
    # Still held, the ways set aside are weighed again and the likeliest kept: the share is right within the bound.
    assert held.most_likely("x") == 3 and abs(held.chance("x", 3) - 1000 / 1012) <= held.off_by_at_most() + 1e-12
    # Read back, it still names nought, and says that what it names may be wrong by nearly everything.
    assert read_back.most_likely("x") == 0 and read_back.off_by_at_most() > 0.99


def test_shares_given_with_ways_set_aside_are_within_the_bound_given_of_those_given_with_none() -> None:
    rng = random.Random(4)
    values = range(5)
    for _trial in range(30):
        exact = WhatCouldStillBe.of({"x": values, "y": values})
        live = WhatCouldStillBe.of({"x": values, "y": values}, most_blocks=3)
        read_back = None
        for step in range(5):
            table = {(x, y): rng.choice([0.0, 0.05, 0.2, 1.0, 5.0]) for x in values for y in values}
            for h in (exact, live, read_back):
                if h is not None:
                    h.observe(("x", "y"), lambda x, y, t=table: t[(x, y)], because=f"step {step}")
            if step == 1:
                read_back = WhatCouldStillBe.from_record(live.as_record())
            if not exact.blocks:
                break
            for h in (live, read_back):
                if h is None:
                    continue
                bound = h.off_by_at_most()
                for name in ("x", "y"):
                    truth, given = exact.spread(name), h.spread(name)
                    assert all(abs(truth.get(v, 0.0) - given.get(v, 0.0)) <= bound + 1e-9 for v in values)
                    # Nothing that could still be is called impossible.
                    assert exact.could_be(name) <= h.could_be(name)


def test_what_was_ruled_out_is_kept_as_the_values_that_could_not_be_together() -> None:
    """Advice of 3 December 2026: kept one unknown at a time, "no two alike" read as if every way had been ruled out."""
    kinds = ("walks", "jumps", "flies")
    held = WhatCouldStillBe.of({thing: kinds for thing in "abc"})
    held.observe(tuple("abc"), lambda *k: 1.0 if len(set(k)) == 3 else 0.0, because="no two alike")
    back = WhatCouldStillBe.from_record(held.as_record())
    for way in itertools.product(kinds, repeat=3):
        for h in (held, back):
            assert (h.why_not_these(dict(zip("abc", way, strict=True))) == ["no two alike"]) == (len(set(way)) < 3)


def test_a_value_thought_of_later_never_brings_back_what_was_ruled_out() -> None:
    """Advice of 3 December 2026: a value thought of later, put together from what each unknown could be alone, can
    bring back ways already ruled out."""
    for read_back in (False, True):
        held = WhatCouldStillBe.of({"x": (0, 1), "y": (0, 1), "z": (0, 1)})
        held.observe(("x", "y"), lambda x, y: 0.0 if x == y == 0 else 1.0, because="x and y are not both nought")
        if read_back:
            held = WhatCouldStillBe.from_record(held.as_record())
        held.could_also_be("z", 5, because="thought of later")
        assert held.chance_of({"x": 0, "y": 0, "z": 5}) == 0.0
        assert held.why_not_these({"x": 0, "y": 0, "z": 5}) == ["x and y are not both nought"]
        assert held.chance_of({"x": 0, "y": 1, "z": 5}) > 0.0


def test_a_value_thought_of_later_is_weighed_by_what_came_before_as_if_held_from_the_start() -> None:
    likes = [lambda w: {"a": 0.2, "b": 0.3}.get(w, 0.5), lambda w: {"a": 0.1}.get(w, 0.6)]
    start, later = WhatCouldStillBe.of({"who": "abc"}), WhatCouldStillBe.of({"who": "ab"})
    for like in likes:
        start.observe(("who",), like)
        later.observe(("who",), like)
    read_back = WhatCouldStillBe.from_record(later.as_record())
    later.could_also_be("who", "c", because="thought of later")
    assert all(math.isclose(later.chance("who", w), start.chance("who", w)) for w in "abc") and later.exact()
    # Read back, what came before is not held: it is held beside the rest, and said not to have been weighed by it.
    read_back.could_also_be("who", "c", because="thought of later")
    assert read_back.unweighed == [("who", "c", 2)] and read_back.off_by_at_most() == 1.0 and not read_back.exact()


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
