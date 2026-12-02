"""Which of two things goes in which of two inputs is learned from other subjects, and is not said where it is not sure
(core/cognition/which_goes_where.py). How often it is right is measured by tools/measure_what_each_input_is.py."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel, Field

import core.cognition.which_goes_where as order
from core.cognition.what_each_input_is import Held, held_in, what_each_input_is
from core.cognition.which_goes_where import EXAMPLES, settle, which_goes_where
from core.language.english_grammar import prewarm_english_grammar
from tests.fixtures.inputs_to_work_out import HELD_OUT, SETTLED_ON
from tools.what_her_model_is_asked_for import asks_in

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]


def _rows(count: int, size: int, seed: int) -> np.ndarray:
    rows = np.random.default_rng(seed).normal(size=(count, size))
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def test_each_is_read_by_the_rest_as_it_would_be_with_it_truly_left_out() -> None:
    parts, inputs = _rows(14, 6, 1), _rows(14, 5, 2)
    alike = (parts @ parts.T) * (inputs @ inputs.T)
    for ridge in (0.01, 0.5, 4.0):
        short = order._left_out(alike, ridge)
        for left in range(len(alike)):
            rest = [one for one in range(len(alike)) if one != left]
            counts = np.linalg.solve(alike[np.ix_(rest, rest)] + ridge * np.eye(len(rest)), np.ones(len(rest)))
            assert short[left] == pytest.approx(float(alike[left, rest] @ counts))


def test_nothing_is_said_that_is_no_surer_than_one_that_was_wrong() -> None:
    came = settle(_rows(40, 4, 3), _rows(40, 4, 4))
    alike = (came.parts @ came.parts.T) * (came.inputs @ came.inputs.T)
    by_the_rest = order._left_out(alike, came.ridge)
    # Made of noise, so some are wrong, and it says so.
    assert came.wrong == int((by_the_rest <= 0).sum()) > 0 and came.right + came.wrong == 40
    assert came.sure == pytest.approx(float(np.abs(by_the_rest[by_the_rest <= 0]).max()))
    assert not (by_the_rest < -came.sure - 1e-9).any() and came.said == int((by_the_rest > came.sure).sum())


#: Features for the words of a made-up encoder: what the words say of where something is, beside what they are about.
def _vectors(words):
    out = []
    for one in words:
        row = np.zeros(8)
        row[0] = 1.0 if any(to in one.split() for to in ("to", "into", "becomes")) else -1.0
        row[1] = 1.0 if any(after in one.split() for after in ("next", "after", "reached")) else -1.0
        row[2 + sum(map(ord, one)) % 6] = 0.4
        out.append(row)
    return out


def _learned():
    read = _vectors([w for four in (
        ("sail from", "sail to", "left now", "reached next"), ("turn", "turn into", "the colour now", "the colour after"),
        ("carry", "carry it to", "where it was", "where it is next"), ("becomes", "was", "after it", "before it"),
        ("pour", "pour it into", "held it", "holds it next"),
    ) for w in four])
    every = order._unit(read).reshape(5, 4, -1)
    return settle(order._between(every[:, 0], every[:, 1]), order._between(every[:, 2], every[:, 3]), read_as="part")


def _plays(part: str, plainly: str = "") -> Held:
    return Held(part, "words", part, "what was said", None, plainly or part)


def test_it_goes_on_to_a_subject_it_never_saw_and_turns_round_with_what_it_is_asked() -> None:
    learned = _learned()
    one, other = _plays("the path that is moved"), _plays("the path it is moved to")
    now, later = "where it is kept", "where it is kept next"

    def says(*four):
        return which_goes_where(*four, learned=learned, vectors=_vectors)

    assert says(one, other, now, later) is True
    assert says(other, one, now, later) is False and says(one, other, later, now) is False
    assert says(other, one, later, now) is True
    # Nothing is told from two that are the same.
    assert says(one, one, now, later) is None and says(one, other, now, now) is None


def test_without_her_encoder_it_says_nothing_and_learns_once_it_is_there(monkeypatch: pytest.MonkeyPatch) -> None:
    order._learned.cache_clear()
    monkeypatch.setattr(order, "_by_her_encoder", lambda words: [])
    assert order.how_it_was_settled() is None and which_goes_where(_plays("a"), _plays("b"), "c", "d") is None
    if not prewarm_english_grammar():
        pytest.skip("no parser of English here")
    monkeypatch.setattr(order, "_by_her_encoder", _vectors)
    try:
        assert order.how_it_was_settled() is not None
    finally:
        order._learned.cache_clear()


def test_each_example_is_read_and_none_is_of_what_it_is_measured_on() -> None:
    if not prewarm_english_grammar():
        pytest.skip("no parser of English here")
    unread = []
    for example in EXAMPLES:
        assert example.one in example.said and example.other in example.said, example
        assert example.one_is_for != example.other_is_for and example.one != example.other, example
        parts = {order._without_its_article(str(one.value)): one.part for one in held_in(example.said)}
        if example.one not in parts or example.other not in parts or parts[example.one] == parts[example.other]:
            unread.append((example.said, parts))
    assert unread == []
    measured_on = {case.said for case in (*SETTLED_ON, *HELD_OUT)}
    for example in EXAMPLES:
        assert example.said not in measured_on
        assert not any(mark in example.said.lower() for mark in ("/tmp", "http", "@", "file", "folder", "email", "search", "`")), example


class _Moves(BaseModel):
    what: str = Field(..., description="what there is now")
    into: str | None = Field(None, description="where it is to go")


def _both_near(part: str, these) -> dict[str, float]:
    """An encoder that cannot tell which goes where: each is a little nearer the wrong one."""
    return {name: 6.0 + (0.1 if ("first" in part) == (name == "into") else 0.0) for name in these}


def test_what_it_says_settles_which_goes_where_and_where_it_says_nothing_neither_is_given() -> None:
    has = [Held("a", "file path", "first", "what was said"), Held("b", "file path", "second", "what was said")]
    asked = []

    def order_of(one, other, one_is_for, other_is_for):
        asked.append((one.value, other.value, one_is_for, other_is_for))
        return (one.part == "first") == ("now" in one_is_for)

    assert what_each_input_is(_Moves, has, near=_both_near, order=order_of).given == {"what": "a", "into": "b"}
    assert len(asked) == 1, "each two are asked about once"
    unsaid = what_each_input_is(_Moves, has, near=_both_near, order=lambda *_four: None)
    assert unsaid.given == {} and "more than one way" in unsaid.open["what"]
    # It is asked only where each could go where the other does.
    far = what_each_input_is(_Moves, has, order=lambda *_four: pytest.fail("it was asked"),
                             near=lambda part, these: {name: 6.0 if ("first" in part) == (name == "what") else 0.0 for name in these})
    assert far.given == {"what": "a", "into": "b"}


def test_three_that_are_told_in_a_ring_come_to_an_end() -> None:
    class _Three(BaseModel):
        a: str = ""
        b: str = ""
        c: str = ""

    has = [Held(name, "words", name, f"source {name}") for name in "xyz"]
    got = what_each_input_is(_Three, has, near=lambda part, these: dict.fromkeys(these, 5.0), order=lambda *_four: False)
    assert len(set(got.given.values())) == len(got.given)


def test_how_a_part_is_read_is_settled_by_the_examples_and_each_way_reads_what_it_says() -> None:
    one, other = np.zeros((1, 2, 3)), np.zeros((1, 2, 3))
    one[0, 0], one[0, 1] = (1, 0, 0), (0, 1, 0)
    as_it_is, plainly = order._parts_apart("part", one, other), order._parts_apart("plainly", one, other)
    assert as_it_is.tolist() == [[1, 0, 0]] and plainly.tolist() == [[0, 1, 0]]
    both = order._parts_apart("both", one, other)
    assert both.shape == (1, 6) and float((both @ both.T)[0, 0]) == pytest.approx(1.0)
    if not prewarm_english_grammar():
        pytest.skip("no parser of English here")
    came = order._read(_vectors)
    assert came is not None and came.read_as in order.READ_AS and len(came.parts) + len(came.unread) == len(EXAMPLES)


def test_her_model_is_asked_nothing_here() -> None:
    source = (ROOT / "core/cognition/which_goes_where.py").read_text(encoding="utf-8")
    assert asks_in(source, "core/cognition/which_goes_where.py") == []
