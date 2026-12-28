"""The parts each swap reaches, read once, give the additions that round after round of runs would have found."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import numpy as np

from core.subject.influence import (
    _digest,
    _numbers_of,
    changed_parts,
    outside_parts,
    repeatable,
    rounds,
    tried_by_nobody,
)


def test_what_moves_a_mover_is_the_next_round():
    # d reaches c, c reaches b, b moves K*. e reaches only itself, and f reaches e.
    reached = {"b": [], "c": ["b|level"], "d": ["c|rows"], "f": ["e|x"], "e": []}
    assert rounds(["b"], reached) == [["b"], ["c"], ["d"]]


def test_a_circle_ends():
    assert rounds(["a"], {"a": ["b|x"], "b": ["a|x"]}) == [["a"], ["b"]]


def test_no_mover_adds_nothing():
    assert rounds([], {"a": ["b|x"]}) == []


def test_an_attribute_of_a_part_held_in_part_is_asked_by_itself():
    # K* holds the rest of `engine`. Only its attribute `gain` moves K*, so what reaches its other attributes is not taken.
    reached = {"near": ["engine|gain"], "far": ["engine|colour"]}
    assert rounds(["engine|gain"], reached) == [["engine|gain"], ["near"]]


def test_only_parts_that_repeat_can_show_a_change():
    first, second = {"a|x": "1", "b|x": "1", "c|x": "1"}, {"a|x": "1", "b|x": "2"}
    assert repeatable(first, second) == {"a|x"}
    assert changed_parts({"a|x": "1", "b|x": "1"}, {"a|x": "9", "b|x": "9"}, repeatable(first, second), "z") == ["a|x"]


def test_the_part_that_was_swapped_is_not_said_to_be_reached():
    control, swapped = {"a|x": "1", "a|y": "1", "b|x": "1"}, {"a|x": "2", "a|y": "2", "b|x": "2"}
    assert changed_parts(control, swapped, control, "a") == ["b|x"]
    assert changed_parts(control, swapped, control, "a|x") == ["b|x"]


def test_any_kind_of_number_kept_is_read_and_a_change_in_the_last_bit_shows():
    for one, two in (
        (0.1, np.nextafter(0.1, 1.0)),
        (True, False),
        ([1.0, 2.0], [1.0, 2.5]),
        ({"a": 1.0}, {"a": 2.0}),
        (deque([1.0]), deque([1.0, 1.0])),
        (np.arange(4.0), np.arange(4.0) + 1.0),
        (SimpleNamespace(level=1.0), SimpleNamespace(level=1.5)),
    ):
        assert _digest(_numbers_of(one, frozenset())) == _digest(_numbers_of(one, frozenset()))
        assert _digest(_numbers_of(one, frozenset())) != _digest(_numbers_of(two, frozenset())), one
    assert _numbers_of("a word", frozenset()) == {}


def test_a_swap_that_no_shard_tried_is_named():
    one = {"enumerated_swaps": ["a", "b", "c"], "results": {"a": {}}}
    two = {"enumerated_swaps": ["a", "b", "c", "late"], "results": {"c": {}}}
    assert tried_by_nobody([one, two]) == ["b", "late"]
    assert tried_by_nobody([one, two, {"enumerated_swaps": [], "results": {"b": {}, "late": {}}}]) == []


def test_a_part_with_two_names_goes_by_the_one_a_snapshot_uses(monkeypatch):
    from core.subject import snapshot

    part, other = SimpleNamespace(level=1.0), SimpleNamespace(level=2.0)
    monkeypatch.setattr(snapshot, "_built_services", lambda: {"the_service": part})
    monkeypatch.setattr(snapshot, "_module_holdings", lambda: {"core.somewhere:_INSTANCE": part, "core.somewhere:_OTHER": other})
    assert sorted(outside_parts(SimpleNamespace(_phases=[]))) == ["module:core.somewhere:_OTHER|level", "the_service|level"]
