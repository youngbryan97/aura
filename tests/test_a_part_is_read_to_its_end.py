"""Whatever a held part keeps, a change in it shows: the closure test cannot call a part unmoved that it did not read.

On seed 71 (28 December) 46 fields of the parts K* holds changed between saved moments without one of the numbers read
off those parts changing.
"""

from __future__ import annotations

import enum
import itertools
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest

from core.subject.whole_state import TEXT, state_digests

pytestmark = pytest.mark.unit


class Mood(enum.Enum):
    CALM = 1
    WARY = 2


@dataclass
class Note:
    weight: float
    said: str = "blue"
    tags: list = field(default_factory=list)


class Slotted:
    __slots__ = ("level",)

    def __init__(self, level: float) -> None:
        self.level = level


class Private:
    """Keeps its number where only its own class looks, and fails in its own way for any other name."""

    __slots__ = ("__level",)

    def __init__(self, level: float) -> None:
        self.__level = level

    def __getattr__(self, name: str) -> float:
        raise AttributeError(name) if name.endswith("__") else NameError(name)


def _drawn(times: int) -> random.Random:
    stream = random.Random(3)
    for _ in range(times):
        stream.random()
    return stream


def _generator(times: int) -> np.random.Generator:
    stream = np.random.default_rng(3)
    stream.random(times)
    return stream


def _count(times: int) -> itertools.count:
    counter = itertools.count()
    for _ in range(times):
        next(counter)
    return counter


def _deep(value: float) -> dict:
    inner: dict = {"level": value}
    for _ in range(12):
        inner = {"next": [inner]}
    return inner


@pytest.mark.parametrize(
    ("one", "same", "two"),
    [
        (0.1, 0.1, float(np.nextafter(0.1, 1.0))),
        (True, True, False),
        (2**70, 2**70, 2**70 + 1),
        (deque([Note(1.0), Note(2.0)]), deque([Note(1.0), Note(2.0)]), deque([Note(1.5), Note(2.0)])),
        ({"a": {"b": 1.0}}, {"a": {"b": 1.0}}, {"a": {"b": 2.0}}),
        (_deep(1.0), _deep(1.0), _deep(2.0)),
        (np.arange(9000.0), np.arange(9000.0), np.where(np.arange(9000) == 8999, 0.0, np.arange(9000.0))),
        (np.array([Note(1.0), None], dtype=object), np.array([Note(1.0), None], dtype=object), np.array([Note(2.0), None], dtype=object)),
        (_drawn(1), _drawn(1), _drawn(2)),
        (_generator(1), _generator(1), _generator(2)),
        (_count(1), _count(1), _count(2)),
        (Slotted(1.0), Slotted(1.0), Slotted(2.0)),
        (Private(1.0), Private(1.0), Private(2.0)),
        ({"n": 1.0, "lock": threading.Lock()}, {"n": 1.0, "lock": threading.Lock()}, {"n": 2.0, "lock": threading.Lock()}),
        ({3, 1, 2}, {1, 2, 3}, {1, 2, 4}),
        ([1.0, [2.0]], [1.0, [2.0]], [[1.0], 2.0]),
        (SimpleNamespace(a=1.0, b=2.0), SimpleNamespace(b=2.0, a=1.0), SimpleNamespace(a=2.0, b=1.0)),
    ],
)
def test_a_change_anywhere_in_it_shows_and_the_same_thing_reads_the_same(one, same, two):
    assert state_digests(one) == state_digests(same)
    assert state_digests(one)[""] != state_digests(two)[""]


def test_tensors_and_sparse_matrices_are_read():
    torch = pytest.importorskip("torch")
    sparse = pytest.importorskip("scipy.sparse")
    for made in (lambda x: torch.tensor([1.0, x]), lambda x: torch.tensor([1.0, x], dtype=torch.bfloat16), lambda x: sparse.csr_matrix([[0.0, x]])):
        assert state_digests(made(2.0)) == state_digests(made(2.0)) != state_digests(made(3.0))


def test_words_are_read_apart_from_numbers():
    # An identifier made at random differs between two untouched rolls, and must not hide the numbers beside it.
    one, two = state_digests(Note(1.0, "a7f3")), state_digests(Note(1.0, "09bc"))
    assert one[""] == two[""] and one[TEXT] != two[TEXT]
    assert state_digests(Mood.CALM)[TEXT] != state_digests(Mood.WARY)[TEXT]
    assert set(state_digests("a word")) == {TEXT} and set(state_digests(1.0)) == {""}


def test_the_first_thing_put_into_something_empty_shows():
    for empty, first in (([], [None]), ([], ["a"]), ({}, {"a": 1.0}), (None, 1.0), (None, [])):
        assert state_digests(empty)[""] != state_digests(first)[""]
    assert "" in state_digests(None) and "" not in state_digests("a"), "a word where nothing was is seen to be there"


def test_words_that_run_together_are_two_words():
    assert state_digests(["ab", "c"]) != state_digests(["a", "bc"])


@pytest.mark.parametrize("clock", [time.time, time.time_ns, lambda: int(time.time() * 1000), lambda: time.monotonic() + 0.5])
def test_an_instant_is_not_a_change(clock):
    one, two = {"at": clock(), "n": 1.0}, {"at": clock() + 60, "n": 1.0}
    if any(isinstance(at, float) and at.is_integer() for at in (one["at"], two["at"])):
        pytest.skip("a clock that stood on a whole second")
    assert state_digests(one) == state_digests(two)
    assert state_digests(one) != state_digests({**one, "n": 2.0})


def test_a_change_in_a_private_slot_is_a_difference_between_copies():
    from core.subject.copies import identical

    assert identical(Private(1.0), Private(1.0)) and not identical(Private(1.0), Private(2.0))


def test_what_has_no_state_to_carry_is_left_out():
    one, two = ({"n": 1.0, "lock": threading.Lock(), "do": call} for call in (len, print))
    assert state_digests(one) == state_digests(two)


def test_another_part_kept_inside_is_not_read_as_this_one():
    other = Note(1.0)
    holder = {"mine": 1.0, "other": other}
    before = state_digests(holder, frozenset({id(other)}))
    other.weight = 9.0
    assert state_digests(holder, frozenset({id(other)})) == before


def test_what_holds_itself_ends():
    ring: list = [1.0]
    ring.append(ring)
    assert state_digests(ring)[""]


def test_which_file_a_record_stands_in_is_no_part_of_what_is_held():
    from core.runtime.file_read_gateway import StableFileIdentity

    one = StableFileIdentity(device=1, inode=100, size=40, modified_ns=1, changed_ns=1)
    again = StableFileIdentity(device=1, inode=101, size=40, modified_ns=2, changed_ns=2)
    longer = StableFileIdentity(device=1, inode=100, size=41, modified_ns=1, changed_ns=1)
    assert state_digests(one) == state_digests(again) != state_digests(longer)
