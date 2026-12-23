"""Whether what comes back after a stop is the one that was stopped.

Several lives are lived from the same empty beginning, each with its own
events. Each is stopped whole. Later its folder is copied somewhere else and a
new process starts from the copy. Beside them, a process starts with nothing.
Three questions are asked of what was read before the stop and after the start:

    whose      are her readings after the start like her own from before, more
               than like the other lives'? Only the pattern across lives is
               compared, so a reading that every start resets says nothing.
    told       from what she says of her past, with nothing re-told, can the
               life be named by somebody who has only the words said in it?
    empty      is she nearer to what she was than a start with nothing is?

A program answers all three. No model reads anything here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from itertools import permutations
from math import comb
from typing import Any

import numpy as np

__all__ = ["judge_gap", "nearer_than_empty", "told_life", "whose_readings"]

#: Up to this many lives every way of pairing them is counted; past it the pairings are drawn.
_ALL_PAIRINGS_TO = 8
_DRAWN = 40_000


def _across_lives(rows: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """Each life's readings as distances from the lives' own middle, in units of `spread`."""
    return (rows - rows.mean(axis=0)) / spread


def _table(readings: Sequence[Mapping[str, float]], names: Sequence[str]) -> np.ndarray:
    return np.asarray([[float(row[name]) for name in names] for row in readings], dtype=np.float64)


def _shared(*groups: Sequence[Mapping[str, float]]) -> list[str]:
    everywhere = set.intersection(*(set(row) for group in groups for row in group))
    return sorted(everywhere)


def whose_readings(before: Sequence[Mapping[str, float]], after: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """Match the readings after to the lives before. One-sided, over every pairing of the lives."""
    count = len(before)
    if count != len(after) or count < 3:
        raise ValueError("each life needs one reading before and one after, and there have to be three lives")
    names = _shared(before, after)
    was, now = _table(before, names), _table(after, names)
    moves = was.std(axis=0) > 1e-9
    if not moves.any():
        return {"measured": False, "why": "no reading differed between the lives before the stop"}
    spread = was[:, moves].std(axis=0)
    a, b = _across_lives(was[:, moves], spread), _across_lives(now[:, moves], spread)
    distance = ((a[:, None, :] - b[None, :, :]) ** 2).mean(axis=2)
    lives = np.arange(count)
    own = float(distance[lives, lives].sum())
    if count <= _ALL_PAIRINGS_TO:
        pairings = np.asarray(list(permutations(range(count))))
    else:
        rng = np.random.default_rng(0)
        pairings = np.vstack([lives, *(rng.permutation(count) for _ in range(_DRAWN))])
    totals = distance[lives, pairings].sum(axis=1)
    return {
        "measured": True,
        "readings": int(moves.sum()),
        "named_right": int((distance.argmin(axis=0) == lives).sum()),
        "lives": count,
        "p": float((totals <= own + 1e-12).mean()),
    }


def nearer_than_empty(
    before: Sequence[Mapping[str, float]],
    after: Sequence[Mapping[str, float]],
    empty: Sequence[Mapping[str, float]],
) -> dict[str, Any]:
    """For each life, is she nearer to what she was than a start with nothing is? An exact sign test over lives."""
    names = _shared(before, after, empty)
    was, now, blank = _table(before, names), _table(after, names), _table(empty, names).mean(axis=0)
    moves = was.std(axis=0) > 1e-9
    if not moves.any():
        return {"measured": False, "why": "no reading differed between the lives before the stop"}
    spread = was[:, moves].std(axis=0)
    hers = (((now - was)[:, moves] / spread) ** 2).mean(axis=1)
    blanks = (((blank - was)[:, moves] / spread) ** 2).mean(axis=1)
    nearer, further = int((hers < blanks).sum()), int((hers > blanks).sum())
    asked = nearer + further
    p = sum(comb(asked, k) for k in range(nearer, asked + 1)) / 2**asked if asked else 1.0
    return {"measured": True, "nearer": nearer, "further": further, "p": p}


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z]+", text.casefold()) if len(word) > 3}


def told_life(answers: Sequence[str], said: Sequence[Sequence[str]], asked: Sequence[str]) -> int | None:
    """The life whose own words the answers use most, or None where no life stands out.

    A word counts for a life if it was said in that life and in no other, and
    not in the questions asked now. The scorer has the words that were said and nothing else.
    """
    spoken = [_words(" ".join(lines)) for lines in said]
    own = [
        words - set().union(*(other for j, other in enumerate(spoken) if j != i)) - _words(" ".join(asked))
        for i, words in enumerate(spoken)
    ]
    used = _words(" ".join(answers))
    found = [len(used & words) for words in own]
    best = max(found)
    return found.index(best) if best and found.count(best) == 1 else None


def judge_gap(record: Mapping[str, Any], *, bar: float = 0.01) -> dict[str, Any]:
    """The verdict on a whole run. `record` is what tools/run_across_a_gap.py writes."""
    lives = record["lives"]
    before, after = [life["before"] for life in lives], [life["after"] for life in lives]
    whose = whose_readings(before, after)
    empty = nearer_than_empty(before, after, [twin["readings"] for twin in record["empty"]])
    said = [life["said"] for life in lives]
    named = [told_life(life["told"], said, record["asked"]) for life in lives]
    right, count = sum(name == i for i, name in enumerate(named)), len(lives)
    chance = sum(comb(count, k) * (1 / count) ** k * (1 - 1 / count) ** (count - k) for k in range(right, count + 1))
    blank = [told_life(twin["told"], said, record["asked"]) for twin in record["empty"]]
    told = {"named": named, "right": right, "of": count, "p": chance, "an_empty_start_named": blank}
    holds = [
        bool(whose.get("measured")) and whose["p"] < bar,
        bool(empty.get("measured")) and empty["p"] < bar,
        chance < bar and all(name is None for name in blank),
    ]
    return {"whose": whose, "empty": empty, "told": told, "holds": all(holds), "each": holds, "bar": bar}
