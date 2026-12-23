"""Whether what keeps her organized is hers, and what lasts when each process of hers is stopped.

A living thing keeps itself going: what it does keeps the parts that do it.
Machines are mostly kept from outside. So every process of hers is stopped by
itself in matched copies of one moment, and two things are read against copies
with nothing stopped.

    keeps      which of her ten domains leaves the range it stays in with
               nothing stopped, and does not come back. A domain that only
               stops moving has not left its range, and that is counted apart.
    is kept    which other processes then do less of their own work than they
               did in any copy with nothing stopped.

The second gives an arrow from each process to those it keeps going. The
largest set in which every process is reached from every other is the part of
her that keeps itself (Montevil and Mossio, "Biological organisation as
closure of constraints", Journal of Theoretical Biology 372, 2015). What is
supplied from outside is granted beforehand and named in `SUPPLIED`.

If she lasts as well without any one of them, nothing here is kept by her.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import ceil, comb, log2
from typing import Any

import numpy as np

from core.utils.directed_graph import strong_components

__all__ = ["AGAIN", "SUPPLIED", "judge_maintenance", "moments_needed", "spread_of"]

#: What she does not do for herself. None can be stopped to see: she ends with it.
SUPPLIED: tuple[str, ...] = (
    "electric power and cooling",
    "the computer and its operating system",
    "the program she runs in, and starting it again after it ends",
    "the disk her records are kept on",
    "her language model's weights, trained by others",
    "repairs to her code that she did not make",
)

#: A copy with nothing stopped, run a second time as if it were one more process. It has to keep nothing.
AGAIN: str = "nothing (a second time)"

#: Numbers added in another order when a copy is put back differ by less than this (core/subject/clamp.py).
_SAME: float = 1e-6


def spread_of(rows: np.ndarray) -> np.ndarray:
    """How far each reading moves in ordinary life, with 1 where it never moves, so nothing is divided by nothing."""
    spread = np.asarray(rows, dtype=np.float64).std(axis=0)
    return np.where(spread > _SAME, spread, 1.0)


def _late(turns: int) -> slice:
    """The second half of the stretch: a process stopped a moment ago has not shown yet what lasts without it."""
    return slice(turns // 2, turns)


def _out_and_stays_out(rows: np.ndarray, kept: np.ndarray, moment: int) -> np.ndarray:
    """Which readings of one copy are outside the range of the other moments' untouched copies on every late turn."""
    others = np.delete(kept, moment, axis=0).reshape(-1, kept.shape[-1])
    slack = _SAME * np.maximum(1.0, np.abs(others).max(axis=0))
    beyond = (rows < others.min(axis=0) - slack) | (rows > others.max(axis=0) + slack)
    return beyond.all(axis=0)


def _sign(more: int, less: int) -> float:
    """The chance of at least this many of one kind if either were as likely. Ties say nothing and are left out."""
    asked = more + less
    return sum(comb(asked, k) for k in range(more, asked + 1)) / 2**asked if asked else 1.0


def _holm(chances: Mapping[Any, float], bar: float) -> set[Any]:
    """Which of many questions pass together at `bar` (Holm, Scandinavian Journal of Statistics 6, 1979)."""
    passed: set[Any] = set()
    ranked = sorted(chances, key=lambda one: chances[one])
    for place, one in enumerate(ranked):
        if chances[one] > bar / (len(ranked) - place):
            break
        passed.add(one)
    return passed


def moments_needed(questions: int, bar: float) -> int:
    """The fewest moments at which even one answer that never varied could pass, asked among this many questions."""
    return ceil(log2(max(1, questions) / bar))


def judge_maintenance(
    readings: Mapping[str, np.ndarray],
    work: Mapping[str, np.ndarray],
    domains: Mapping[str, slice],
    workers: tuple[str, ...],
    *,
    bar: float = 0.01,
) -> dict[str, Any]:
    """The verdict on a whole run.

    `readings[""]` are the copies with nothing stopped and `readings[process]` those without it, each by moment, turn
    and reading. `work` is keyed the same, by moment, turn and worker, in the order of `workers`.
    """
    late = _late(readings[""].shape[1])
    kept, moments = np.asarray(readings[""], dtype=np.float64)[:, late], readings[""].shape[0]
    if moments < 3:
        raise ValueError("a range needs the untouched copies of at least two other moments")
    calm = np.asarray([_out_and_stays_out(kept[i], kept, i) for i in range(moments)])
    usual = np.asarray(work[""], dtype=np.float64)[:, late].mean(axis=1)
    least = np.asarray([np.delete(usual, i, axis=0).min(axis=0) for i in range(moments)])
    steps = np.abs(np.diff(kept, axis=1)).sum(axis=1)

    leaves: dict[tuple[str, str], float] = {}
    share: dict[tuple[str, str], float] = {}
    still: dict[tuple[str, str], int] = {}
    idles: dict[tuple[str, str], float] = {}
    for process in (one for one in readings if one):
        rows = np.asarray(readings[process], dtype=np.float64)[:, late]
        out = np.asarray([_out_and_stays_out(rows[i], kept, i) for i in range(moments)])
        moved = np.abs(np.diff(rows, axis=1)).sum(axis=1)
        for domain, columns in domains.items():
            now, before = out[:, columns].mean(axis=1), calm[:, columns].mean(axis=1)
            leaves[process, domain] = _sign(int((now > before).sum()), int((now < before).sum()))
            share[process, domain] = float((now - before).mean())
            still[process, domain] = int(((moved[:, columns] <= _SAME) & (steps[:, columns] > _SAME)).any(axis=1).sum())
        does = np.asarray(work[process], dtype=np.float64)[:, late].mean(axis=1)
        for place, worker in enumerate(workers):
            if worker == process:
                continue
            fell = int((does[:, place] < least[:, place] - _SAME).sum())
            fell_untouched = int((usual[:, place] < least[:, place] - _SAME).sum())
            idles[process, worker] = _sign(fell, moments - fell) if fell > fell_untouched else 1.0

    gone, slowed = _holm(leaves, bar), _holm(idles, bar)
    processes = [one for one in readings if one and one != AGAIN]
    keeps = {
        one: {domain: round(share[one, domain], 4) for domain in domains if (one, domain) in gone} for one in processes
    }
    arrows = {one: sorted(worker for worker in workers if (one, worker) in slowed) for one in processes}
    every = {one: arrows.get(one, []) for one in {*processes, *workers}}
    closed = max((sorted(part) for part in strong_components(every) if len(part) > 1), key=len, default=[])
    control = [domain for domain in domains if (AGAIN, domain) in gone] + [w for w in workers if (AGAIN, w) in slowed]
    needed = [one for one in processes if keeps[one]]
    fewest = moments_needed(max(len(leaves), len(idles)), bar)
    why = f"copies with nothing stopped differed in {control}" if control else ""
    if moments < fewest:
        why = f"{moments} moments cannot show that anything is kept: with this many questions it takes at least {fewest}"
    held = {domain: [one for one in processes if domain in keeps[one]] for domain in domains}
    return {
        "measured": not why,
        "why": why,
        "moments": moments,
        "keeps": {one: keeps[one] for one in needed},
        "lasts_without": [one for one in processes if not keeps[one]],
        "kept_by": held,
        "kept_by_none": [domain for domain, by in held.items() if not by],
        "stands_still_without": {
            one: found for one in processes if (found := [d for d in domains if still[one, d] == moments])
        },
        "keeps_going": {one: arrows[one] for one in processes if arrows[one]},
        "keep_each_other": closed,
        "supplied_from_outside": list(SUPPLIED),
        "holds": not why and bool(needed),
        "bar": bar,
    }
