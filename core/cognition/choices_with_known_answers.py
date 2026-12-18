"""Choices with known answers: how well a chooser picks among options whose worth something that knows better has
worked out, at each budget it is given, how sure it was, and how alike it answers when asked again.

A case is a situation, the options open in it, and what each option truly comes to, as a longer look, a solver that
finished, or the way things went on to turn out has it, on one scale on which more is better for the one choosing. A
chooser is anything that, given a situation and a budget, names an option, and may say how sure it is that the option
is among the best and what it made of each option. Nothing here knows what the situation or the options are.

A case is one of three kinds, by the answers and the margin the caller names as too close to tell apart:

 - clear: the best option beats the next by at least the margin;
 - close: it beats the next by less;
 - a trap: a short look of the one that knows better (``glance``) prefers an option worth less than the best by at least
   the margin, so that what looks best at first is worse further on.

A chooser is scored by what its choices cost (the best option's worth less its choice's, called regret), how often it
chose an option within the margin of the best, how often a choice cost at least what the caller counts as costly, how
far what it made of the options ranks them as the answers do, how near its sureness came to how often it was right
(the Brier score), and, asked the same case twice, how often its two choices differ and by how much their costs differ.
The last of these is its noise (Kahneman, Sibony and Sunstein, "Noise", 2021): error that a chooser unbiased on
average still makes, measured without knowing any answer.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Answer", "Case", "Scored", "kind_of", "put_to", "rank_agreement", "regret"]

CLEAR, CLOSE, TRAP = "clear", "close", "trap"


@dataclass(frozen=True)
class Case:
    """A situation, what each option open in it truly comes to (more is better for the one choosing), and, where
    known, what a short look of the one that knows better made of each."""

    situation: Any
    worth: Mapping[Hashable, float]
    glance: Mapping[Hashable, float] | None = None
    name: str = ""

    def best(self) -> Hashable:
        return max(self.worth, key=self.worth.__getitem__)


@dataclass(frozen=True)
class Answer:
    """A chooser's answer: the option it chose, how sure it was that the choice is among the best (a chance, where it
    says), what it made of each option (where it says), and how long it took."""

    choice: Hashable
    sure: float | None = None
    worth: Mapping[Hashable, float] | None = None
    seconds: float = 0.0


@dataclass(frozen=True)
class Scored:
    """How a chooser did on a set of cases at one budget."""

    budget: float
    cases: int
    regret: float
    best: float
    costly: float
    by_kind: Mapping[str, Mapping[str, float]]
    ranks_alike: float | None = None
    brier: float | None = None
    differs_when_asked_again: float | None = None
    regret_differs_by: float | None = None
    seconds: float = 0.0
    each: tuple[tuple[str, Hashable, float], ...] = field(default=(), repr=False)
    outside_options: int = 0


def regret(case: Case, choice: Hashable) -> float:
    """What a choice cost against the best option: an option the case holds no answer for counts as its worst."""
    worst = min(case.worth.values())
    return max(case.worth.values()) - case.worth.get(choice, worst)


def kind_of(case: Case, close: float) -> str:
    """Clear, close or a trap, by ``close``: the least difference in worth the caller counts as telling two options
    apart."""
    ranked = sorted(case.worth.values(), reverse=True)
    if case.glance:
        known = [option for option in case.glance if option in case.worth]
        if known:
            looked_best = max(known, key=case.glance.__getitem__)
            if ranked[0] - case.worth[looked_best] >= close:
                return TRAP
    if len(ranked) < 2 or ranked[0] - ranked[1] >= close:
        return CLEAR
    return CLOSE


def rank_agreement(said: Mapping[Hashable, float], worth: Mapping[Hashable, float]) -> float | None:
    """Kendall's tau-b between what a chooser made of the options and what they come to, over the options both
    hold: 1 for the same order, -1 for the reverse. None where fewer than two pairs can be compared."""
    options = [o for o in said if o in worth]
    concordant = discordant = tied_said = tied_worth = 0
    for i, a in enumerate(options):
        for b in options[i + 1:]:
            x, y = said[a] - said[b], worth[a] - worth[b]
            if x == 0 and y == 0:
                continue
            if x == 0:
                tied_said += 1
            elif y == 0:
                tied_worth += 1
            elif (x > 0) == (y > 0):
                concordant += 1
            else:
                discordant += 1
    n_said = concordant + discordant + tied_worth
    n_worth = concordant + discordant + tied_said
    if n_said == 0 or n_worth == 0 or concordant + discordant == 0:
        return None
    return (concordant - discordant) / math.sqrt(n_said * n_worth)


def _mean(values: Iterable[float]) -> float | None:
    got = list(values)
    return statistics.fmean(got) if got else None


def put_to(cases: Sequence[Case], chooser: Callable[[Any, float], Answer], budgets: Sequence[float], *, close: float,
           costly: float, twice: bool = False) -> list[Scored]:
    """Each case put to ``chooser`` at each budget (and again, where ``twice``), scored. ``close`` and ``costly`` are
    on the cases' own scale: the least difference that tells two options apart, and the least cost the caller counts
    as a costly choice."""
    if close < 0 or costly <= 0:
        raise ValueError("close must be at least nought and costly above it")
    out = []
    for budget in budgets:
        rows, again = [], []
        for case in cases:
            answer = chooser(case.situation, budget)
            rows.append((case, answer, regret(case, answer.choice)))
            if twice:
                second = chooser(case.situation, budget)
                again.append((answer.choice != second.choice, abs(regret(case, second.choice) - rows[-1][2])))
        out.append(_scored(budget, rows, again, close, costly))
    return out


def _scored(budget: float, rows: list[tuple[Case, Answer, float]], again: list[tuple[bool, float]], close: float,
            costly: float) -> Scored:
    by_kind: dict[str, dict[str, float]] = {}
    # An illegal option cannot tie the best merely because every legal option
    # has the same payoff. Keep the legacy regret scale and count it separately.
    grouped: dict[str, list[tuple[bool, bool, float]]] = {}
    hits = misses = 0
    sure = []
    for case, answer, cost in rows:
        legal = answer.choice in case.worth
        hit = legal and (cost < close or cost == 0)
        hits += hit
        misses += not legal
        grouped.setdefault(kind_of(case, close), []).append((legal, hit, cost))
        if answer.sure is not None:
            sure.append((answer.sure, float(hit)))
    for kind, group in grouped.items():
        by_kind[kind] = {"cases": float(len(group)), "regret": statistics.fmean(cost for _, _, cost in group),
                         "best": sum(hit for _, hit, _ in group) / len(group),
                         "costly": sum((not legal) or cost >= costly for legal, _, cost in group) / len(group),
                         "outside_options": float(sum(not legal for legal, _, _ in group))}
    ranks = [rank_agreement(answer.worth, case.worth) for case, answer, _cost in rows if answer.worth]
    n = len(rows)
    return Scored(
        budget=budget, cases=n,
        regret=statistics.fmean(cost for *_, cost in rows) if rows else 0.0,
        best=hits / n if n else 0.0,
        costly=(misses + sum(answer.choice in case.worth and cost >= costly for case, answer, cost in rows)) / n if n else 0.0,
        by_kind=by_kind,
        ranks_alike=_mean(r for r in ranks if r is not None),
        brier=_mean((p - hit) ** 2 for p, hit in sure),
        differs_when_asked_again=_mean(float(d) for d, _ in again),
        regret_differs_by=_mean(by for _, by in again),
        seconds=statistics.fmean(answer.seconds for _case, answer, _cost in rows) if rows else 0.0,
        each=tuple((case.name, answer.choice, cost) for case, answer, cost in rows),
        outside_options=misses,
    )
