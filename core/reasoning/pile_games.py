"""Games of taking away, decided by theory, without going through their positions.

A game where each move takes from one number, and no number ever goes back, is several small games played side by side.
Going through it counts every combination of them: six piles of fifty are seventeen thousand million positions. Bryan,
29 November 2026: "Theoretical calculations too, yeah? Physically counting is a lot of computation."

Two theorems decide it from the rules:

- Sprague and Grundy's. Where a player who cannot move loses, each pile has a worth of its own: the least whole number
  that is not the worth of something it can be made into. The first player wins exactly where the worths, added without
  carrying in twos, do not come to nothing. Each pile is then looked at by itself.
- A pile's worth repeats. It depends on the worths of the sizes just below it, as far down as the most that can be
  taken. Where that many in a row come out as that many did before, every one after them does too. Where one move takes
  any number from ``a`` to ``b``, the worth is ``n % (a + b) // a`` outright, however large the pile and the numbers.

Where a player who cannot move wins, the first theorem does not hold, and only a single pile is decided here. Nothing
comes back for anything else.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import reduce
from operator import xor

__all__ = ["ByTheory", "Pile", "Take", "decided_by_theory"]

#: How many takes are looked at in finding how a pile's worth repeats. The slowest of three games that used them all up
#: took 0.62 s here on 29 November 2026.
_MOST_LOOKED_AT = 6_000_000
#: What tells one run of worths from another at a glance. The runs themselves are compared before any is called the same.
_BASE, _MODULUS = 1_000_003, (1 << 61) - 1


@dataclass(frozen=True, slots=True)
class Take:
    """A move that takes ``each`` from a pile, from ``fewest`` to ``most`` times over."""

    name: str
    each: int
    fewest: int
    most: int


@dataclass(frozen=True, slots=True)
class Pile:
    """A number that only goes one way: what it is called, how far it has to go, and what takes from it."""

    name: str
    holds: int
    takes: tuple[Take, ...]


@dataclass(frozen=True, slots=True)
class ByTheory:
    """Who wins, by which moves, and how that is known."""

    first_player_wins: bool
    #: Each a move, with the fewest and the most times over that win. Every winning move is in one of them.
    winning: tuple[tuple[str, int, int], ...]
    why: str


@dataclass(frozen=True, slots=True)
class _Worth:
    """What a pile is worth now, the moves that would leave it worth something else, and how its worth is known."""

    now: int
    leaving: Callable[[int], list[tuple[str, int, int]]]
    why: str


def _least_not_in(worths: set[int]) -> int:
    least = 0
    while least in worths:
        least += 1
    return least


def _won_or_lost(worths: set[int]) -> int:
    """1 where the player to move wins and 0 where they lose, where one who cannot move wins."""
    return int(not worths or 0 in worths)


def _by_formula(pile: Pile, take: Take) -> _Worth:
    """What a pile is worth where its one move takes any number from ``a`` to ``b``."""
    size, a, b = pile.holds // take.each, take.fewest, take.most
    repeats = a + b

    def leaving(worth: int) -> list[tuple[str, int, int]]:
        first, last = a * worth, min(a * worth + a, repeats) - 1
        least, most = size - min(b, size), size - a
        if first > last or least > most:
            return []
        # What can be left is fewer sizes than it takes to repeat, so these are the only places the worth can fall.
        runs = [(max(least, first + at), min(most, last + at)) for at in range(least // repeats * repeats, most + 1, repeats)]
        return [(take.name, size - high, size - low) for low, high in reversed(runs) if low <= high]

    of = pile.name if take.each == 1 else f"how many {take.each}s there are in {pile.name}"
    share = f", shared by {a} and rounded down" if a > 1 else ""
    return _Worth(size % repeats // a, leaving, f"it is worth what is left of {of} on division by {repeats}{share}")


def _by_its_repeating(pile: Pile, worth_of: Callable[[set[int]], int]) -> _Worth | None:
    """What a pile is worth, worked out from nothing up until it repeats or its size is reached; None where neither came."""
    unit = math.gcd(*(take.each for take in pile.takes))
    size = pile.holds // unit
    steps = [(take, take.each // unit, range(take.fewest, min(take.most, size // (take.each // unit)) + 1)) for take in pile.takes]
    if sum(len(times) for _, _, times in steps) > _MOST_LOOKED_AT:
        return None
    taken = sorted({each * time for _, each, times in steps for time in times})
    worths: list[int] = []
    longest = taken[-1] if taken else 1
    falls_off = pow(_BASE, longest, _MODULUS)
    here = kept = 0
    kept_at = -1
    start = period = 0
    for n in range(size + 1):
        if n * len(taken) > _MOST_LOOKED_AT:
            return None
        worths.append(worth_of({worths[n - by] for by in taken if by <= n}))
        here = (here * _BASE + worths[n] - (worths[n - longest] * falls_off if n >= longest else 0)) % _MODULUS
        if n + 1 < longest:
            continue
        if kept_at >= 0 and here == kept and worths[n - longest + 1:] == worths[kept_at - longest + 1:kept_at + 1]:
            start, period = kept_at - longest + 1, n - kept_at
            break
        # The run compared with is moved on as it is doubled, so it comes to lie where the worths repeat, and is kept
        # for as long as they take to.
        if kept_at < 0 or n >= 2 * max(kept_at, 1):
            kept, kept_at = here, n

    def worth(of: int) -> int:
        return worths[of] if of < len(worths) else worths[start + (of - start) % period]

    def leaving(wanted: int) -> list[tuple[str, int, int]]:
        out: list[tuple[str, int, int]] = []
        for take, each, times in steps:
            for time in times:
                if worth(size - each * time) != wanted:
                    continue
                if out and out[-1][0] == take.name and out[-1][2] == time - 1:
                    out[-1] = (take.name, out[-1][1], time)
                else:
                    out.append((take.name, time, time))
        return out

    said = (f"its worth repeats every {period * unit} from {start * unit}, which {longest} in a row the same as before settle"
            if period else "its worth was worked out from nothing up")
    return _Worth(worth(size), leaving, said)


def decided_by_theory(piles: Sequence[Pile], *, stuck_loses: bool) -> ByTheory | None:
    """Who wins a game where each move takes from one pile; None where no theorem here decides it."""
    taken_from = [pile for pile in piles if pile.takes]
    if not taken_from or (not stuck_loses and len(taken_from) > 1):
        return None
    found: list[_Worth] = []
    for pile in taken_from:
        worth = (_by_formula(pile, pile.takes[0]) if stuck_loses and len(pile.takes) == 1
                 else _by_its_repeating(pile, _least_not_in if stuck_loses else _won_or_lost))
        if worth is None:
            return None
        found.append(worth)
    said = "; ".join(f"{pile.name}: {worth.why}, now {worth.now}" for pile, worth in zip(taken_from, found, strict=True))
    if not stuck_loses:
        return ByTheory(bool(found[0].now), tuple(found[0].leaving(0)) if found[0].now else (),
                        f"a size is worth 1 to whoever moves there and wins, and 0 otherwise; {said}")
    together = reduce(xor, (worth.now for worth in found))
    winning = tuple(one for worth in found for one in worth.leaving(worth.now ^ together)) if together else ()
    return ByTheory(bool(together), winning,
                    f"by Sprague and Grundy's theorem, {said}; added without carrying in twos that is {together}, and 0 is lost")
