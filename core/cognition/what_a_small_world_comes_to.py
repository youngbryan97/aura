"""What a small world comes to: every situation that can follow worked out exactly, when there are few enough to list.

A search looks ahead as far as its time allows and judges where it stops. Where every situation that can follow from
here can be listed, nothing has to be judged: list them all, follow every act from each, and work back from the ends.
That settles each situation outright, with how many turns it takes, and rests on nothing but what each act leads to.

The same working-out serves any world that is finite and fully seen, whoever acts in it:

- a world she acts in alone (a puzzle, a form, a menu): from each situation, whether she can reach a good end and in
  how few acts;
- a world where another side acts against her in turn (a board game): whether she can force a good end however they
  answer, whether they can force a bad one however she does, or neither, and in how many turns under best play on both
  sides (the quicker win, the longer loss);
- a world that deals something of its own between her acts, by known shares (a dealt tile): what she can force, and
  her chance of a good end when she plays for it.

The caller says what a situation is, what each act from it leads to, who decides there, and what an end is worth to
her. Nothing here knows any world. Where there are more situations than ``most``, or the listing runs past its time,
what was not listed counts as neither good nor bad, and the result says it is incomplete.

Suggestions of 23 November 2026, item 9 ("exact solving of small subgames"); Bryan, the same day: as generally
applicable as it can be.
"""
from __future__ import annotations

import time
from array import array
from collections import deque
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import Any

import numpy as np

__all__ = ["AGAINST", "CHANCE", "HERS", "OutcomeBound", "Worked", "WorkedByNumber", "worked_out", "worked_out_by_number"]

#: Who decides at a situation: she does, someone against her does, or the world deals by known shares.
HERS, AGAINST, CHANCE = "hers", "against", "chance"
_WHO = {HERS: 0, AGAINST: 1, CHANCE: 2}
#: How close her chance of a good end must come to settling, a pass to the next, before it is taken as settled: the
#: precision a float holds a share to.
SETTLED_TO = 1e-12


@dataclass(frozen=True, slots=True)
class OutcomeBound:
    """A proved outcome, its exact best-play distance if known, and an upper bound."""

    forced: int | None
    exact_turns: int | None
    within_turns: int | None

    def refutes(self, forced: int, turns: int) -> bool:
        if self.forced is None:
            return False
        if self.forced != forced:
            return True
        if self.exact_turns is not None:
            return self.exact_turns != turns
        return self.within_turns is not None and turns > self.within_turns


def _proved_outcome(forced: int, turns: int, complete: bool) -> OutcomeBound:
    if complete or turns == 0:
        return OutcomeBound(forced, turns, turns if turns >= 0 else None)
    if forced and turns > 0:
        return OutcomeBound(forced, None, turns)
    return OutcomeBound(None, None, None)


@dataclass
class Worked:
    """Every listed situation, worked out. ``forced`` is +1 where she can force a good end, -1 where the other side
    (or the world at its worst) can force a bad one, 0 where neither can; ``turns`` how many acts that takes under best
    play, -1 where neither. ``chance`` is her chance of a good end playing for it, where the world deals."""

    names: dict[Hashable, int]
    states: list[Any] = field(repr=False)
    acts: list[list[tuple[Any, int]]] = field(repr=False)
    who: np.ndarray = field(repr=False)
    forced: np.ndarray = field(repr=False)
    turns: np.ndarray = field(repr=False)
    chance: np.ndarray | None = field(repr=False)
    shares: list[list[float]] = field(repr=False)
    complete: bool = True
    #: Her chance of a good end is known to lie between ``chance`` and ``chance_upper``, each a bound however the
    #: working-out stopped; ``chance_settled`` where the two meet, every situation's to within what a float holds. Where
    #: she may go round and round by choice while another way is a gamble, the bounds may never meet, and it says so.
    chance_upper: np.ndarray | None = field(default=None, repr=False)
    chance_settled: bool = True
    name_of: Callable[[Any], Hashable] = field(default=lambda state: state, repr=False)

    def __len__(self) -> int:
        return len(self.forced)

    def at(self, state: Any) -> int | None:
        return self.names.get(self.name_of(state))

    def what_it_comes_to(self, state: Any) -> tuple[int, int] | None:
        """What a situation comes to for her (+1, -1 or 0) and in how many acts; None where it was not listed."""
        index = self.at(state)
        if index is None:
            return None
        return int(self.forced[index]), int(self.turns[index])

    def proved_outcome(self, state: Any) -> OutcomeBound | None:
        """Keep certified results when part of the graph is still unavailable."""
        result = self.what_it_comes_to(state)
        return _proved_outcome(*result, self.complete) if result is not None else None

    def best(self, state: Any) -> Any:
        """The act whoever decides here takes under best play: for her the quickest forced good end, else the act
        that keeps a good end most likely or a bad one unforced, else the longest way to a bad end; for the side
        against her the same, the other way. None at an end, or where the situation was not listed."""
        index = self.at(state)
        if index is None or not self.acts or not self.acts[index]:
            return None
        hers = self.who[index] != _WHO[AGAINST]

        def preference(child: int) -> tuple:
            # A situation past what was listed comes to neither, as far as anything here knows.
            if child < 0:
                forced, turns, chance = 0, -1, 0.0
            else:
                forced, turns = int(self.forced[child]), int(self.turns[child])
                chance = float(self.chance[child]) if self.chance is not None else 0.0
            if not hers:
                forced, chance = -forced, 1.0 - chance
            if forced > 0:
                return 0, turns, -chance
            if forced == 0:
                return 1, -chance, 0
            return 2, -turns, -chance

        act, _child = min(self.acts[index], key=lambda pair: preference(pair[1]))
        return act


def worked_out(starts: Iterable[Any], next_of: Callable[[Any], Iterable[tuple]],
               end_of: Callable[[Any], float | None], whose: Callable[[Any], str], *,
               name_of: Callable[[Any], Hashable] = lambda state: state, most: int = 1_000_000,
               seconds: float | None = None, keep: bool = True) -> Worked:
    """Every situation reachable from ``starts``, worked out.

    ``next_of(state)`` gives each act from a situation as ``(act, what it leads to)``, or ``(act, what it leads to,
    share)`` where the world deals; ``end_of(state)`` what an end is worth to her (above nought good, below bad,
    nought neither), or None where the situation goes on; ``whose(state)`` who decides there (HERS, AGAINST or
    CHANCE); ``name_of(state)`` one name for one situation. At most ``most`` situations are listed, within
    ``seconds`` where given. With ``keep`` False the situations and acts are not kept, only what each comes to: half a
    million situations of a board ending, kept whole, run to gigabytes beside her."""
    began = time.monotonic()
    names: dict[Hashable, int] = {}
    states: list[Any] = []
    ends: list[float | None] = []
    who = array("b")
    acts: list[list[tuple[Any, int]]] = []
    shares: list[list[float]] = []
    # Each situation's acts as the situations they lead to, end to end, with where each situation's begin.
    leads, begins, counts = array("q"), array("q"), array("q")
    dealt = array("d")
    has_chance = False
    waiting: deque[tuple[int, Any]] = deque()
    complete = True

    def listed(state: Any) -> int:
        nonlocal complete
        name = name_of(state)
        index = names.get(name)
        if index is not None:
            return index
        # Counted against every situation listed: with ``keep`` False none is kept, and a cap counted against what
        # was kept never applied (suggestions of 23 November 2026: asked to stop at 10, it listed 51).
        if len(ends) >= most or (seconds is not None and time.monotonic() - began > seconds):
            complete = False
            return -1
        index = len(ends)
        names[name] = index
        if keep:
            states.append(state)
            acts.append([])
            shares.append([])
        ends.append(None)
        who.append(0)
        begins.append(0)
        counts.append(0)
        waiting.append((index, state))
        return index

    for state in starts:
        # Past a limit, what is left of the situations to start from is not read at all: declining to list them
        # while still reading a large supply of them does not bound the work.
        if listed(state) < 0:
            break
    while waiting:
        if seconds is not None and time.monotonic() - began > seconds:
            # Out of time: what is still waiting is listed and not followed, and comes to neither.
            complete = False
            break
        index, state = waiting.popleft()
        worth = end_of(state)
        if worth is not None:
            ends[index] = float(worth)
            continue
        who[index] = _WHO[whose(state)]
        if who[index] == _WHO[CHANCE] and not has_chance:
            has_chance = True
            dealt = array("d", [0.0]) * len(leads)
        begins[index] = len(leads)
        for step in next_of(state):
            act, after = step[0], step[1]
            child = listed(after)
            share = float(step[2]) if len(step) > 2 and step[2] is not None else 0.0
            leads.append(child)
            if has_chance:
                dealt.append(share)
            counts[index] += 1
            if keep:
                acts[index].append((act, child))
                shares[index].append(share)
    count = len(ends)
    end = np.array([np.nan if e is None else e for e in ends], dtype=np.float64)
    deciding = np.frombuffer(who, dtype=np.int8).copy() if count else np.zeros(0, dtype=np.int8)
    forced = np.zeros(count, dtype=np.int8)
    turns = np.full(count, -1, dtype=np.int32)
    forced[end > 0], forced[end < 0] = 1, -1
    turns[~np.isnan(end)] = 0
    many = np.frombuffer(counts, dtype=np.int64) if count else np.zeros(0, dtype=np.int64)
    # A situation that goes on and offers no act is an end worth nothing to either side.
    owners = np.flatnonzero(np.isnan(end) & (many > 0)).astype(np.int64)
    chance, upper, settled = None, None, True
    if len(owners) and has_chance:
        # Situations were taken up in the order they were listed and their acts kept as they came, so the acts of
        # those that go on lie end to end in that order, each run beginning where ``begins`` says.
        first = np.frombuffer(begins, dtype=np.int64)[owners].copy()
        child = np.frombuffer(leads, dtype=np.int64)
        listed_child = child >= 0
        safe = np.where(listed_child, child, 0)
        kind = deciding[owners]
        for side in (1, -1):
            _forced_by(side, forced, turns, owners, first, safe, listed_child, kind)
        chance, upper, settled = _chance_of_a_good_end(end, owners, first, safe, listed_child, kind,
                                                       np.frombuffer(dealt, dtype=np.float64),
                                                       None if seconds is None else began + seconds,
                                                       evaluated_count=count - len(waiting))
    elif len(owners):
        until = None if seconds is None else began + seconds
        # For a deterministic game the forward array has served its purpose.
        # Reuse it for the reverse links instead of keeping two edge lists.
        first_incoming = array("q", [-1]) * count
        incoming_source = array("q", [0]) * len(leads)
        for parent in map(int, owners):
            if until is not None and time.monotonic() > until:
                complete = False
                break
            start = begins[parent]
            for edge in range(start, start + counts[parent]):
                if until is not None and (edge - start) % 1024 == 0 and time.monotonic() > until:
                    complete = False
                    break
                child = leads[edge]
                if child >= 0:
                    incoming_source[edge] = parent
                    leads[edge] = first_incoming[child]
                    first_incoming[child] = edge
            else:
                continue
            break
        frontier = deque(map(int, np.flatnonzero(forced)))
        preferred = 1 - deciding * 2
        propagated = _propagate_forced(
            frontier, first_incoming, incoming_source, leads, counts, preferred, forced, turns, until=until,
        )
        complete = complete and propagated
    return Worked(names=names, states=states, acts=acts, who=deciding, forced=forced, turns=turns, chance=chance,
                  chance_upper=upper, chance_settled=settled,
                  shares=shares, complete=complete, name_of=name_of)


# ── a world whose situations can be numbered ────────────────────────────────────────────────────────────────────────

@dataclass
class WorkedByNumber:
    """Every situation of a numbered world, worked out: by its number, whether there was one (``listed``), what it
    comes to for her (``forced``, +1, -1 or 0) and in how many acts (``turns``, -1 where neither)."""

    listed: np.ndarray = field(repr=False)
    forced: np.ndarray = field(repr=False)
    turns: np.ndarray = field(repr=False)
    complete: bool = True

    def __len__(self) -> int:
        return int(self.listed.sum())

    def what_it_comes_to(self, number: int) -> tuple[int, int] | None:
        """What the situation numbered so comes to for her and in how many acts; None where no situation has it."""
        if not 0 <= number < len(self.listed) or not self.listed[number]:
            return None
        return int(self.forced[number]), int(self.turns[number])

    def proved_outcome(self, number: int) -> OutcomeBound | None:
        result = self.what_it_comes_to(number)
        return _proved_outcome(*result, self.complete) if result is not None else None


def worked_out_by_number(count: int, situation: Callable[[int], Any], next_of: Callable[[Any], Iterable[int]],
                         end_of: Callable[[Any], float | None], whose: Callable[[Any], str], *,
                         seconds: float | None = None,
                         checked_boundary: Mapping[int, tuple[int, int]] | None = None) -> WorkedByNumber:
    """Every situation of a world whose situations are numbered from nought to ``count``, worked out back from the
    ends.

    A world that can number its situations needs no name kept for each, and no copy of any: ``situation(n)`` makes the
    situation numbered ``n`` when it is asked for, or None where no situation has that number (a placement that cannot
    happen is never listed, and costs nothing past the asking). ``next_of(situation)`` gives the number each act leads
    to; ``end_of`` and ``whose`` are as for ``worked_out``. What is kept is a few numbers a situation and one an act,
    and a queue propagates each settled outcome along incoming edges in order of distance. Any unsettled state
    comes to neither. A world that deals by chance is worked out by
    ``worked_out``, which keeps the shares.

    The caller can supply previously checked boundary results. Their
    outgoing obligations belong to that earlier proof. Distances remain
    ordered jointly with newly discovered outcomes.

    Bryan, 3 December 2026: "With each move, a set of boards becomes impossible ... if both exist, then the non-potential
    board eliminates the potential board"; "compress the information as you do the procedural math? Or immediately
    delete instances that cant exist?"; "make it all as general as possible ... beyond chess"."""
    began = time.monotonic()
    listed = np.zeros(count, dtype=bool)
    forced = np.zeros(count, dtype=np.int8)
    turns = np.full(count, -1, dtype=np.int32)
    # A linked reverse index keeps both the memory and the propagation work
    # proportional to the graph, even when optimal play takes many moves.
    first_incoming = array("q", [-1]) * count
    incoming_source = array("q")
    next_incoming = array("q")
    outstanding = array("q", [0]) * count
    preferred = array("b", [0]) * count
    boundary = checked_boundary or {}
    if any(type(index) is not int or not 0 <= index < count
           or type(value) is not int or type(distance) is not int
           or value not in {-1, 0, 1} or not -1 <= distance < count
           or (bool(value) and distance < 0) or (not value and distance not in {-1, 0})
           for index, (value, distance) in boundary.items()):
        raise ValueError("a boundary must supply a legal outcome and distance for each addressed state")
    frontier = _DistanceFrontier(turns) if boundary else deque()
    complete = True
    for number in range(count):
        if seconds is not None and time.monotonic() - began > seconds:
            complete = False
            break
        state = situation(number)
        if state is None:
            if number in boundary:
                raise ValueError("the boundary has no corresponding situation")
            continue
        listed[number] = True
        if number in boundary:
            forced[number], turns[number] = boundary[number]
            if forced[number]:
                frontier.append(number)
            continue
        worth = end_of(state)
        if worth is not None:
            worth = float(worth)
            if not np.isnan(worth):
                turns[number] = 0
                forced[number] = (worth > 0) - (worth < 0)
                if forced[number]:
                    frontier.append(number)
            continue
        who = whose(state)
        if who == CHANCE:
            raise ValueError("a world that deals by chance is worked out by worked_out, which keeps the shares")
        preferred[number] = 1 if _WHO[who] == _WHO[HERS] else -1
        for successor in next_of(state):
            child = int(successor)
            outstanding[number] += 1
            if not 0 <= child < count:
                complete = False
                continue
            incoming_source.append(number)
            next_incoming.append(first_incoming[child])
            first_incoming[child] = len(incoming_source) - 1

    complete = complete and all(edge < 0 or listed[child] for child, edge in enumerate(first_incoming))
    propagated = _propagate_forced(
        frontier, first_incoming, incoming_source, next_incoming, outstanding, preferred, forced, turns,
        until=None if seconds is None else began + seconds,
    )
    return WorkedByNumber(listed=listed, forced=forced, turns=turns, complete=complete and propagated)


class _DistanceFrontier:
    def __init__(self, turns: np.ndarray) -> None:
        self._turns = turns
        self._pending: list[tuple[int, int]] = []

    def __bool__(self) -> bool:
        return bool(self._pending)

    def append(self, number: int) -> None:
        heappush(self._pending, (int(self._turns[number]), number))

    def popleft(self) -> int:
        return heappop(self._pending)[1]


def _propagate_forced(
    frontier: deque[int] | _DistanceFrontier, first: array, parents: array, following: array, outstanding: array,
    preferred: array | np.ndarray, forced: np.ndarray, turns: np.ndarray, *, until: float | None,
) -> bool:
    """Each finished child informs only the parents that can act into it."""
    notified = 0
    while frontier:
        if until is not None and time.monotonic() > until:
            return False
        child = frontier.popleft()
        side, distance = int(forced[child]), int(turns[child])
        edge = first[child]
        while edge >= 0:
            if until is not None:
                notified += 1
                if notified % 1024 == 0 and time.monotonic() > until:
                    return False
            parent = parents[edge]
            edge = following[edge]
            if forced[parent]:
                continue
            outstanding[parent] -= 1
            # The queue advances in nondecreasing distance. The first
            # favorable child gives the shortest win; the last forced loss
            # gives the longest delay, and every choice must lead to it.
            if preferred[parent] == side or not outstanding[parent]:
                forced[parent] = side
                turns[parent] = distance + 1
                frontier.append(parent)
    return True


def _forced_by(side: int, forced: np.ndarray, turns: np.ndarray, owners: np.ndarray, first: np.ndarray,
               child: np.ndarray, listed_child: np.ndarray, kind: np.ndarray) -> None:
    """The situations from which an end worth ``side`` to her can be forced, back from the ends, a pass a turn: where
    the one who decides wants that end (her for a good end, the side against her for a bad one), any act that leads to
    one; where they do not, or the world deals, every act. Each pass settles exactly the situations one more turn
    away, so the turns counted are those of best play: the quicker forced end, the longer delay."""
    never = np.int32(1 << 30)
    wants = 0 if side > 0 else 1
    while True:
        there = listed_child & (forced[child] == side)
        reaching = np.where(there, turns[child], never)
        soonest = np.minimum.reduceat(reaching, first)
        every = np.minimum.reduceat(there.astype(np.int8), first) == 1
        latest = np.maximum.reduceat(np.where(there, turns[child], -1), first)
        open_ = forced[owners] == 0
        by_any = open_ & (kind == wants) & (soonest < never)
        by_every = open_ & (kind != wants) & every
        if not (by_any.any() or by_every.any()):
            return
        forced[owners[by_any]] = side
        turns[owners[by_any]] = 1 + soonest[by_any]
        forced[owners[by_every]] = side
        turns[owners[by_every]] = 1 + latest[by_every]


def _chance_of_a_good_end(end: np.ndarray, owners: np.ndarray, first: np.ndarray, child: np.ndarray,
                          listed_child: np.ndarray, kind: np.ndarray, share: np.ndarray,
                          until: float | None, *, evaluated_count: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Her chance of a good end from each situation, playing for it against a side that plays against it, with the
    world dealing by its shares, as two bounds and whether they met. From nothing, each pass can only raise a chance
    toward the true one, so it is a bound from below wherever it stops; from certainty, each pass can only lower one,
    a bound from above, once every situation from which no good end can be reached at all is set at nothing. They are
    passed until they meet, every situation's to within what a float holds, or until ``until`` (a time). A cap of as
    many passes as there are situations once stopped a world dealing the same situation again and again short of its
    answer, three in four where it is certain; a pass that moves little is no bound on how far the answer still is, in
    a world that goes round (suggestions of 23 November 2026)."""
    good = ~np.isnan(end) & (end > 0)
    lower = good.astype(np.float64)
    # Whatever no good end can be reached from, along any acts and dealings at all, is nothing for certain; an act
    # leading past what was listed could reach one.
    reaches = good.copy()
    # The unprocessed suffix was assigned a number, but its outcomes have not been read.
    reaches[evaluated_count:] = True
    owner_of = np.repeat(owners, np.diff(np.append(first, len(child))))
    while True:
        more = np.zeros_like(reaches)
        np.logical_or.at(more, owner_of, ~listed_child | reaches[child])
        grown = reaches | more
        if (grown == reaches).all():
            break
        reaches = grown
    upper = np.where(np.isnan(end), reaches.astype(np.float64), good.astype(np.float64))
    totals = np.add.reduceat(share, first)

    def a_pass(chance: np.ndarray, unknown: float) -> np.ndarray:
        theirs = np.where(listed_child, chance[child], unknown)
        best = np.maximum.reduceat(theirs, first)
        worst = np.minimum.reduceat(theirs, first)
        dealt = np.add.reduceat(theirs * share, first) / np.where(totals > 0, totals, 1.0)
        return np.where(kind == 0, best, np.where(kind == 1, worst, dealt))

    while True:
        was_lower, was_upper = lower[owners].copy(), upper[owners].copy()
        lower[owners] = a_pass(lower, 0.0)
        upper[owners] = np.minimum(upper[owners], a_pass(upper, 1.0))
        if float(np.max(upper[owners] - lower[owners])) <= SETTLED_TO:
            return lower, upper, True
        # Each bound only moves one way, and floats are finite: a pass that moves neither will never be followed by
        # one that does, and the bounds stand apart where they are.
        if (lower[owners] == was_lower).all() and (upper[owners] == was_upper).all():
            return lower, upper, False
        if until is not None and time.monotonic() >= until:
            return lower, upper, False
