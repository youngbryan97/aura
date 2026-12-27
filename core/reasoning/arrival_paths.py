"""Minimum arrival time on a finite directed network where waiting is allowed."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush


@dataclass(frozen=True, slots=True)
class Connection:
    origin: str
    destination: str
    minutes: int
    departure: int | None = None

    def arrive(self, ready: int) -> int | None:
        if self.departure is None:
            return ready + self.minutes
        return self.departure + self.minutes if ready <= self.departure else None


@dataclass(frozen=True, slots=True)
class Arrival:
    legs: tuple[int, ...]
    labels: tuple[tuple[str, int], ...]


def _valid(network: tuple[Connection, ...], start: int) -> bool:
    return (type(start) is int and start >= 0 and 1 <= len(network) <= 128
            and all(leg.origin and leg.destination and 0 < leg.minutes <= 100_000
                    and (leg.departure is None or 0 <= leg.departure <= 100_000) for leg in network))


def earliest_arrival(network: tuple[Connection, ...], origin: str, destination: str, start: int) -> Arrival:
    """Return a route and a lower bound at every reachable stop."""
    if not _valid(network, start) or not origin or not destination:
        raise ValueError("The network needs bounded nonnegative times and positive durations.")
    outgoing = defaultdict(list)
    for index, leg in enumerate(network):
        outgoing[leg.origin].append((index, leg))
    labels = {origin: start}
    previous: dict[str, int] = {}
    pending = [(start, origin)]
    while pending:
        at, here = heappop(pending)
        if labels[here] != at:
            continue
        for index, leg in outgoing[here]:
            candidate = leg.arrive(at)
            if candidate is None or (leg.destination in labels and labels[leg.destination] <= candidate):
                continue
            labels[leg.destination] = candidate
            previous[leg.destination] = index
            heappush(pending, (candidate, leg.destination))

    route = []
    cursor = destination
    while cursor != origin and cursor in previous:
        index = previous[cursor]
        route.append(index)
        cursor = network[index].origin
    return Arrival(tuple(reversed(route)), tuple(sorted(labels.items())))


def verifies_arrival(network: tuple[Connection, ...], origin: str, destination: str,
                     start: int, answer: Arrival) -> bool:
    """Replay the path and check a lower bound against every stated connection.

    A later arrival can only delay an onward connection or miss its departure.
    The edge inequalities therefore bound all feasible routes, including ones
    the planner did not expand.
    """
    if not _valid(network, start):
        return False
    labels = dict(answer.labels)
    if len(labels) != len(answer.labels) or labels.get(origin) != start:
        return False
    for leg in network:
        if leg.origin in labels and (next_time := leg.arrive(labels[leg.origin])) is not None:
            if leg.destination not in labels or labels[leg.destination] > next_time:
                return False
    if destination not in labels:
        return not answer.legs
    here, time = origin, start
    for index in answer.legs:
        if not 0 <= index < len(network):
            return False
        leg = network[index]
        if leg.origin != here or (arrival := leg.arrive(time)) is None:
            return False
        here, time = leg.destination, arrival
    return here == destination and time == labels[destination]
