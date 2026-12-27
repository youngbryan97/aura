"""Read closed, directed travel and process networks described in a question."""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.reasoning.arrival_paths import Connection, earliest_arrival, verifies_arrival


# Times without an a.m. or p.m. qualifier use the 24-hour clock in this form.
_CLOCK = r"(?:[01]\d|2[0-3]):[0-5]\d"
_PLACE = r"[^\W\d_][\w-]*(?: [^\W\d_][\w-]*){0,4}?"
_BOUND = rf"(?P<origin>{_PLACE}) to (?P<destination>{_PLACE})"
_DURATION = re.compile(
    rf"(?:from )?{_BOUND} takes (?P<minutes>[1-9]\d{{0,3}}) minutes?", re.IGNORECASE,
)
_TIMETABLE = re.compile(
    rf"(?:from )?{_BOUND} departs at (?P<depart>{_CLOCK}) and arrives at (?P<arrive>{_CLOCK})", re.IGNORECASE,
)
_ROUTE = re.compile(
    rf"(?:what is the )?(?:fastest route|shortest travel time) from {_BOUND}\?", re.IGNORECASE,
)
_EARLIEST = re.compile(
    rf"(?:what is the )?earliest arrival from {_BOUND} if (?:i|we) start at (?P<start>{_CLOCK})\?",
    re.IGNORECASE,
)
_HEADER = re.compile(r"(?:the )?(?:listed |available )?(?:connections|routes|services):\s*", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ReadRoute:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


def _minutes(clock: str) -> int:
    hour, minute = map(int, clock.split(":"))
    return 60 * hour + minute


def _clock(minutes: int) -> str:
    day, minute = divmod(minutes, 24 * 60)
    hour, minute = divmod(minute, 60)
    return f"{hour:02}:{minute:02}" + (f" on day {day + 1}" if day else "")


def asked_for_route(text: str) -> ReadRoute | None:
    """Require one complete question and a supplied duration or timetable for every leg."""
    if not 0 < len(text) <= 9_000 or text.count("?") != 1:
        return None
    statements = [part.strip() for part in re.split(r"[.\n;]", text) if part.strip()]
    if len(statements) < 2:
        return None
    question = statements.pop()
    if header := _HEADER.match(statements[0]):
        statements[0] = statements[0][header.end():]
        if not statements[0]:
            statements.pop(0)
    request = _EARLIEST.fullmatch(question) or _ROUTE.fullmatch(question)
    if not request or not 1 <= len(statements) <= 128:
        return None
    start = _minutes(request["start"]) if "start" in request.groupdict() else None
    network, names = [], {}
    for statement in statements:
        duration = _DURATION.fullmatch(statement)
        scheduled = _TIMETABLE.fullmatch(statement)
        if duration:
            parsed = duration
            departure, duration_minutes = None, int(duration["minutes"])
        elif scheduled and start is not None:
            parsed = scheduled
            departure = _minutes(scheduled["depart"])
            duration_minutes = _minutes(scheduled["arrive"]) - departure
            if duration_minutes <= 0:
                return None
        else:
            return None
        before, after = parsed["origin"].casefold(), parsed["destination"].casefold()
        names.setdefault(before, parsed["origin"])
        names.setdefault(after, parsed["destination"])
        network.append(Connection(before, after, duration_minutes, departure))

    origin, destination = request["origin"].casefold(), request["destination"].casefold()
    if origin not in names or destination not in names:
        return None
    connections = tuple(network)
    route = earliest_arrival(connections, origin, destination, start or 0)
    if not verifies_arrival(connections, origin, destination, start or 0, route):
        return None
    end = dict(route.labels).get(destination)
    if end is None:
        answer = f"The listed connections give no route from {names[origin]} to {names[destination]}."
    else:
        path = " → ".join([names[origin], *(names[connections[index].destination] for index in route.legs)])
        elapsed = end - (start or 0)
        answer = f"{path} takes {elapsed} {'minute' if elapsed == 1 else 'minutes'}"
        answer += f", arriving at {_clock(end)}." if start is not None else "."
    span = text.rindex(question), text.rindex(question) + len(question)
    return ReadRoute(((span, answer),), "I checked each listed connection and replayed the fastest route if one existed.")
