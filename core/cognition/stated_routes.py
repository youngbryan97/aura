"""Read closed, directed travel and process networks described in a question."""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.reasoning.arrival_paths import Connection, earliest_arrival, verifies_arrival
from core.utils.english_cardinals import read_spoken_integer


# Times without an a.m. or p.m. qualifier use the 24-hour clock in this form.
_CLOCK = r"(?:[01]\d|2[0-3]):[0-5]\d"
_PLACE = r"[^\W\d_][\w-]*(?: [^\W\d_][\w-]*){0,4}?"
_BOUND = rf"(?P<origin>{_PLACE}) to (?P<destination>{_PLACE})"
_VIA = rf"(?: via (?P<waypoints>{_PLACE}(?: then {_PLACE}){{0,6}}))?"
_DURATION = re.compile(
    rf"(?:from )?{_BOUND} takes (?P<duration>.+)", re.IGNORECASE,
)
_TIMETABLE = re.compile(
    rf"(?:from )?{_BOUND} departs at (?P<depart>{_CLOCK}) and arrives at (?P<arrive>{_CLOCK})", re.IGNORECASE,
)
_ROUTE = re.compile(
    rf"(?:what is the )?(?:fastest route|shortest travel time) from {_BOUND}{_VIA}\?", re.IGNORECASE,
)
_EARLIEST = re.compile(
    rf"(?:what is the )?earliest arrival from {_BOUND}{_VIA} if (?:i|we) start at (?P<start>{_CLOCK})\?",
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


_UNITS = re.compile(
    r"(?P<hours>[\w -]+?) hours?(?: and (?P<extra>[\w -]+?) minutes?)?|(?P<minutes>[\w -]+?) minutes?",
    re.I,
)


def _duration_minutes(text: str) -> int | None:
    found = _UNITS.fullmatch(text)
    if found is None:
        return None
    total = 0
    for name, scale in (("hours", 60), ("extra", 1), ("minutes", 1)):
        if not (words := found[name]):
            continue
        if re.fullmatch(r"[0-9]{1,4}", words):
            number = int(words)
        else:
            number = 1 if words.casefold() in {"a", "an"} else read_spoken_integer(words)
        if number is None or number <= 0:
            return None
        total += number * scale
    return total if total <= 100_000 else None


def asked_for_route(text: str) -> ReadRoute | None:
    """Require one complete question and a supplied duration or timetable for every leg."""
    if not 0 < len(text) <= 9_000 or text.count("?") != 1:
        return None
    statements = [part.strip() for part in re.split(r"[.\n;]|(?<=\?)\s+", text) if part.strip()]
    if len(statements) < 2:
        return None
    questions = [part for part in statements if part.endswith("?")]
    if len(questions) != 1:
        return None
    question, = questions
    statements.remove(question)
    if not statements:
        return None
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
            departure, duration_minutes = None, _duration_minutes(duration["duration"])
            if duration_minutes is None:
                return None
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
    waypoints = re.split(r" then ", request["waypoints"].casefold()) if request["waypoints"] else []
    stops = [origin, *waypoints, destination]
    if any(name not in names for name in stops):
        return None
    connections = tuple(network)
    arrival = start or 0
    path = [names[origin]]
    for before, after in zip(stops, stops[1:]):
        route = earliest_arrival(connections, before, after, arrival)
        if not verifies_arrival(connections, before, after, arrival, route):
            return None
        end = dict(route.labels).get(after)
        if end is None:
            answer = f"The listed connections give no route from {names[before]} to {names[after]} at that stage."
            break
        path.extend(names[connections[index].destination] for index in route.legs)
        arrival = end
    else:
        elapsed = arrival - (start or 0)
        answer = f"{' → '.join(path)} takes {elapsed} {'minute' if elapsed == 1 else 'minutes'}"
        answer += f", arriving at {_clock(arrival)}." if start is not None else "."
    span = text.rindex(question), text.rindex(question) + len(question)
    how = "I checked the listed connections and replayed the fastest route if one existed."
    if waypoints:
        how = "I checked every required stop in order. Arriving earlier at a stop leaves every later departure available."
    return ReadRoute(((span, answer),), how)
