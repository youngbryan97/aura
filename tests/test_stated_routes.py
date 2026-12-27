"""Check the whole-question reader and verify travel plans against independent bounds."""

from dataclasses import replace
from random import Random

import pytest

from core.cognition.stated_routes import asked_for_route
from core.reasoning.arrival_paths import Connection, earliest_arrival, verifies_arrival

TIMETABLE = (
    "Available connections:\n"
    "Old Mill to Garden Gate departs at 09:30 and arrives at 09:43.\n"
    "From Old Mill to East Pier takes 7 minutes.\n"
    "East Pier to Garden Gate departs at 09:10 and arrives at 09:21.\n"
    "East Pier to Garden Gate departs at 09:06 and arrives at 09:09.\n"
    "Earliest arrival from Old Mill to Garden Gate if I start at 09:02?"
)


def test_waiting_and_a_missed_connection_are_included_in_the_answer():
    result = asked_for_route(TIMETABLE)
    answer, = result.answers
    assert TIMETABLE[slice(*answer[0])] == "Earliest arrival from Old Mill to Garden Gate if I start at 09:02?"
    assert answer[1] == "Old Mill → East Pier → Garden Gate takes 19 minutes, arriving at 09:21."
    missed = asked_for_route(TIMETABLE.replace("start at 09:02", "start at 09:05"))
    assert "Old Mill → Garden Gate takes 38 minutes" in missed.answers[0][1]


def test_required_stops_can_be_composed_when_the_question_comes_first():
    text = (
        "Earliest arrival from Yard to Union via Lab then Pier if we start at 07:00?\n"
        "Yard to Union takes seven minutes. Yard to Pier takes ten minutes. Yard to Lab takes twenty minutes. "
        "Lab to Pier departs at 07:25 and arrives at 07:39. Lab to Pier takes an hour and fifteen minutes. "
        "Pier to Union takes forty minutes."
    )
    result = asked_for_route(text)
    (span, answer), = result.answers
    assert answer == "Yard → Lab → Pier → Union takes 79 minutes, arriving at 08:19."
    assert text[slice(*span)].startswith("Earliest arrival")
    assert "no route" in asked_for_route(text.replace("via Lab then Pier", "via Pier then Lab")).answers[0][1]


def test_spoken_duration_is_read_with_the_whole_unit_and_a_closed_relation():
    text = "Fastest route from Yard to Union? Yard to Union takes two hours and five minutes."
    assert asked_for_route(text).answers[0][1] == "Yard → Union takes 125 minutes."
    assert asked_for_route(text.replace("takes two", "takes about two")) is None
    assert asked_for_route(text.replace("five minutes", "five minutes or longer")) is None


@pytest.mark.usefixtures("grammars_loaded")
def test_the_ordinary_reader_solves_the_given_network():
    from core.cognition.settled_from_the_words import settled_parts

    request = ("Assembly to Inspection takes 34 minutes. Packing to Inspection takes 4 minutes. "
               "From Assembly to Packing takes 7 minutes. Fastest route from Assembly to Inspection?")
    reading, = settled_parts(request)
    assert reading.answer == "Assembly → Packing → Inspection takes 11 minutes."
    assert reading.span[0] == request.index("Fastest")
    backwards = request.replace("route from Assembly to Inspection?", "route from Inspection to Assembly?")
    assert "no route" in asked_for_route(backwards).answers[0][1]


@pytest.mark.parametrize("edited", [
    TIMETABLE.replace("09:30", "9"),
    TIMETABLE.replace("09:43", "09:03"),
    TIMETABLE.replace("minutes.", "minutes unless the gate is closed."),
    TIMETABLE.replace("Available connections:", "Here are a few ideas. Some services are missing."),
    TIMETABLE + " Also book a ticket.",
    TIMETABLE.replace("start at 09:02?", "start at 09:02 and avoid East Pier?"),
    TIMETABLE.replace("from Old Mill to Garden Gate if I start at 09:02?", "from Hilltop to Garden Gate if I start at 09:02?"),
])
def test_unread_constraints_are_never_dropped(edited):
    assert asked_for_route(edited) is None


def test_replay_and_the_lower_bound_have_to_agree():
    network = (Connection("u", "v", 21), Connection("u", "w", 4), Connection("w", "v", 2, 5))
    answer = earliest_arrival(network, "u", "v", 0)
    assert answer.legs == (1, 2) and dict(answer.labels)["v"] == 7
    assert verifies_arrival(network, "u", "v", 0, answer)
    slower = replace(answer, legs=(0,), labels=(("u", 0), ("w", 4), ("v", 21)))
    assert not verifies_arrival(network, "u", "v", 0, slower)
    assert not verifies_arrival(network, "u", "v", 0, replace(answer, legs=(0,)))
    changed = (*network[:2], replace(network[2], departure=2))
    assert not verifies_arrival(changed, "u", "v", 0, answer)


def test_checked_arrivals_match_exhaustive_paths_on_unseen_networks():
    rng = Random(1824)
    nodes = tuple("abcdef")

    def walk(network, here, at, visited):
        if here == "f":
            return at
        arrivals = []
        for item in network:
            if item.origin != here or item.destination in visited:
                continue
            if item.departure is None:
                following = at + item.minutes
            elif item.departure >= at:
                following = item.departure + item.minutes
            else:
                continue
            reached = walk(network, item.destination, following, visited | {item.destination})
            if reached is not None:
                arrivals.append(reached)
        return min(arrivals, default=None)

    for _ in range(100):
        network = tuple(Connection(a, b, rng.randrange(1, 8), rng.choice((None, rng.randrange(13))))
                        for a in nodes for b in nodes if a != b and rng.random() < 0.25)
        if not network:
            continue
        start = rng.randrange(7)
        result = earliest_arrival(network, "a", "f", start)
        assert verifies_arrival(network, "a", "f", start, result)
        assert dict(result.labels).get("f") == walk(network, "a", start, {"a"})
