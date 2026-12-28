"""Check availability as sets of minutes, then exercise the normal request readers."""
from random import Random

import pytest

from core.cognition.when_they_can_all_meet import asked_when_all_can
from core.reasoning.a_time_for_all import Diary, longest_for_all
from core.reasoning.time_windows import available_in


def test_common_time_against_independent_minute_reference():
    rng = Random(3742)

    def spans(count):
        return [tuple(sorted(rng.sample(range(61), 2))) for _ in range(count)]

    def covers(periods, minute):
        return any(start <= minute < stop for start, stop in periods)

    for _ in range(160):
        windows = spans(rng.randrange(1, 6))
        people = [spans(rng.randrange(6)) for _ in range(rng.randrange(4))]
        busy = spans(rng.randrange(7))
        duration = rng.randrange(15)
        expected = []
        start = None
        for minute in range(62):
            allowed = covers(windows, minute) and all(covers(p, minute) for p in people) and not covers(busy, minute)
            if allowed and start is None:
                start = minute
            if not allowed and start is not None:
                if minute - start >= duration:
                    expected.append((start, minute))
                start = None
        assert available_in(windows, people, busy, duration=duration) == expected


def test_longest_start_grid_leaves_end_minutes_free():
    monday, tuesday = "monday", "tuesday"
    first = Diary(480, 630, {monday: [(577, 630)], tuesday: [(577, 630)]})
    second = Diary(480, 630, {monday: [(480, 510)], tuesday: [(480, 510)]})
    assert longest_for_all([first, second], (monday, tuesday), 30) == (67, [(monday, 510), (tuesday, 510)])


def test_longest_matches_exhaustive_endpoint_checks_with_rules_and_clock_offsets():
    rng = Random(224)
    days = ("monday", "tuesday")
    for _ in range(40):
        people = [
            Diary(rng.randrange(3), rng.randrange(14, 24),
                  {day: [(rng.randrange(5, 9), rng.randrange(9, 13))] for day in days},
                  ahead=rng.randrange(-2, 3))
            for _ in range(rng.randrange(2, 5))
        ]
        if rng.choice((False, True)):
            people[0].may_miss = 2
            people[0].after = 1
            people[0].rules.append(lambda day, start, end: day == "monday" or end - start > 4)
        every = rng.randrange(1, 6)
        options = [(end - start, day, start) for day in days for start in range(0, 30, every)
                   for end in range(start + 1, 30)
                   if all(person.can(day, person.taken[day], start, end) for person in people)]
        longest = max((length for length, _, _ in options), default=0)
        assert longest_for_all(people, days, every) == (
            longest, [(day, start) for length, day, start in options if length == longest])


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("text, expected", [
    ("Find a one-hour meeting for Maya and Jun on Monday or Tuesday between 9:00 and 13:00. "
     "Maya is free on Monday and Tuesday from 10:00 to 12:00. Jun is free on Monday and Tuesday from 11:00 to 13:00.",
     "Monday, 11:00 - 12:00."),
    ("Find a one-hour meeting for Maya and Jun on Monday or Tuesday from 9:00 to 11:00. "
     "Maya is busy on Monday and Tuesday from 9:00 to 10:30. Jun has no meetings on either day.",
     "There is no time when all of them can."),
    ("Find a one-hour meeting for Maya and Jun on Monday from 9:00 to 10:00 or Tuesday from 13:00 to 15:00. "
     "Maya is busy on Monday from 9:00 to 9:30. Jun is free on Monday and Tuesday from 8:00 to 16:00.",
     "Tuesday, 13:00 - 14:00."),
    ("Find a one-hour meeting for Maya, Jun and Amit on Thursday from 9:00 to 14:00. "
     "Maya is free on Thursday from 9:30 to 11:30 and from 12:30 to 14:00. "
     "Jun is free on Thursday from 10:30 to 14:00. Amit is busy on Thursday from 9:00 to 11:00.",
     "Thursday, 12:30 - 13:30."),
    ("Find a one-hour meeting for Maya and Jun on Monday or Tuesday from 9:00 to 13:00. "
     "Maya is busy from 9:00 to 12:30 on Monday and from 10:30 to 13:00 on Tuesday. "
     "Jun is free on Monday and Tuesday from 8:00 to 16:00.",
     "Tuesday, 9:00 - 10:00."),
    ("Find a one-hour meeting for Maya and Jun on Monday or Tuesday between 9:00 and 13:00. "
     "Maya is free on Monday and Tuesday from 10:00 to 12:00. Jun is free on Monday and Tuesday from 10:00 to 13:00. "
     "What is the latest time that works?",
     "Tuesday, 11:00 - 12:00."),
])
def test_multiple_days_and_participants(text, expected):
    read = asked_when_all_can(text)
    assert read and read.answers[0][1] == expected


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("extra", (
    "What is 4 plus 5?", "Send an invitation.", "How many people are at the meeting?",
    "What time zone is Jun in?", "How much time does it take?", "What was the first meeting about?",
))
def test_availability_does_not_take_ownership_of_unrelated_requests(extra):
    calendar = ("Find a one-hour meeting for Maya and Jun on Monday from 9:00 to 13:00. "
                "Maya is free on Monday from 10:00 to 12:00. Jun is free on Monday from 10:00 to 13:00.")
    assert asked_when_all_can(calendar)
    assert asked_when_all_can(f"{calendar} {extra}") is None


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("remark", ("Note that there is a time for all of them.", "Remember that the room is small.",
                                    "Assume the building is open.", "Please note there is always a free slot."))
def test_a_remark_put_as_an_order_asks_for_nothing_more(remark):
    calendar = ("Find a one-hour meeting for Maya and Jun on Monday from 9:00 to 13:00. "
                "Maya is free on Monday from 10:00 to 12:00. Jun is free on Monday from 10:00 to 13:00.")
    answer = asked_when_all_can(f"{calendar} {remark}")
    assert answer and answer.answers[0][1] == "Monday, 10:00 - 11:00."


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("extra", ("Check that the room is clean.", "Confirm that the room is booked.", "Note who is coming.",
                                   "Note that the room is small and send an invitation.", "Explain that the room is small.",
                                   "Remember to send an invitation."))
def test_an_order_that_asks_for_more_leaves_it_open(extra):
    calendar = ("Find a one-hour meeting for Maya and Jun on Monday from 9:00 to 13:00. "
                "Maya is free on Monday from 10:00 to 12:00. Jun is free on Monday from 10:00 to 13:00.")
    assert asked_when_all_can(f"{calendar} {extra}") is None


@pytest.mark.usefixtures("grammars_loaded")
def test_a_name_written_with_the_next_word_on_it_is_still_that_person():
    text = ("Find a one-hour meeting for Maya, Diane and Jun on Monday from 9:00 to 13:00. Maya has meetings on Monday from 9:00 to 10:00. "
            "Diane has meetings on Monday from 10:00 to 11:00. {} no meetings the whole day.")
    assert asked_when_all_can(text.format("Junhas")).answers[0][1] == "Monday, 11:00 - 12:00."
    assert asked_when_all_can(text.format("Junhaz")) is None


@pytest.mark.parametrize("word_list", (True, False))
def test_only_a_name_and_a_word_that_are_both_there_come_apart(word_list, monkeypatch):
    from core.language import complete_readings, words_of_the_language
    from core.language.complete_readings import names_run_together

    if not word_list:  # as on a host that has none
        monkeypatch.setattr(complete_readings, "has_system_word_list", lambda: False)
        monkeypatch.setattr(words_of_the_language, "_known", frozenset)
    assert names_run_together("Jun has a cold. Junhas gone.") == {"Junhas": "Jun has"}
    assert names_run_together("Jun is here. Junhas gone.") == {}
    assert names_run_together("Will is here. Willis has gone, and Willis was tired.") == {}
    assert names_run_together("In and to. Into the house.") == {}


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question", ("Which time suits us all?", "What time works?", "What time is the meeting?",
                                       "When can they meet?", "When are they free?"))
def test_slot_binds_across_grammatical_roles(question):
    calendar = ("Find a one-hour meeting for Maya and Jun on Monday from 9:00 to 13:00. "
                "Maya is free on Monday from 10:00 to 12:00. Jun is free on Monday from 10:00 to 13:00.")
    answer = asked_when_all_can(f"{calendar} {question}")
    assert answer and answer.answers[0][1] == "Monday, 10:00 - 11:00."
