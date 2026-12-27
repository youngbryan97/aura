"""When somebody or something is free is worked out from what they are at and when places are open, and left open where a word is missed."""
from __future__ import annotations

import pytest

from core.cognition.when_it_is_free import asked_when_free
from core.language.times_of_day import clock_words, times_in

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def _said(text: str) -> str | None:
    found = asked_when_free(text)
    return None if found is None else found.answers[-1][1]


@pytest.mark.parametrize(("text", "came"), [
    ("I have meetings from 9 to 10, from 11 to 12:30 and from 2 to 3. When am I free between 9 and 5?", "From 10 to 11, from 12:30 to 2, and from 3 to 5."),
    ("Ann is busy from 9am to 10:30am. Bob is busy from 10am to noon. When are they both free between 8am and 2pm?", "From 8 a.m. to 9 a.m. and from noon to 2 p.m."),
    ("Ann is free from 9am to 11am. Bob is free from 10am to 1pm. When can they meet?", "From 10 a.m. to 11 a.m."),
    ("Ann is free from 9am to 11am and from 2pm to 2:30pm. Bob is free from 10am to 3pm. When can they meet for 45 minutes?", "From 10 a.m. to 11 a.m."),
    ("When can they meet? Ann is free after 3pm. Bob is free until 5pm.", "From 3 p.m. to 5 p.m."),
    ("The room is booked from 1pm to 2:30pm. Is the room free at 2pm?", "No."),
    ("The room is booked from 1pm to 2:30pm for 15 people. Is the room free at 2pm?", "No."),
    ("The room is booked from 1pm to 2:30pm. Is the room free from 3pm to 4pm?", "Yes."),
    ("The shop opens at 9am and closes at 6pm. I work from 8am to 5pm. When can I go to the shop?", "From 5 p.m. to 6 p.m."),
    ("The shop is open from 9am to 6pm. The bank is open from 10am to 4pm. When can I go to the shop?", "From 9 a.m. to 6 p.m."),
    ("The shop is open from 9am to 6pm. The bank is open from 10am to 4pm. When can I go to the shop and the bank?", "From 10 a.m. to 4 p.m."),
    ("Bob is busy from 10am to 11am. Ann is busy from 11am to noon. When is Ann free between 9am and 1pm?", "From 9 a.m. to 11 a.m. and from noon to 1 p.m."),
    ("I'm in a call from 9:30 to 10:15 and at the dentist from 13:00 to 14:30. When am I free between 09:00 and 17:00?",
     "From 9 a.m. to 9:30 a.m., from 10:15 a.m. to 1 p.m., and from 2:30 p.m. to 5 p.m."),
    ("My first class is from 9am to 10am. My second class is from 10am to 11am. When am I free between 9am and 11am?", "At no time from 9 a.m. to 11 a.m."),
    ("Ann was playing tennis from 9am to 10am. The tennis court was closed after noon. When could Ann have gone to the tennis court between 9am and 1pm?", "From 10 a.m. to noon."),
    ("We know that Ann was at work from 9am to 10am. When was Ann free between 9am and noon?", "From 10 a.m. to noon."),
    ("The library was closed after 5pm. Tom woke up at 8am. Mia saw Tom swimming from 8am to 1pm. Tom was driving from 2pm to 5pm. "
     "Between what times could Tom have gone to the library?\nOptions:\n(A) 1pm to 2pm\n(B) 8am to 1pm\n(C) 2pm to 5pm", "(A) 1pm to 2pm."),
])
def test_what_is_left_of_the_day(text, came):
    assert _said(text) == came


@pytest.mark.parametrize("text", [
    "Ann is not busy from 9am to 11am. When is Ann free between 9am and 1pm?",
    "Ann is busy in the morning. She has lunch from noon to 1pm. When is Ann free?",
    "Ann is busy from 9am to 10am. The meeting from 2pm to 3pm was cancelled. When is Ann free between 9am and 5pm?",
    "Ann moved her meeting from 2pm to 3pm. When is Ann free between 9am and 5pm?",
    "Ann has a class from 1pm to 2pm. The class was cancelled. When is Ann free between 9am and 5pm?",
    "Ann has a class from 1pm to 2pm. The class was pushed back. When is Ann free between 9am and 5pm?",
    "Ann called off her lunch from 1pm to 2pm. When is Ann free between 9am and 5pm?",
    "Ann is busy from 9am to 11am if Bob comes. When is Ann free between 9am and 1pm?",
    "Ann might be busy from 9am to 11am. When is Ann free between 9am and 1pm?",
    "Ann is busy from 9am to 10am or from 2pm to 3pm. When is Ann free between 9am and 5pm?",
    "Ann is busy from 9am to 11am. Bob is busy from 10am to noon. When is neither of them free between 8am and 2pm?",
    "Bob thinks Ann is busy from 9am to 10am. When is Ann free between 9am and noon?",
    "The shop is open from 9am to 6pm. It is closed today. When can I go to the shop?",
    "The shop is open from 9am to 6pm. The bank is open from 10am to 4pm. When can I go there?",
    "The train leaves at 9am and arrives at 11am. When is the train free?",
    "My shift runs from 10pm to 6am. When am I free?",
    "I have meetings from 9 to 10 and from 2pm to 3pm. When am I free?",
    "We need 3 people from 9 to 11. What is 4 plus 5?",
    "When did Tom swim if Tom woke up at 8am and left at 9am?",
])
def test_a_word_that_is_missed_leaves_it_open(text):
    assert asked_when_free(text) is None


@pytest.mark.parametrize(("text", "minutes", "halves"), [
    ("from 9 to 11:30pm", [21 * 60, 23 * 60 + 30], True),
    ("from 11 to 1 p.m.", [11 * 60, 13 * 60], True),
    ("between 9am and 5", [9 * 60, 17 * 60], True),
    ("9:30 to 14:05", [9 * 60 + 30, 14 * 60 + 5], True),
    ("from 9 to 10:30", [9 * 60, 10 * 60 + 30], False),
    ("noon, midnight and 12am", [720, 0, 0], True),
    ("3 people and 4.5 miles for $9 at 2:1", [], True),
    ("24 hours, 15 people and 20 minutes", [], True),
    ("from 14 to 16 for 45 minutes", [14 * 60, 16 * 60], True),
    ("13am and 9:75", [], True),
])
def test_times_are_read_as_people_write_them(text, minutes, halves):
    found = times_in(text)
    assert [one.minute for one in found] == minutes and all(one.half_said for one in found) is halves


def test_a_time_is_said_back():
    assert [clock_words(one) for one in (0, 45, 720, 785, 1380)] == ["midnight", "12:45 a.m.", "noon", "1:05 p.m.", "11 p.m."]
    assert clock_words(570, halves=False) == "9:30"


def test_it_settles_its_part_of_a_longer_request():
    from core.cognition.settled_from_the_words import FREED

    part, = FREED.parts("Ann is busy from 9am to 10am. When is Ann free between 9am and noon? ")
    assert part.answer == "From 10 a.m. to noon." and part.asked == "When is Ann free between 9am and noon"


def test_three_named_people_have_to_be_free_for_the_entire_meeting():
    schedule = ("Ari is free from 9am to 1pm. Dev is free from 10am to 2pm. "
                "Mina is free from 11am to 12:30pm. Mina is busy from noon to 12:15pm.")
    assert _said(schedule + " When can Ari, Dev and Mina meet for 30 minutes?") == "From 11 a.m. to noon."
    assert _said(schedule + " When can all of them meet for 30 minutes?") == "From 11 a.m. to noon."
    assert _said(schedule + " When can Ari, Dev and Mara meet for 30 minutes?") is None


def test_shared_availability_does_not_let_one_person_extend_anothers_hours():
    schedule = ("Ari and Dev are free from 9am to 11am. Ari is free from 2pm to 4pm. "
                "Mina is free from 10am to 4pm.")
    assert _said(schedule + " When can Ari, Dev and Mina meet?") == "From 10 a.m. to 11 a.m."
    assert _said(schedule + " When can Ari and Mina meet?") == "From 10 a.m. to 11 a.m. and from 2 p.m. to 4 p.m."
    assert _said(schedule + " When can Dev and Mina meet?") == "From 10 a.m. to 11 a.m."
