"""Who can meet when, whom one can visit in a day and in what order to see some cities, worked out from the words. The questions are made up here."""
from __future__ import annotations

import pytest

from core.cognition.settled_from_the_words import asks_nothing_else, settled_parts
from core.cognition.the_longest_they_can_meet import asked_for_the_longest
from core.cognition.when_they_can_all_meet import asked_when_all_can
from core.cognition.where_and_when import asked_of_places_and_times

ROUND = """I am in Marlow at 9:00 and want to meet as many friends as I can today. It takes 20 minutes to walk from Marlow to Hatch and 15 minutes from Hatch to Marlow. It takes 30 minutes from Marlow to Fenby and 30 minutes from Fenby to Marlow. From Hatch to Fenby it takes 10 minutes, and from Fenby to Hatch 10 minutes.
Ida will be in Hatch from 9:15 to 10:00. I would like to meet Ida for at least 30 minutes. Otto will be in Fenby from 9:30 to 11:00. I would like to meet Otto for at least 45 minutes.
What is the best plan?"""
CITIES = """You plan to visit 3 European cities for 7 days in total. You only take direct flights. You would like to stay in Oslo for 3 days. You want to spend 2 days in Riga. You plan to stay in Porto for 4 days. Here are the cities that have direct flights: Oslo and Riga, Riga and Porto. Find a trip plan that visits the cities for 7 days by taking direct flights."""
WEEK = """Bo, Mia and Raj work from 8 to 4 their local time on weekdays. They want to meet once this week.
The schedule for Bo's week in their local time is as follows:
Monday: Booked at the following times: from 8:00 to 12:00, from 13:00 to 16:00
Tuesday: Booked all day
Wednesday: Free only at the following times: anytime after 14:30
Thursday: Booked at the following times: from 8:00 to 16:00
Friday: Booked at the following times: from 8:00 to 16:00

The schedule for Mia's week in their local time is as follows:
Monday: Free
Tuesday: Free
Wednesday: Free
Thursday: Free
Friday: Free

The schedule for Raj's week in their local time is as follows:
Monday: Booked at the following times: from 12:00 to 12:20
Tuesday: Free
Wednesday: Free
Thursday: Free
Friday: Free

%s
What is the length of the longest meeting (in minutes) that can be scheduled if it has to start on the hour or half hour?"""


def _said(read) -> str | None:
    return read and read.answers[0][1]


def test_a_day_of_visits_goes_where_everyone_can_be_met():
    said = _said(asked_of_places_and_times(ROUND))
    assert "You meet Ida for 30 minutes from 9:20AM to 9:50AM." in said
    assert "You meet Otto for 45 minutes from 10:00AM to 10:45AM." in said


def test_someone_who_cannot_be_reached_in_time_is_left_out():
    said = _said(asked_of_places_and_times(ROUND.replace("from 9:15 to 10:00", "from 9:00 to 9:40")))
    assert "You meet Otto for 45 minutes" in said and said.endswith("Left out: Ida.")


def test_cities_are_put_in_an_order_the_flights_allow():
    said = _said(asked_of_places_and_times(CITIES))
    order = [said.index(city) for city in ("Oslo", "Riga", "Porto")]
    assert order == sorted(order) or order == sorted(order, reverse=True)
    assert "Day 1-3" in said or "Day 1-4" in said


def test_a_trip_no_flight_allows_is_said_to_have_no_order():
    assert _said(asked_of_places_and_times(CITIES.replace("Riga and Porto", "Riga and Lyon"))) == "No order of the places fits everything that was said."


@pytest.mark.parametrize(("asked", "said"), [
    ("You need to schedule a meeting for Ida and Otto for half an hour between the work hours of 9:00 to 17:00 on Monday.\n"
     "Ida has meetings on Monday from 9:00 to 11:00 and 12:00 to 17:00. Otto is busy on Monday from 9:00 to 10:00 and 11:30 to 16:00. Find a time that works for everyone.", "Monday, 11:00 - 11:30."),
    ("Ann and Raj have to meet for an hour on Tuesday or Wednesday, some time from 9 am to 5 pm. Ann is busy on Tuesday the whole day. On Wednesday Ann is free only from 1 pm to 4 pm. "
     "Raj is taken on Wednesday between 9 am and 2 pm. When can they meet at the earliest?", "Wednesday, 2 p.m. - 3 p.m."),
    ("Find half an hour for Bo, Mia and Lee on Friday between 10:00 and 15:00. Bo has classes from 10:00 to 11:30. Mia is out until 12:00. Lee has lunch from 12:00 to 13:00 and a call from 14:00 to 14:30. "
     "Lee would rather not meet after 14:30.", "Friday, 13:00 - 13:30."),
    ("Set up a one-hour meeting for Kim and Jo on Monday or Thursday, 9:00 to 17:00. Kim is booked all day Monday. Jo has nothing on Monday. Kim's Thursday is full from 9:00 to 12:00. Jo is busy on Thursday from 12:30 to 14:00. "
     "What is the first time that works?", "Thursday, 14:00 - 15:00."),
])
def test_the_first_time_everybody_can_is_found_however_it_is_said(asked, said):
    assert _said(asked_when_all_can(asked)) == said


@pytest.mark.parametrize(("wish", "minutes"), [
    ("Raj can skip up to 20 minutes of the meeting", "90"),
    ("Raj can cancel any meeting of 20 minutes or less\nBo wants every meeting to finish by 3pm", "60"),
    ("Mia is two hours ahead of the others", "30"),
    ("Mia wants meetings on Wednesdays to be no longer than 45 minutes", "45"),
])
def test_the_longest_meeting_keeps_to_what_each_of_them_wants(wish, minutes):
    assert _said(asked_for_the_longest(WEEK % wish)) == minutes


@pytest.mark.parametrize("wish", ["Mia hates meetings after lunch", "Mia has 5 dogs"])
def test_a_wish_that_is_not_understood_leaves_the_question_open(wish):
    assert asked_for_the_longest(WEEK % wish) is None


@pytest.mark.parametrize("asked", [ROUND, CITIES])
def test_a_plan_reaches_her_reply(asked):
    parts = settled_parts(asked)
    assert parts and asks_nothing_else(asked, parts)
