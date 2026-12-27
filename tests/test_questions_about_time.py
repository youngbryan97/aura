"""Dates and times are moved, compared and carried from one question into the next. The questions are made up here."""
from __future__ import annotations

import pytest

from core.cognition.worked_out_in_time import asked_in_time


@pytest.mark.parametrize(("asked", "said"), [
    ("Ann was born on March 3, 1990 and Bo was born on 14 June 1987. How many days older is Bo than Ann?", "993"),
    ("Our dog was exactly 100 days old on 2020-04-10. How old was the dog in days on 2020-05-01?", "121"),
    ("The parcel was mailed on Jan 31, 2023 and takes 1 month to arrive. When will it arrive?", "Feb 28, 2023"),
    ("The wedding, planned for 12 May 2024, was put off by 3 weeks. What is the new date?", "02 June 2024"),
    ("I water my plants every 9 days. I first watered them on July 1, 2021. If today is August 2, 2021, when do I water them next?", "August 06, 2021"),
    ("It takes Dee 12 minutes and 30 seconds to fold 5 shirts. How long will it take to fold 12 shirts at the same rate?", "0, 30, 0"),
    ("Sam left home at 9:40 PM and arrived at 1:15 AM. How long did the trip take?", "3 hours and 35 minutes"),
    ("My laps took 0:01:10, 0:01:20 and 0:01:30. What was my average lap time in hours:minutes:seconds?", "0, 1, 20"),
    ("When it is 3:30 PM in Location A (EST -0500), what time is it in Location B (IST +0530)?", "+1, 02:00"),
    ("On Friday morning the plumber said he would come in 10 days. On what day of the week will he come?", "monday"),
    ("If Lee, Pat, Kim have their interviews at (times separated by ;): 9 AM; 08:15 (24hr); 11:00 PM respectively, whose interview is first?", "[pat]"),
    ("The film was released on May 5, 2001. The sequel came out 3 years later. What year was the sequel released?", "2004"),
])
def test_it_is_worked_out(asked, said):
    assert asked_in_time(asked).answers[0][1] == said


@pytest.mark.parametrize("asked", ["Mia was not born on 2001-01-01. How old was Mia in days on 2001-01-10?", "What time is it?", "My flight is on March 3, 2024. Is that a good day to fly?"])
def test_what_does_not_settle_it_is_left_open(asked):
    assert asked_in_time(asked) is None
