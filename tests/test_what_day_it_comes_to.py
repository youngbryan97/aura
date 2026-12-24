"""Questions about days are worked out on the calendar (core/cognition/which_day_it_comes_to.py), and compared with Python's own dates."""
from __future__ import annotations

import datetime as dt
import random

import pytest

from core.cognition.which_day_it_comes_to import asked_of_days
from core.language.days_in_text import days_in

pytestmark = pytest.mark.usefixtures("grammars_loaded")
CLOCK = dt.date(2026, 12, 23)
WRITTEN = ["{0:%B} {0.day}, {0.year}", "{0.day} {0:%B} {0.year}", "{0:%A}, {0:%B} {0.day}, {0.year}", "the {0.day}th of {0:%B} {0.year}", "{0:%Y-%m-%d}", "{0:%b} {0.day}, {0.year}"]


def answer(text: str) -> str | None:
    read = asked_of_days(text, clock=CLOCK)
    return read.answers[0][1] if read is not None else None


def said(day: dt.date) -> str:
    return f"{day:%A}, {day:%B} {day.day}, {day.year}."


@pytest.mark.parametrize("seed", range(8))
def test_days_come_to_what_the_calendar_says(seed):
    rng = random.Random(seed)
    for _ in range(40):
        day = dt.date(1800, 1, 1) + dt.timedelta(days=rng.randrange(100_000))
        other, far = day + dt.timedelta(days=rng.randrange(1, 900)), rng.randrange(2, 120)
        one, two = (rng.choice(WRITTEN).format(each) for each in (day, other))
        off = dt.timedelta(days=far)
        question, expected = rng.choice([
            (f"Today is {one}. What was the date {far} days ago?", said(day - off)),
            (f"Today is {one}. What is the date {far} weeks from now?", said(day + 7 * off)),
            (f"Yesterday was {one}. What is the date tomorrow?", said(day + dt.timedelta(days=2))),
            (f"The day before yesterday was {one}. What is today's date?", said(day + dt.timedelta(days=2))),
            (f"{one} was {far} days ago. What is the date today?", said(day + off)),
            (f"What date is {far} days after {one}?", said(day + off)),
            (f"What was the date two weeks and a day before {one}?", said(day - dt.timedelta(days=15))),
            (f"The meeting is on {one}. What is the date the day after?", None),
            (f"The meeting was on {one}. What is the date {far} days later?", said(day + off)),
            (f"What day of the week was {one}?", f"{day:%A}."),
            (f"How many days are there between {one} and {two}?", f"{(other - day).days:,}."),
            (f"Today is {one}. How many days are left until {two}?", f"{(other - day).days:,}."),
            (f"Was {one} before {two}?", "Yes."),
            (f"Is {two} a {day:%A}?", "Yes." if other.weekday() == day.weekday() else "No."),
            (f"Today is {one}. What is the date tomorrow in MM/DD/YYYY?", f"{day + dt.timedelta(days=1):%m/%d/%Y}"),
        ])
        assert answer(question) == expected, question


@pytest.mark.parametrize(("words", "expected"), [
    ("What is the date 10 days from now?", "Saturday, January 2, 2027."), ("How many days until Christmas?", "2."), ("How many days until Halloween?", "312."),
    ("How many days ago was Halloween?", "53."), ("What day of the week is New Year's Day 2027?", "Friday."), ("Is 1900 a leap year?", "No."), ("How many days are in February 2024?", "29."),
    ("If today is Tuesday, what day of the week will it be 10 days from now?", "Friday."), ("If yesterday was Friday, what day is tomorrow?", "Sunday."),
    ("The deadline is June 1, 2021, which is 2 days away from now. What is the date today?", "Sunday, May 30, 2021."),
    ("Ana was born on May 2, 1990. 100 days have passed since then. What is the date today?", "Friday, August 10, 1990."),
    ("Today is January 31, 2021. What is the date a month from now?", "Sunday, February 28, 2021."),
    ("Yesterday, May 2, 2020, we went to the lake. What is the date today?", "Sunday, May 3, 2020."), ("The show is tomorrow (Fri, May 7, 2021). What is the date today?", "Thursday, May 6, 2021."),
    ("They married on May 2, 1990. Today is their tenth anniversary. What is the date tomorrow?", "Wednesday, May 3, 2000."), ("Ben was born on June 9, 1984. Today is his 21st birthday. What was the date yesterday?", "Wednesday, June 8, 2005."),
    ("They moved in on May 2, 1990. It is their five-year anniversary today. What is the date today?", "Tuesday, May 2, 1995."),
    ("They moved in on May 2, 1990. It is their 5-year anniversary today. What is the date today?", "Tuesday, May 2, 1995."),
    ("They moved in on May 2, 1990. Today is their 25 year anniversary. What is the date tomorrow?", "Sunday, May 3, 2015."), ("Today is the first Monday of 2019. What is the date tomorrow?", "Tuesday, January 8, 2019."),
    ("This is the last day of 1899. What is the date tomorrow?", "Monday, January 1, 1900."), ("Today is May 2, 1990. What is the date 48 hours later?", "Friday, May 4, 1990."), ("What was the date on the last Friday of 2020?", "Friday, December 25, 2020."),
    ("Today is March 3, 2021. What was the date yesterday?\nOptions:\n(A) 03/02/2021\n(B) 02/03/2021\n(C) 03/04/2021", "(A) 03/02/2021."),
])
def test_other_ways_of_asking(words, expected):
    assert answer(words) == expected


@pytest.mark.parametrize(("words", "expected"), [
    ("It was May 1, 2021 a week ago. What is the date today?", "Saturday, May 8, 2021."),
    ("It will be May 1, 2021 in three days. What is the date today?", "Wednesday, April 28, 2021."),
    ("Today, May 4, 2021, is a day we will not forget. What is the date tomorrow?", "Wednesday, May 5, 2021."),
    ("It is 11pm on May 4, 2004. What is the date tomorrow?", "Wednesday, May 5, 2004."),
    ("The current local time is 3:02 pm of May 4, 2004. What is the date tomorrow?", "Wednesday, May 5, 2004."),
    ("Today is the second day of the third month of 1966. What was the date yesterday?", "Tuesday, March 1, 1966."),
    ("Ana thinks today is June 1, 2021, but Ben thinks it is June 2, 2021. Ben is right. What is the date tomorrow?", "Thursday, June 3, 2021."),
    ("Ana thinks today is June 1, 2021, but Ben thinks it is June 2, 2021. Ana is correct. What is the date tomorrow?", "Wednesday, June 2, 2021."),
    ("Ana thought today was June 1, 2021, but today is in fact June 2, which is one day later. What is the date tomorrow?", "Thursday, June 3, 2021."),
    ("June 1, 2011 is like yesterday to Ana, but that is actually ten years ago. What is the date today?", "Tuesday, June 1, 2021."),
    ("Today is June 1, 2021. Ana's visit will be 3 days later. What is the date tomorrow?", "Wednesday, June 2, 2021."),
    ("Today is June 1, 2021. Ana came yesterday. What is the date tomorrow?", "Wednesday, June 2, 2021."),
    ("Yesterday was June 30, 2021. Today could not be June 31, 2021 because June has only 30 days. What is the date today?", "Thursday, July 1, 2021."),
])
def test_what_a_text_says_of_today_in_other_ways(words, expected):
    assert answer(words) == expected


@pytest.mark.parametrize("words", [
    "Ana thinks today is June 1, 2021, but Ben thinks it is June 2, 2021. What is the date tomorrow?",
    "Ana thinks today is June 1, 2021, but Ben thinks it is June 2, 2021. Ana is wrong. What is the date tomorrow?",
    "Ana thinks today is June 1, 2021. She is wrong. What is the date tomorrow?",
    "Ana thought today was June 1, 2021, but today is in fact June 3, which is one day later. What is the date tomorrow?",
    "Today is June 1, 2021. Ana's visit will be 3 days later. What is the date the day after that?",
    "Today is June 1, 2021. Ana's visit is in 3 days. What is the date of Ana's visit?",
    "Today is June 1, 2021. She eats one egg a day. She has 12 eggs. What is the date when she has none?",
    "June 1, 2011 is like yesterday to Ana. What is the date tomorrow?",
    "The meeting on May 4, 2021 was moved to tomorrow. What is the date today?",
    "Today is not June 1, 2021. What is the date today?",
    "It's 11pm on May 4, 2004. What is the date 2 hours later?",
])
def test_what_a_text_leaves_unsaid_of_today_is_left_open(words):
    assert answer(words) is None


@pytest.mark.parametrize("words", [
    "Ana thinks today is June 1, 2021. What is the date tomorrow?", "Today is not June 1, 2021. What is the date tomorrow?", "Today is 02/03/2021. What was the date yesterday?",
    "The shop is closed on Monday. What is the date in ten days?", "I have a meeting tomorrow. What should I wear?", "What is the best day to visit?", "How many days are in February?",
    "Today is Monday, May 7, 2021. What is the date tomorrow?", "If today is Monday, what is the date tomorrow?", "If it is Monday today, what day was it 3 months ago?",
    "What day of the week was I born?", "What's date?", "Yesterday Ana said it was May 2, 2020. What is the date today?", "Today is her tenth anniversary. What is the date tomorrow?",
    "They married on May 2, 1990. Today is the second couple's anniversary. What is the date today?",
    "They married on May 2, 1990. It is their 5-month anniversary today. What is the date today?",
    "They married on May 2, 1990. Today is not their tenth anniversary. What is the date today?", "They married on May 2, 1990. Their tenth anniversary was yesterday. What is the date today?", "Today is May 7, 2021. The calendar is a day fast. What is the date tomorrow?", "How many weeks are there between May 1, 2021 and May 10, 2021?",
    "Today is May 7, 2021. Yesterday was May 1, 2021. What is the date tomorrow?", "What is the date of the battle?", "What is the date next Friday?",
])
def test_what_does_not_settle_a_day_is_left_open(words):
    assert answer(words) is None


def test_days_kept_every_year_are_found_by_what_wordnet_says_of_them():
    text = "Halloween 2020, US Thanksgiving 2001, Memorial Day 2021, April Fools' Day 2019 and Christmas Eve 1937"
    assert [one.day for one in days_in(text)] == [dt.date(2020, 10, 31), dt.date(2001, 11, 22), dt.date(2021, 5, 31), dt.date(2019, 4, 1), dt.date(1937, 12, 24)]
    # Two countries keep it on two days.
    assert days_in("Thanksgiving 2001") == []


def test_a_date_no_calendar_has_is_not_one():
    assert days_in("February 30, 2021 and 31/31/2020 and Monday, May 7, 2021 and I may 3 times") == []
