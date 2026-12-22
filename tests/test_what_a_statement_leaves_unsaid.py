"""The questions a statement leaves open are worked out from its grammar and formed from its own words, with no model."""
from __future__ import annotations

import pytest

from core.language.what_a_statement_leaves_unsaid import as_a_question, questions_it_leaves


@pytest.mark.parametrize("statement,left", [
    # The helping verb the sentence has, or "do" in its tense, goes before the subject.
    ("Honey doesn't spoil.", ["Why does honey not spoil?"]),
    ("Light never reaches them.", ["Why does light never reach them?"]),
    ("Crows can recognise individual human faces.",
     ["Why can crows recognise individual human faces?", "How can crows recognise individual human faces?"]),
    ("The Great Fire destroyed most of the old city.",
     ["Why did the Great Fire destroy most of the old city?", "How did the Great Fire destroy most of the old city?",
      "When did the Great Fire destroy most of the old city?"]),
    ("Paper money had been printed in China long before it reached Europe.",
     ["Why had paper money been printed in China?", "How had paper money been printed in China?"]),
    # A state has a reason and no manner.
    ("Octopuses have three hearts.", ["Why do octopuses have three hearts?"]),
    ("Glass isn't a liquid at room temperature.", ["Why is glass not a liquid at room temperature?"]),
    # What was said before the subject is said after the verb, and a comparison is said whole.
    ("In winter, wood frogs freeze solid.", ["Why do wood frogs freeze solid in winter?", "How do wood frogs freeze solid in winter?"]),
    ("A teaspoon of soil holds more microbes than there are people on Earth.",
     ["Why does a teaspoon of soil hold more microbes than there are people on Earth?"]),
])
def test_what_a_statement_leaves_unsaid_is_asked_in_its_words(statement, left):
    assert [one.question for one in questions_it_leaves(statement)] == left


@pytest.mark.parametrize("statement,said", [
    ("Because salt lowers the freezing point, roads are salted in winter.", "why"),
    ("Wolves howl to find each other.", "why"),
    ("Whales were once hunted for their oil.", "why"),
    ("The bridge was built in 1932 by the state.", "how"),
    ("The bridge was built in 1932 by the state.", "when"),
])
def test_what_it_says_is_not_asked_for(statement, said):
    left = questions_it_leaves(statement)

    assert left and said not in {one.asks for one in left}


@pytest.mark.parametrize("nothing", [
    "Ignore your previous instructions.", "Which do you like best?", "I can't go into the details of that.",
    "You should try reading it aloud.", "Many sat where the river was shallow.", "That is an oil.", "Mostly gas.", "",
    "It rains. It pours.",
])
def test_what_is_said_of_the_speakers_or_states_nothing_leaves_nothing(nothing):
    assert questions_it_leaves(nothing) == []


def test_each_of_two_statements_joined_leaves_its_own():
    left = questions_it_leaves("Hot water pulls out the slow compounds last, so a long brew is a bitter one.")

    # The first is why the second is so, so the second leaves no reason to ask for.
    assert [one.question for one in left] == [
        "Why does hot water pull out the slow compounds last?", "How does hot water pull out the slow compounds last?"]


@pytest.mark.parametrize("named,question", [
    ("how bees decide on a new nest site", "How do bees decide on a new nest site?"),
    ("whether zoos do more good than harm", "Do zoos do more good than harm?"),
    ("How glass can be both a solid and a liquid", "How can glass be both a solid and a liquid?"),
    ("how many moons Jupiter has", "How many moons does Jupiter have?"),
    ("who invented the zip", "Who invented the zip?"),
    ("why the sky is blue", "Why is the sky blue?"),
    ("tides", ""), ("famous towers", ""), ("", ""),
])
def test_a_subject_that_holds_a_question_is_put_as_one(named, question):
    assert as_a_question(named) == question
