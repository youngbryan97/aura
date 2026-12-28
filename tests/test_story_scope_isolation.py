"""Facts, assumptions and possible owners stay separate across questions."""
from __future__ import annotations

import pytest

from core.cognition.amounts_in_a_story import asked_of_amounts

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("intro, questions, expected", [
    ("Mia has 7 cards. ",
     ("If Sam has 2 cards, how many cards do they have together?",
      "If Sam has 5 cards, how many cards do they have together?",
      "How many cards does Mia have?"), ("9.", "12.", "7.")),
    ("Theo has 8 stamps. ",
     ("If Theo buys 4 stamps, how many stamps does Theo have now?",
      "How many stamps does Theo have?"), ("12.", "8.")),
    ("Rosa has $x$ cards. Sam has 3 cards. ",
     ("If together they have 10 cards, what is the value of $x$?",
      "If together they have 15 cards, what is the value of $x$?"), ("7.", "12.")),
])
def test_each_question_inherits_only_the_stated_facts(intro, questions, expected):
    text = intro + " ".join(questions)
    answer = asked_of_amounts(text)
    assert answer is not None
    assert tuple(text[slice(*span)] for span, _ in answer.answers) == questions
    assert tuple(value for _, value in answer.answers) == expected


@pytest.mark.parametrize("text", [
    "If Mia has 3 cards, how many cards does Mia have? How many cards does Mia have?",
    "If Mia has 3 cards, Theo has 4 cards. How many cards does Theo have?",
    "Mia has 3 cards. Sam has 5 cards. Theo has 7 cards. How many cards do both have together?",
    "Mia has 3 cards. Sam has 5 cards. Theo has 7 cards. How many cards do the two of them have together?",
    "Mia has 5 cards. Mia gives Sam 2 cards. How many cards does she have now?",
    "Mia has 5 cards. She gives 2 cards to her friend. How many cards does she have now?",
    "Mia has 5 cards. She gives 2 cards to her sister. How many cards does she have now?",
    "Mia has 5 cards. How many cards do Mia and Mia have together?",
])
def test_context_cannot_supply_an_unstated_or_ambiguous_fact(text):
    assert asked_of_amounts(text) is None


def test_shared_subject_does_not_require_rebinding_after_a_transfer():
    said = "Mia had 12 cards. She gave 3 to Sam and bought 5 more. How many cards does Mia have now?"
    assert asked_of_amounts(said).answers[0][1] == "14."
