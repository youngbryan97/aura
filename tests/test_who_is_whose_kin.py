"""Who is related to whom is worked out from what words for kin are said to mean, or left open. Every family and tree is made up here."""
from __future__ import annotations

import pytest

from core.cognition.settled_from_the_words import KIN, asks_nothing_else
from core.cognition.who_is_whose_kin import asked_who_is_kin
from core.reasoning.a_family import CannotBeError, Family

TOLD = [
    ("Ann is Bo's mother. Cy is Ann's brother. Who is Bo's uncle?", "Cy."),
    ("Lea has two sons, Max and Nel. Max has a daughter, Ida. Who is Ida's uncle?", "Nel."),
    ("Tom is the father of Uma and Vic. Uma is the mother of Wes. Who is Wes's grandfather?", "Tom."),
    ("Jo has two sons, Al and Bo, and a daughter, Cy. Bo has a son, Dan. Who is Dan's aunt?", "Cy."),
    ("Dee and Eva are sisters. Fay is Eva's daughter. Gus is Dee's son. Who is Fay's cousin?", "Gus."),
    ("Omar has three children: Pia, Quin and Ray. Who are Pia's siblings?", "Quin and Ray."),
    ("Kai's mother is Lin. Lin's mother is Mei. Mei has a brother, Ned. Who is Kai's grandmother?", "Mei."),
    # how two are related
    ("My father is Bob. Bob's sister is Ann. How is Ann related to me?", "Ann is your aunt."),
    ("Dee and Eva are sisters. Fay is Eva's daughter. How is Fay related to Dee?", "Fay is Dee's niece."),
    # a tree is told in the same words
    ("You are given a tree. crate has 2 children: lamp and spoon. lamp has 2 children: rug and vase. spoon has 1 children: kettle. "
     "What is the cousin of the kettle? If there are several, give them as a comma-separated list in alphabetical order.", "rug, vase."),
    ("crate has 3 grandchildren: rug and vase (whose parent is lamp), kettle (whose parent is law). rug has no children. What is the cousin of the rug?", "kettle."),
]
LEFT_OPEN = [
    "Ann is Bo's mother. Cy is Ann's sibling. Who is Bo's uncle?",  # an uncle or an aunt
    "Ann is not Bo's mother. Cy is Ann's brother. Who is Bo's uncle?",
    "Ann might be Bo's mother. Cy is Ann's brother. Who is Bo's uncle?",
    "Ann is Bo's mother. Bo is Ann's mother. Who is Bo's mother?",
    "Ann is Bo's mother. Cy is Dee's brother. Who is Bo's uncle?",
    "lamp has no children. rug has 1 children: lamp. lamp has 1 children: cup. What is the grandparent of the cup?",
]


@pytest.mark.parametrize(("told", "says"), TOLD)
def test_kin_is_found_through_what_its_word_means(told: str, says: str) -> None:
    found = asked_who_is_kin(told)
    assert found is not None and found.answers[0][1] == says


@pytest.mark.parametrize("told", LEFT_OPEN)
def test_what_is_not_told_or_cannot_be_is_left_open(told: str) -> None:
    assert asked_who_is_kin(told) is None


def test_two_families_become_one_when_they_turn_out_to_be() -> None:
    family = Family()
    family.siblings("a", "b")
    family.siblings("c", "d")
    assert family.step("a", "sibling") == {"b"}
    family.child("b", "p")
    family.child("c", "p")
    assert family.step("a", "sibling") == {"b", "c", "d"} and family.step("d", "parent") == {"p"}


def test_nobody_is_among_their_own_forebears() -> None:
    family = Family()
    family.child("a", "b")
    family.child("b", "c")
    family.check()
    family.child("c", "a")
    with pytest.raises(CannotBeError):
        family.check()


def test_the_story_is_answered_whole() -> None:
    told = TOLD[0][0]
    assert asks_nothing_else(told, KIN.parts(told))
