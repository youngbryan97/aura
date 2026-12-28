"""Rules told in sentences, with facts beside them and an order between the rules: what follows is found by her own program."""
from __future__ import annotations

import pytest

from core.cognition.rules_that_give_way import asked_of_rules_that_give_way
from core.cognition.what_is_told_beside_rules import compared
from core.reasoning.rules_with_exceptions import Rule, TooManyOpenError, shown, shown_whichever_way

SHOP = (
    "The clerk signs for the driver. The porter has 12 dollars, and is named Ada. The guard has 9 dollars. The driver is a dentist. "
    "Rule 1: If something signs for the driver, then it opens the gate for the guard. "
    "Rule 2: The clerk does not open the gate for the guard whenever at least one guest greets the porter. "
    "Rule 3: If the porter has more money than the guard, then the porter greets the porter. "
    "Rule 2 is preferred over Rule 1. "
)
ASKED = "Does the clerk open the gate for the guard?"


def answer(text: str) -> str | None:
    read = asked_of_rules_that_give_way(text)
    return read.answers[0][1] if read else None


@pytest.mark.parametrize(("text", "said"), [
    (SHOP + ASKED, "No"),
    (SHOP.replace("Rule 2 is preferred over Rule 1", "Rule 1 is preferred over Rule 2") + ASKED, "Yes"),
    # With less money the porter greets nobody, so nothing stands against the first rule.
    (SHOP.replace("has 9 dollars", "has 19 dollars") + ASKED, "Yes"),
    (SHOP + "Does the driver open the gate for the guard?", "That cannot be settled from the rules"),
])
def test_a_rule_put_before_another_wins_where_both_apply(text: str, said: str) -> None:
    assert answer(text) == said


def test_an_exception_to_a_policy_holds_for_the_one_it_names() -> None:
    policy = (
        "The baker has a key. The painter has a key. Policy 1: If one of the guests has a key, then it opens the vault for the cook. "
        "Policy 2: If the baker has a key, then the baker does not open the vault for the cook. Policy 2 takes precedence over Policy 1. "
    )
    assert answer(policy + "Does the baker open the vault for the cook?") == "No"
    assert answer(policy + "Does the painter open the vault for the cook?") == "Yes"


@pytest.mark.parametrize("rule", [
    "If something waves to the cook, then it pays money to the nurse.",
    "The living creature that waves to the cook will also pay money to the nurse, without a doubt.",
    "If you are positive that you saw one of the guests waves to the cook, you can be certain that it will also pay money to the nurse.",
    "From observing that a guest waves to the cook, one can conclude the following: that guest pays money to the nurse.",
    "Regarding the pilot, if it waves to the cook, then we can conclude that it pays money to the nurse.",
    "The pilot unquestionably pays money to the nurse, in the case where the pilot waves to the cook.",
    "The pilot pays money to the nurse whenever at least one guest waves to the cook.",
    "There exists a guest which waves to the cook? Then the pilot definitely pays money to the nurse.",
])
def test_one_rule_put_in_many_ways_is_one_rule(rule: str) -> None:
    text = f"The pilot waves to the cook. Rule1: {rule} Rule2: If one of the guests calls the tailor, then the tailor does not call the cook. Rule1 is preferred over Rule2. "
    assert answer(text + "Does the pilot pay money to the nurse?") == "Yes"
    assert answer(text.replace("The pilot waves to the cook. ", "The pilot calls the baker. ") + "Does the pilot pay money to the nurse?") == "That cannot be settled from the rules"


def test_it_answers_in_the_words_the_request_gives_for_each_outcome() -> None:
    how = " Say 'shown' if it can be shown, 'refuted' if it can be refuted, and 'open' if it can be neither."
    assert answer(SHOP + ASKED + how.replace("'refuted' if it can be refuted", "'ruled out' if it cannot be shown false").replace("'open' if it can be neither", "'open' if neither")) is None
    assert answer(SHOP + ASKED + " Answer 'shown' if it is proved, 'refuted' if it is disproved, and 'open' if it is neither proved nor disproved.") == "refuted"


@pytest.mark.parametrize("change", [
    # A rule it cannot read, an act told two ways, a question of what nobody spoke of: each leaves the whole unread.
    ("Rule 3: If the porter has more money than the guard, then the porter greets the porter. ", "Rule 3: Porters, as everybody knows, are greeted. "),
    ("whenever at least one guest greets the porter", "whenever at least one guest opens a letter for the guard"),
    (ASKED, "Does the clerk paint the fence for the guard?"),
])
def test_what_it_did_not_read_is_left_open(change: tuple[str, str]) -> None:
    assert (SHOP + ASKED).count(change[0]) == 1
    assert answer((SHOP + ASKED).replace(*change)) is None


@pytest.mark.parametrize(("told", "asked", "met"), [
    ("is in nairobi", "is in africa", True),
    ("is in nairobi", "is in italy", False),
    ("has a cello", "has a musical instrument", True),
    ("stole a boat from the harbor", "took a boat from the harbor", True),
    ("is 3 and a half years old", "is more than 40 months old", True),
    ("was born 5 weeks ago", "is more than 40 months old", False),
    ("has two friends that are tall and 3 friends that are not", "has more than four friends", True),
    ("has a football with a radius of 12 inches", "has a football that fits in a 23 x 30 x 30 inches box", False),
    ("has a 9 x 14 inches notebook", "has a notebook that fits in a 15 x 10 inches box", True),
    ("has a card that is violet in color", "has a card whose color starts with the letter v", True),
    ("is named violet", "has more than four friends", False),
    ("is a grocer", "works in healthcare", None),
])
def test_what_is_told_is_held_against_a_condition(told: str, asked: str, met: bool | None) -> None:
    assert compared("cook", tuple(asked.split()), {"cook": [tuple(told.split())]}) is met


def test_a_condition_nobody_settled_is_taken_both_ways() -> None:
    rules = [Rule("a", (("rain", True),), ("wet", True)), Rule("b", (("wind", True),), ("wet", True)), Rule("c", (("rain", True),), ("dark", True))]
    assert shown_whichever_way("wet", {"wind": True}, rules, (), ["rain"]) == (True, 1)
    with pytest.raises(TooManyOpenError):
        shown_whichever_way("dark", {"wind": True}, rules, (), ["rain"])


def test_two_rules_that_clash_with_neither_first_show_nothing_and_a_circle_is_refused() -> None:
    clash = [Rule("a", (("rain", True),), ("open", False)), Rule("b", (("rain", True),), ("open", True))]
    assert shown("open", {"rain": True}, clash, ())[0] is None
    # What is put before a rule is put before whatever that one is put before.
    assert shown("open", {"rain": True}, clash, {("a", "c"), ("c", "b")})[0] is False
    circle = [Rule("a", (("x", True),), ("y", True)), Rule("b", (("y", True),), ("x", True))]
    with pytest.raises(TooManyOpenError):
        shown("x", {}, circle, ())


def test_she_turns_to_it_from_a_request_without_her_model() -> None:
    from core.cognition.settled_from_the_words import RULED

    parts = RULED.parts(SHOP + ASKED)
    assert [part.answer for part in parts] == ["No"]
    assert parts[0].asked.startswith("Does the clerk")
