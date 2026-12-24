"""Who stands where among others, in any words English has for it, is worked out by trying every order there is."""
from __future__ import annotations

import asyncio
import itertools
import random

import pytest

from core.cognition.settled_from_the_words import ARGUED, asks_nothing_else
from core.cognition.what_plain_statements_come_to import what_is_put
from core.language.english_grammar import held, prewarm_binding_grammars

LAMPS = "On a bench there are three lamps: a red lamp, a blue lamp, and a green lamp. "
RUNNERS = "There were four runners: Mia, Ben, Ivo and Zoe. "


@pytest.fixture(scope="module", autouse=True)
def grammars_loaded():
    asyncio.run(asyncio.to_thread(prewarm_binding_grammars))
    assert held()


def answers(text: str) -> list[str]:
    return [part.answer for part in ARGUED.parts(text)]


@pytest.mark.parametrize(("text", "answer"), [
    (LAMPS + "The red lamp is to the left of the blue lamp. The green lamp is the leftmost. Which lamp is the rightmost?", "The blue lamp."),
    (RUNNERS + "Mia finished ahead of Ben. Zoe finished last. Ivo finished second. Who finished first?", "Mia."),
    (RUNNERS + "Mia finished second-to-last. Ben finished directly behind Mia. Ivo finished before Zoe. Who finished second?", "Zoe."),
    (RUNNERS + "If Mia finished first, Ben finished last. Mia finished first. Ivo did not finish second. Who finished second?", "Zoe."),
    ("A shop sells three teas: assam, sencha and mint. The mint is cheaper than the assam. The sencha is the most expensive. Which tea is the "
     "cheapest?", "Mint."),
    ("There are three boxes: an oak box, a tin box and a paper box. The oak box is the second-heaviest. The tin box is lighter than the paper "
     "box. Is the paper box the heaviest?", "Yes, the paper box is."),
    # How old they are has no part in which is on the left.
    (LAMPS + "The green lamp is the second from the right. The red lamp is older than the blue lamp. The blue lamp is to the right of the red "
     "lamp. Which lamp is the leftmost?", "The red lamp."),
])
def test_where_one_stands_is_worked_out(text, answer):
    assert answers(text) == [answer]


@pytest.mark.parametrize("text", [
    RUNNERS + "Mia finished ahead of Ben. Who finished last?",
    # Something was done that may have changed the order.
    RUNNERS + "Mia was ahead of Ben. Ben overtook Mia. Ivo was second. Zoe was last. Who was first?",
    # Four are spoken of and three are told over.
    "There were four runners: Mia, Ben and Ivo. Mia finished first. Ben finished last. Who finished second?",
    LAMPS + "The red lamp is above the blue lamp. The green lamp is the leftmost. Which lamp is the rightmost?",
])
def test_an_order_that_is_not_settled_is_left_open(text):
    assert answers(text) == []


def test_what_is_under_pressure_stands_nowhere():
    text = "Mia is under pressure. Everyone who is under pressure sleeps badly. Does Mia sleep badly?"
    assert answers(text) == ["Yes, Mia does."]


def test_statements_to_choose_from_need_no_question_and_a_lead_in_is_passed_over():
    text = ("The notes below each tell of three things in a fixed order. They were written with care. " + LAMPS +
            "The red lamp is to the right of the blue lamp. The green lamp is to the right of the red lamp.\nOptions:\n"
            "(A) The red lamp is the leftmost.\n(B) The blue lamp is the leftmost.\n(C) The green lamp is the leftmost.")
    # "They" may be the lamps, and nobody knows what more is said of them.
    assert answers(text) == []
    plain = text.replace("They were written with care. ", "")
    assert answers(plain) == ["(B) The blue lamp is the leftmost."] and asks_nothing_else(plain, ARGUED.parts(plain))
    assert not [one for one in what_is_put(plain).premises if one.startswith("The notes")]


_NTH = ("", "second", "third", "fourth", "fifth")
_KINDS = (
    ("boxes", ("oak box", "tin box", "paper box", "steel box", "glass box"), "is heavier than", "is lighter than", "is the {}heaviest", "is the {}lightest"),
    ("teas", ("assam", "sencha", "mint", "rooibos", "oolong"), "is more expensive than", "is cheaper than", "is the {}most expensive", "is the {}cheapest"),
    ("lamps", ("red lamp", "blue lamp", "green lamp", "white lamp", "black lamp"), "is to the left of", "is to the right of", "left", "right"),
    ("runners", ("Mia", "Ben", "Ivo", "Zoe", "Kofi"), "finished ahead of", "finished behind", "finished {}", "finished {}last"),
    ("singers", ("Ada", "Tom", "Pia", "Lars", "Uma"), "is older than", "is younger than", "is the {}oldest", "is the {}youngest"),
)


def _at(says: str, front: bool, number: int) -> str:
    if says in ("left", "right"):
        return f"is the {says}most" if number == 1 else f"is the {_NTH[number - 1]} from the {says}"
    if "finished" in says:
        return says.format(_NTH[number - 1] or "first") if front else says.format(number > 1 and f"{_NTH[number - 1]}-to-" or "")
    return says.format(number > 1 and f"{_NTH[number - 1]}-" or "")


def test_every_order_answered_is_what_every_order_there_is_gives():
    """Orders told at random, each answer beside all the arrangements that fit what was told."""
    rng, settled = random.Random(20261223), 0
    for _ in range(80):
        kind, names, before, behind, near, far = rng.choice(_KINDS)
        those = rng.sample(names, rng.randint(3, 5))
        the, one = ("", "") if those[0][0].isupper() else ("the ", "a ")
        so = rng.choice(list(itertools.permutations(those)))
        told, holds = [], []
        for _ in range(rng.randint(2, 4)):
            first, second = rng.sample(those, 2)
            if rng.random() < 0.5:
                ahead = so.index(first) < so.index(second)
                told.append(f"{the}{first} {before if ahead else behind} {the}{second}.")
                holds.append(lambda way, a=first, b=second, ahead=ahead: (way.index(a) < way.index(b)) == ahead)
            else:
                place, front = so.index(first), rng.random() < 0.5
                told.append(f"{the}{first} {_at(near if front else far, front, place + 1 if front else len(so) - place)}.")
                holds.append(lambda way, a=first, place=place: way.index(a) == place)
        front, number = rng.random() < 0.5, rng.randint(1, len(those))
        listed = ", ".join(one + name for name in those[:-1]) + f", and {one}{those[-1]}"
        offered = "\n".join(f"({chr(65 + at)}) {(the + name).capitalize() if the else name} {_at(near if front else far, front, number)}." for at, name in enumerate(those))
        text = f"There are {('three', 'four', 'five')[len(those) - 3]} {kind}: {listed}. {' '.join(line[:1].upper() + line[1:] for line in told)}\n{offered}"
        there = {way[number - 1 if front else -number] for way in itertools.permutations(those) if all(one(way) for one in holds)}
        found = answers(text)
        assert not found or found[0].startswith(f"({chr(65 + those.index(*there))})") and len(there) == 1, (text, found, there)
        assert found or len(there) > 1, text
        settled += bool(found)
    assert settled > 20
