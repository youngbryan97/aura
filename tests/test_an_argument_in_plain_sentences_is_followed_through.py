"""An argument in plain sentences, about anything, is read by its every, no, some, only, if and unless, and worked out exactly."""
from __future__ import annotations

import asyncio
import itertools
import random

import pytest

from core.cognition.settled_from_the_words import ARGUED, PUT_TOGETHER, settled_parts
from core.cognition.what_a_clause_claims import Clauses
from core.cognition.what_plain_statements_come_to import what_is_put, worked_out
from core.language.english_grammar import held, parse, prewarm_binding_grammars
from core.language.words_of_a_sentence import words_of
from core.reasoning.said_of_all import (
    ANYBODY,
    both,
    either,
    follows,
    implied,
    is_said_of_all,
    of_whom,
)
from core.reasoning.what_is_said import NOT_SETTLED


@pytest.fixture(scope="module", autouse=True)
def grammars_loaded():
    asyncio.run(asyncio.to_thread(prewarm_binding_grammars))
    assert held()


def answers(text: str) -> list[str | None]:
    put = what_is_put(text)
    return [] if put is None else worked_out(put.problem(text))


def claims(sentence: str) -> list:
    return Clauses().claims(words_of(parse(sentence)))


def of(what: str, who: str = ANYBODY) -> list:
    return ["so", who, what, True]


# ── the logic ──────────────────────────────────────────────────────────


def _holds(claim, world, who=None) -> bool:
    kind = claim[0]
    if kind == "so":
        return (claim[2] in world[who if claim[1] == ANYBODY else claim[1]]) is claim[3]
    if kind == "not":
        return not _holds(claim[1], world, who)
    if kind == "count":
        return claim[2] <= sum(_holds(one, world, who) for one in claim[1]) <= claim[3]
    of_them = [one for one in world if claim[1] is None or _holds(claim[1], world, one)]
    return (all if kind == "every" else any)(_holds(claim[2], world, one) for one in of_them)


def _some_claim(rng: random.Random, names, sorts):
    def said(deep: int):
        if not deep or rng.random() < 0.5:
            one = of(rng.choice(sorts))
            return ["not", one] if rng.random() < 0.4 else one
        return rng.choice((both, either))(said(deep - 1), said(deep - 1))

    kind = rng.random()
    if kind < 0.6:
        claim = [rng.choice(("every", "some")), None if rng.random() < 0.15 else said(1), said(1)]
        return ["not", claim] if rng.random() < 0.2 else claim
    first, second = (["so", rng.choice(names), rng.choice(sorts), rng.random() < 0.6] for _ in range(2))
    return first if kind < 0.85 else implied(first, second)


def test_what_follows_is_what_is_so_in_every_world():
    """Beside every world there can be with one individual of each sort there is, for statements of one individual at a time."""
    rng, names, sorts = random.Random(20261223), ("ana", "ben"), ("p", "q", "r")
    kinds = [frozenset(some) for size in range(4) for some in itertools.combinations(sorts, size)]
    worlds = [dict(zip((*names, *(f"x{at}" for at in range(len(others)))), (one, other, *others), strict=True))
              for one in kinds for other in kinds for size in range(len(kinds) + 1) for others in itertools.combinations(kinds, size)
              if not size or size <= 3 or size == len(kinds)]
    seen = set()
    for _ in range(100):
        given, goal = [_some_claim(rng, names, sorts) for _ in range(rng.randint(1, 3))], _some_claim(rng, names, sorts)
        assert all(map(is_said_of_all, [*given, goal]))
        fits = {_holds(goal, world) for world in worlds if all(_holds(one, world) for one in given)}
        came_to = follows(given, goal)
        # A few individuals are enough to show that something need not be so, and never that it must.
        assert came_to == {frozenset(): None, frozenset({True}): "yes", frozenset({False}): "no"}.get(frozenset(fits), NOT_SETTLED), (given, goal)
        seen.add(came_to)
    assert seen == {None, "yes", "no", NOT_SETTLED}


# ── a sentence ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(("sentence", "meant"), [
    ("Every gardener owns a spade.", ["every", of("gardener"), of("own spade")]),
    ("No gardener is a sailor.", ["every", of("gardener"), ["not", of("sailor")]]),
    ("Only members can vote.", ["every", of("can vote"), of("member")]),
    ("Whoever is neither a baker nor a cook is a guest.", ["every", ["not", either(of("baker"), of("cook"))], of("guest")]),
    ("Being a pilot is necessary for being a captain.", ["every", of("captain"), of("pilot")]),
    ("Being a captain is sufficient for being a pilot.", ["every", of("captain"), of("pilot")]),
    ("If someone is a captain, then they are a pilot.", ["every", of("captain"), of("pilot")]),
    ("There is a sailor who is not a cook.", ["some", None, both(of("sailor"), ["not", of("cook")])]),
    ("It is not the case that Mia is a cook.", ["not", of("cook", "mia")]),
    ("The pump is off unless the tank is full.", implied(["not", of("full", "tank")], of("off", "pump"))),
    ("Mia has no garden.", ["not", of("have garden", "mia")]),
    ("Cats are animals.", ["every", of("cat"), of("animal")]),
    ("Everybody who does not like tea drinks coffee.", ["every", ["not", of("like tea")], of("drink coffee")]),
    ("Mia is a cook, a pilot, and a sailor.", both(of("cook", "mia"), of("pilot", "mia"), of("sailor", "mia"))),
])
def test_a_sentence_is_taken_for_what_it_claims(sentence, meant):
    assert claims(sentence) == [meant]


@pytest.mark.parametrize("sentence", [
    "Most cats are friendly.", "Mia might be at home.", "Mia is taller than Ben.", "Every student except Mia passed.", "Cats are friendly.",
    "Mia sings when Ben plays.", "Few people came.", "Mia is a cook because Ben is one.",
])
def test_a_sentence_that_says_more_than_is_read_is_left(sentence):
    assert not claims(sentence)


def test_a_sentence_that_can_be_taken_two_ways_is_taken_both():
    assert len(claims("Mia is a cook and a pilot or a sailor.")) == 2
    # Said of one, or of whoever is late.
    assert {one[0] for one in claims("Somebody who is late pays a fine.")} == {"some", "every"}


# ── a text ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("text", "came_to"), [
    ("All whales are mammals. All mammals breathe air. So all whales breathe air. Is this argument valid?", ["yes"]),
    ("All whales are mammals. Some mammals live on land. So some whales live on land. Does that follow?", ["no"]),
    ("If the pump is broken, the tank is empty. The tank is not empty. Is the pump broken?", ["no"]),
    ("Neither Mia nor Ben likes tea. Everybody who does not like tea drinks coffee. Does Ben drink coffee?", ["yes"]),
    ("Every student passed the exam. Mia is a student. Did Mia pass the exam?", ["yes"]),
    # The grammar takes "Clay lies" for two nouns and "Will" for a verb.
    ("Question: Clay lies. Will says Clay tells the truth. Rose says Will lies. Does Rose tell the truth?", ["yes"]),
    ("Mia tells the truth. Ben says Mia lies. Ivo says Ben lies. Does Ivo tell the truth?", ["yes"]),
])
def test_what_follows_is_worked_out(text, came_to):
    assert answers(text) == came_to


@pytest.mark.parametrize("text", [
    "The door was open. Ben closed the door. Is the door open?",
    "The light was off. Mia pressed the switch. Was the light off?",
    "Birds fly. Penguins are birds. Do penguins fly?",
    "Birds can fly. Penguins are birds. Can penguins fly?",
    "Most cats are friendly. Tom is a cat. Is Tom friendly?",
    "Mia is a nurse. All nurses are kind. She left the hospital. Is Mia kind?",
    "Somebody who is late pays a fine. Mia is late. Does Mia pay a fine?",
    "Every member can vote. Mia can vote. Is Mia a member?",
    "Everyone here speaks French or German. Does Mia speak French?",
    "Is it going to rain? I am asking for a friend.",
])
def test_what_is_not_settled_is_left_open(text):
    assert set(answers(text)) <= {None}


def test_an_argument_is_not_called_unsound_where_a_reason_was_not_read():
    argued = "All whales are mammals. {} So all whales breathe air. Is this argument valid?"
    assert answers(argued.format("Some mammals are large.")) == ["no"]
    assert answers(argued.format("Mammals would hardly manage without air.")) == [None]


def test_which_of_several_has_to_be_so():
    text = ("Every gardener owns a spade. No sailor owns a spade. Mia is a gardener. Which of the following {}?\n"
            "(A) Mia is a sailor.\n(B) Mia owns a spade.\n(C) Mia is a pilot.")
    [must] = ARGUED.parts(text.format("must be true"))
    [cannot] = ARGUED.parts(text.format("cannot be true"))
    assert (must.answer, cannot.answer) == ("(B) Mia owns a spade.", "(A) Mia is a sailor.")
    # Two of them may be so, and neither is the answer.
    assert not ARGUED.parts(text.format("could be true"))


def test_each_part_says_what_it_answers_and_what_it_rests_on():
    text = "Hello! Every gardener owns a spade. Mia is a gardener. Does Mia own a spade? And what is the capital of Peru?"
    [part] = [one for one in settled_parts(text) if one.producer == ARGUED.producer]
    assert part.asked == "Does Mia own a spade" and text[slice(*part.span)] == part.asked and part.answer == "Yes, Mia does."
    assert part.premises == ("Every gardener owns a spade", "Mia is a gardener")


def test_what_statements_of_named_people_settle_is_answered_once():
    text = "Every valve is either open or closed. If the red valve is open, the blue valve is closed. The red valve is open. Is the blue valve open?"
    assert [one.producer for one in settled_parts(text)] == [PUT_TOGETHER.producer]


def test_the_whole_of_an_argument_reaches_her_engine():
    from core.cognition.native_problem import work_out_native_directive

    text = ("Everyone has relatives. The following argument is about some of them: First, no aunt of Mia is a cousin of Ben. Second, every "
            "neighbour of Ivo is an aunt of Mia. Therefore, no neighbour of Ivo is a cousin of Ben. Is the argument, given the premises, "
            "valid or invalid?\nOptions:\n- valid\n- invalid")
    came_to = asyncio.run(work_out_native_directive(text, within_s=20.0))
    assert came_to is not None and came_to.complete and came_to.text.startswith("The argument is valid. ")
    assert came_to.receipt["way"] == ARGUED.producer


def test_everybody_named_is_found():
    assert set(of_whom(both(of("p", "ana"), ["every", None, of("p")]))) == {"ana", ANYBODY}


def test_a_question_in_the_quotation_that_holds_an_argument_is_not_asked_of_her():
    from core.cognition.settled_from_the_words import asks_nothing_else

    argued = "The following argument is about that: No aunt of Mia is a cook. Ann is an aunt of Mia. So Ann is not a cook."
    quoted = f'"Is Ann a cook? {argued}"\nIs the argument valid?'
    parts = ARGUED.parts(quoted)
    assert [part.answer for part in parts] == ["The argument is valid."] and asks_nothing_else(quoted, parts)
    asked_here = f"Who is Ann? {argued} Is the argument valid?"
    assert not asks_nothing_else(asked_here, ARGUED.parts(asked_here))
