"""A question about the world that carries numbers is not a problem to work out (core/intent/asks_for_a_computation.py).

LIVE 4 December 2026, 05:43, typed into her window: "How tall is Mount Everest, exactly? I've seen 8,848 m ... 8,849 m
... 8,844 too. Which is right, and why do they differ?" had the shape of a quantitative puzzle. Her code runners were
offered for it, four programs were asked of her model after her answer was drafted, none could be checked, and the turn
took 7 minutes 16 seconds. Her reading by meaning may now take that reading away, and nothing else.

Measured on her encoder beside the word check, 4 December 2026: on these held-out requests the words read 5 of 10
questions about the world as computations and the reading by meaning none; on a blind set of 16, 3 and 1. Both readings
miss the same computations the words miss, since the reading only takes one away: 5 of 10 held out, 3 of 8 blind.
"""
from __future__ import annotations

import pytest

from core.brain import reasoning_amplifier_v2 as amplifier
from core.intent import asks_for_a_computation as reader
from core.intent.declared_capability import settles_by_computation

LIVE = ("How tall is Mount Everest, exactly? I've seen 8,848 m in one place and 8,849 m in another, and something "
        "about 8,844 too. Which is right, and why do they differ?")
#: Held out of the declaration: none of these is among its examples.
HELD_OUT_WORKED = [
    "What is 17 times 23?",
    "A recipe for 4 people needs 300 g of flour. How much flour for 10 people?",
    "What is the probability of rolling two sixes with two dice?",
    "A car uses 6 litres per 100 km. How much fuel does it need for 450 km?",
    "If 12 people each shake hands with every other person once, how many handshakes are there?",
    "What is the smallest number divisible by every number from 1 to 10?",
    "A bat and a ball cost $1.10 in all, and the bat costs $1 more than the ball. How much is the ball?",
    "Three boxes are labelled apples, oranges and mixed, and every label is wrong. Which box do you open to fix them all?",
    "How many minutes are there in 3.5 days?",
    "If a tank fills in 6 hours and drains in 9, how long does it take to fill with the drain open?",
]
HELD_OUT_WORLD = [
    LIVE,
    "How long is the Great Wall of China? I've read 21,196 km and also 8,850 km.",
    "How many bones are in the adult human body?",
    "How many countries are members of the UN?",
    "When was the first iPhone released, and what did it cost?",
    "How far is the Moon from Earth, is it 384,400 km?",
    "What is the world record for the 100 m sprint?",
    "How many people died in the 1906 San Francisco earthquake? Estimates I've seen range from 700 to 3,000.",
    "How many species of penguin are there, 17 or 18?",
    "What was the GDP of Germany last year?",
]


class _Surface:
    def __init__(self, says):
        self.says = says

    def decide(self, text):
        return self.says


@pytest.fixture
def surface(monkeypatch):
    def set_to(says):
        monkeypatch.setattr(reader, "_surface", lambda: _Surface(says))
        monkeypatch.setattr(reader, "_DECIDED", {})
    return set_to


def test_the_live_question_has_the_shape_of_a_puzzle_by_its_words():
    assert amplifier.classify_task_type(LIVE) == "math"


def test_a_request_read_as_a_fact_of_the_world_is_neither_amplified_nor_given_code_runners(surface):
    surface(False)
    assert amplifier.is_amplifiable(LIVE) is None
    assert settles_by_computation(LIVE) is False


@pytest.mark.parametrize("says", [True, None])
def test_where_the_reading_says_computation_or_cannot_tell_the_words_stand(surface, says):
    surface(says)
    assert amplifier.is_amplifiable(LIVE) == "math"
    assert settles_by_computation(LIVE) is True


def test_the_reading_never_adds_a_computation_the_words_did_not_find(surface):
    surface(True)
    missed = "A bat and a ball cost $1.10 in all, and the bat costs $1 more than the ball. How much is the ball?"
    assert amplifier.is_amplifiable(missed) is None
    assert settles_by_computation(missed) is False


def test_on_an_event_loop_it_never_computes(monkeypatch):
    import asyncio

    asked: list[str] = []

    class _Counting:
        def decide(self, text):
            asked.append("decide")
            return False

        def decide_without_waiting(self, text):
            asked.append("without waiting")
            return None

    monkeypatch.setattr(reader, "_surface", lambda: _Counting())
    monkeypatch.setattr(reader, "_DECIDED", {})

    async def on_her_loop():
        return reader.asks_for_a_computation(LIVE)

    assert asyncio.run(on_her_loop()) is None and asked == ["without waiting"]
    assert reader.asks_for_a_computation(LIVE) is False and asked[-1] == "decide", "off the loop it decides"
    assert asyncio.run(on_her_loop()) is False and asked[-1] == "decide", "and on the loop it reads what was decided"


def test_with_no_encoder_the_reader_says_nothing(monkeypatch):
    monkeypatch.setattr(reader, "_surface", lambda: None)
    assert reader.asks_for_a_computation(LIVE) is None


def test_no_held_out_request_is_among_the_declared_examples():
    declared = {*reader._WORKED_OUT, *reader._A_FACT_OF_THE_WORLD}
    assert not declared & {*HELD_OUT_WORKED, *HELD_OUT_WORLD}


@pytest.fixture
def her_encoder():
    """What reads a request, with her encoder loaded now (as in test_a_question_about_a_language_is_not_work_on_code)."""
    from core.cognition.evidence_relevance import prewarm_evidence_relevance, semantic_routing_ready

    try:
        prewarm_evidence_relevance()
    except RuntimeError as exc:
        pytest.skip(f"her encoder is not available here: {exc}")
    found = reader._surface()
    if found is None or not found._prepare() or not semantic_routing_ready():
        pytest.skip("her encoder is not available here")
    assert found.features([LIVE]), "her encoder is there, and reads nothing"
    return found


@pytest.mark.model
@pytest.mark.parametrize("request_text", HELD_OUT_WORLD)
def test_on_her_encoder_a_fact_of_the_world_is_not_a_computation(her_encoder, request_text):
    assert her_encoder.decide(request_text) is not True, request_text


@pytest.mark.model
@pytest.mark.parametrize("request_text", HELD_OUT_WORKED)
def test_on_her_encoder_a_computation_is_never_vetoed(her_encoder, request_text):
    assert her_encoder.decide(request_text) is not False, request_text
