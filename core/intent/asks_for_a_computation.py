"""Whether a request asks for something to be worked out, or asks about the world in words that carry numbers.

The kind of a request was read by its words and shape (core/brain/reasoning_task_kinds.py): "how many" is math, and so
is prose with three numbers, a word such as "exactly" and a "which". LIVE 4 December 2026, 05:43, typed into her window:
"How tall is Mount Everest, exactly? I've seen 8,848 m in one place and 8,849 m in another, and something about 8,844
too. Which is right, and why do they differ?" was a quantitative puzzle by that shape. Her code runners were offered for
it, and after her answer was drafted the reasoning amplifier asked her model for four Python programs; none could be
checked, the draft stood, and the turn took 7 minutes 16 seconds.

This reads the request by meaning, on her encoder, against declared examples of each kind: problems whose answer is
worked out from what they state, and questions whose answer is a fact of the world, numbers and all. It decides only
where its own measured boundary decides, and says nothing otherwise, so a request it cannot place keeps the kind its
words gave it.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

__all__ = ["asks_for_a_computation"]

logger = logging.getLogger(__name__)

#: Worked out from what the request states: a sum, a conversion, a puzzle with its rules.
_WORKED_OUT = (
    "What is 15% of 340?",
    "Convert 1203321 from base 4 to base 10.",
    "Four people cross a bridge at night in 1, 2, 7 and 10 minutes; at most two cross at once with the one torch. "
    "What is the shortest total time?",
    "Six people sit at a round table; Chen is opposite Diaz and Ellis sits next to neither. Who is on Chen's left?",
    "A train leaves at 3 pm at 60 mph and another at 4 pm at 80 mph on the same track. When does the second catch up?",
    "What is the sum of the first 100 prime numbers?",
    "In how many ways can 8 rooks stand on a chessboard so that no two attack each other?",
    "Pens are 3 for $2. How much do 27 pens cost?",
    "Solve 3x + 7 = 25 for x.",
    "What is the remainder when 2 to the power of 100 is divided by 7?",
    "Three switches outside a closed room control one bulb inside. With one visit, how do you tell which it is?",
    "If I invest $1,000 at 5% compounded yearly, how much will I have after 10 years?",
)
#: A fact of the world, which a source holds and nothing stated in the request settles, numbers or not.
_A_FACT_OF_THE_WORLD = (
    "How tall is the Eiffel Tower?",
    "How many people live in Tokyo?",
    "What is the population of Canada now, 38 million or 40?",
    "Is the Amazon river 6,400 km long or nearer 7,000, and why do the figures differ?",
    "How deep is the Mariana Trench exactly? One source says 10,994 m and another 11,034 m.",
    "How many moons does Jupiter have now?",
    "What year did the Berlin Wall fall?",
    "How much does a new Tesla Model 3 cost today?",
    "Is the speed of sound 343 or 340 metres per second, and which is right?",
    "How old was Mozart when he died?",
    "What was the score in the last World Cup final?",
    "How many calories are in a banana?",
)

_SURFACE: list[Any] = []
_SURFACE_FAILED: list[bool] = []
#: What was decided off her event loop, by the request's text, for an ask on her loop to read without computing.
_DECIDED: dict[str, bool] = {}


def _surface() -> Any:
    if _SURFACE:
        return _SURFACE[0]
    if _SURFACE_FAILED:
        return None
    try:
        from core.language.learned_matcher import LearnedMatcher, her_encoder_only

        # Her encoder or nothing: this reading takes code runners and a search of programs away from a turn, and a
        # boundary measured on hashed words decides nonsense.
        _SURFACE.append(LearnedMatcher(name="asks_for_a_computation", positives=_WORKED_OUT,
                                       negatives=_A_FACT_OF_THE_WORLD, features=her_encoder_only))
        return _SURFACE[0]
    except (ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("the computation surface could not be built, so the kind stays the words' (%s: %s)",
                     type(exc).__name__, exc)
        _SURFACE_FAILED.append(True)
        return None


def _on_an_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def asks_for_a_computation(message: object) -> bool | None:
    """True when the request asks for something to be worked out from what it states, False when it asks for a fact of
    the world, None when the surface cannot tell (no encoder yet, or the request sits where its declared examples
    overlap)."""
    text = str(message or "").strip()
    verdict = _DECIDED.get(text)
    if verdict is not None:
        return verdict
    surface = _surface()
    if not text or surface is None:
        return None
    try:
        # On an event loop's thread it never computes: it answers from what it decided before, or leaves the request to
        # the matcher's warmer, as core/intent/asks_for_code_work.py does.
        if _on_an_event_loop():
            return surface.decide_without_waiting(text)
        verdict = surface.decide(text)
        if verdict is not None:
            _DECIDED[text] = verdict
        return verdict
    except (RuntimeError, TypeError, ValueError) as exc:
        logger.debug("the computation surface would not decide (%s: %s)", type(exc).__name__, exc)
        return None
