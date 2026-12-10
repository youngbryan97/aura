"""Which kit a program asked for is built on, as a decision asked of her whole mind
(core/cognition/a_decision_asked_of_her_mind.py).

Her model chose it. The design it wrote said how a game is played or an app is used, and that named the kit
(core/making/kits.py ``kit_for``). Bryan, 5 December 2026: "F25 on any model decision. I prefer real systems
engineering". So which kit a program is built on, or none, is asked of her whole mind, and what answers is her own:

- what was asked for, as her readers read it: her entailment reader reads what the person wants (a game or an app; a
  figure moving, or a board; things kept, or something worked out), and the world reading
  (core/making/what_a_game_is_made_of.py) splits a game of a moving figure among the ways the world engine plays one.
  Both rest on the one entailment reader, so they are one view, and they are multiplied as chances, not summed.
- her model's design, heard and scored by what comes of the build. It decides nothing.
- her memory of this situation and of situations like it, which every decision has (what came of each kit before).

What came of it is told back: a kit that could not begin what was read, at once; a build that finished, or was let go as
far as it goes, when it ends.

A request is not a statement, and that is why the reader is asked what the person wants. Asked whether "This is a game"
follows from "make me a game where a penguin slides down an icy mountain", the reader said it did not (-0.78). Measured
5 December 2026, before anything was wired, on requests whose kits were written down before any reader saw them. On 36
written for it, 25 were read right. On her own 23 requests it was 19, and on the 10 of those where her model chose a
kit, it was 10, as her model was. On 28 written after the first measurement and run once, it was 20; building every one
by hand would have been right for 6. Where it does no better: board games read as none of the kits (noughts and
crosses, a match-three, sliding tiles), two of four catching games, and a reading list. What kind of program it is
(game, app, site or tool) is asked of her mind before it is designed (core/making/which_kind.py); where it chose one, the
kit is one of that kind.
"""
from __future__ import annotations

import logging
import math
from typing import Any

from core.cognition.a_decision_asked_of_her_mind import (
    HER_MODEL,
    Answer,
    Asked,
    Heard,
    answers,
    ask_her_mind,
    came_of_it,
)
from core.making.kits import KITS, Kit, kit_for

logger = logging.getLogger("Making.WhichKit")

__all__ = ["BY_HAND", "OPTIONS", "WHICH_KIT", "came_of_the_kit", "read_as_wanted", "which_kit"]

#: The kind of decision, as her mind keeps what came of it.
WHICH_KIT = "which kit a program asked for is built on"
#: Built on none of the kits: written by hand, as before there were any.
BY_HAND = "on none of them, written by hand"
OPTIONS: tuple[str, ...] = (*KITS, BY_HAND)
#: The kits of the world engine, each with the ways its player moves (core/making/what_a_game_is_made_of.py FAMILIES).
_WORLD = tuple(played for played, kit in KITS.items() if kit.name == "world")
_BOARD = next(played for played, kit in KITS.items() if kit.name == "game")
_RECORDS = next(played for played, kit in KITS.items() if kit.name == "records")
_RECKON = next(played for played, kit in KITS.items() if kit.name == "reckon")
#: What the person may want, each as a sentence that follows from what they asked where it is so.
WANTS: dict[str, str] = {
    "game": "The person wants a game.", "app": "The person wants an app.",
    "figure": "The person wants a game where a character moves around.",
    "board": "The person wants a game played with pieces on a board.",
    "keeping": "The person wants to keep a list of things, with details about each one.",
    "working": "The person wants something that works out an answer from what they put in.",
}
_READERS = "her entailment reader"


def _either(one: float, other: float) -> tuple[float, float, float]:
    """The chances of one, the other and neither, from how likely each is alone; where both are, half to each."""
    first, second, neither = one * (1 - other) + one * other / 2, other * (1 - one) + one * other / 2, (1 - one) * (1 - other)
    whole = first + second + neither
    return first / whole, second / whole, neither / whole


def read_as_wanted(asked: str) -> dict[str, float] | None:
    """The chance of each option, from what the person wants as her readers read it; None where her entailment reader
    cannot be had. Not on the event loop: it may load."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows
    from core.making import what_a_game_is_made_of as made_of
    from core.making.what_is_named import with_what_is_named

    # What is wanted is read with what her library says of the things named that her reader has no word for.
    follows = how_far_each_follows(with_what_is_named(asked), list(WANTS.values()))
    if follows is None:
        return None
    chance = {name: (1.0 + float(f)) / 2.0 for name, f in zip(WANTS, follows, strict=True)}
    game, app = chance["game"], chance["app"]
    a_game = game / (game + app) if game + app > 0 else 0.5
    figure, board, other_game = _either(chance["figure"], chance["board"])
    keeping, working, other_app = _either(chance["keeping"], chance["working"])
    found = {_BOARD: a_game * board, _RECORDS: (1 - a_game) * keeping, _RECKON: (1 - a_game) * working,
             BY_HAND: a_game * other_game + (1 - a_game) * other_app}
    reading = made_of.read(asked)
    ways = made_of.held(reading) if reading is not None else None
    if ways is None:
        # No figures and things the world engine moves were read, so no game on it can be built from what was asked.
        found.update({played: 0.0 for played in _WORLD})
        found[BY_HAND] += a_game * figure
        return found
    moves = ways.spread("moves")
    for played in _WORLD:
        found[played] = a_game * figure * sum(moves.get(way, 0.0) for way in made_of.FAMILIES.get(played, ()))
    return found


def _support(chance: float, among: int) -> float:
    """How far a chance stands above one in ``among``, from -1 (none) to 1 (certain): the log of how many times chance it
    is, over the log of ``among``."""
    return max(-1.0, min(1.0, math.log(max(chance, 1e-9) * among) / math.log(among)))


def _register() -> None:
    @answers("what was asked for, as her readers read it", kinds=(WHICH_KIT,), rests_on=(_READERS,))
    def _as_her_readers_read_it(asked: Asked) -> Answer | None:
        found = read_as_wanted(str(asked.situation.get("asked") or ""))
        if found is None:
            return None
        return Answer("what was asked for, as her readers read it",
                      {option: _support(found.get(option, 0.0), len(asked.options)) for option in asked.options},
                      because="what the person wants, read by entailment, and how its player moves, read by the world reading")

    @answers("her model's design", kinds=(WHICH_KIT,), rests_on=(HER_MODEL,))
    def _as_her_model_designed_it(asked: Asked) -> Answer | None:
        chose = str(asked.situation.get("designed") or "")
        return Answer("her model's design", {chose: 1.0}, because="the kit its design named") if chose in asked.options else None


_register()


async def which_kit(asked_for: str, design: Any, *, of: str | None = None) -> tuple[Kit | None, Heard]:
    """The kit a program asked for is built on, as her whole mind decides it, and what it heard; None where it is to be
    written by hand, or nothing was chosen. With ``of``, the kind of program her mind decided it is, only kits for that kind
    are options. With no ``design``, asked before anything is designed, nothing is heard of a design: what her model designs is
    heard and decides nothing (``_as_her_model_designed_it``), so her mind chooses as it would with one."""
    named = kit_for(design)
    options = tuple(option for option in OPTIONS if of is None or option == BY_HAND or KITS[option].of == of)
    designed = {} if design is None else {"designed": named.played if named is not None else BY_HAND}
    heard = await ask_her_mind(Asked(
        kind=WHICH_KIT, options=options, key=asked_for, one_right=True, within_s=120.0, asks_her_sources=False,
        situation={"asked": asked_for, **designed}))
    kit = KITS.get(heard.chosen or "")
    logger.info("Which kit %r is built on: %s", asked_for[:80], heard.chosen or f"none chosen ({heard.why})")
    return kit, heard


def came_of_the_kit(heard: Heard | None, good: bool) -> None:
    """What came of building on what was chosen (by hand where nothing was), told to her mind. Kept off the event loop by
    what keeps it (core/runtime/what_she_learned.py ``change``)."""
    if heard is not None:
        came_of_it(heard, heard.chosen or BY_HAND, good)
