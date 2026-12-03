"""Which act she takes, asked of her whole mind.

Her language model named the act she took wherever her look ahead had no view of it, and planned the acts after it from
its words; what she had worked out herself was read only to overrule it. Now the act is a decision asked of her whole
mind (core/cognition/a_decision_asked_of_her_mind.py). What she can see each act leading to, what the decision record carries for this situation,
what she just tried that failed and what waiting would cost each answer, weighted by
their observed outcomes. What comes of the act
is told back, which is how each comes to count for what it is worth.

A faculty of hers that can say something of the acts open to her answers here by registering for ``WHICH_ACT`` and
reading what it needs from the situation; nothing else need change for it to have its part in what she does.

Nothing here knows a world: an act is a name, what it says of itself and what it is expected to change.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from core.cognition.a_decision_asked_of_her_mind import (
    WHAT_CAME_OF_IT,
    Answer,
    Asked,
    Heard,
    answers,
    came_of_it,
    faculties_for,
)

__all__ = ["WHICH_ACT", "asked_of", "ranked_by", "what_came_of_it"]

#: The kind of decision: which of the acts open to her she takes now.
WHICH_ACT = "which act to take"
#: How long her faculties are given, in seconds. Each reads what the caller has already worked out.
WITHIN_S = 2.0

WHERE_EACH_LEADS = "where she can see each act leading"
WHAT_JUST_FAILED = "what she just tried that failed"
WHAT_WAITING_COSTS = "what waiting costs her here"

def asked_of(goal: str, options: Sequence[Any], *, ahead: Mapping[str, float],
             failed: Mapping[str, int], shape: str = "",
             waits: Mapping[str, float] | None = None, world_moves_per_s: float = 0.0) -> Asked:
    """The choice among ``options`` put as a decision of her whole mind. ``ahead`` is how far each act leads somewhere
    good, as her look ahead judged it; ``failed`` counts observed failures of each act.
    ``shape`` is the kind of situation, which is what makes two of them the same one to her record.
    ``waits`` is how long each act that is a way of waiting leaves her unable to act, and ``world_moves_per_s`` how
    often the world has been seen to do something of its own."""
    _ensure_heard()
    names = tuple(dict.fromkeys(str(option.name) for option in options))
    return Asked(kind=WHICH_ACT, options=names, key=shape, within_s=WITHIN_S, asks_her_sources=False,
                 in_the_stream=False, situation={
        "goal": goal,
        "ahead": {name: float(score) for name, score in ahead.items() if name in names and math.isfinite(float(score))},
        "failed": {name: int(times) for name, times in failed.items() if name in names and times > 0},
        "waits": {name: float(seconds) for name, seconds in (waits or {}).items() if name in names and seconds > 0},
        "world_moves_per_s": max(0.0, float(world_moves_per_s or 0.0)),
    })


def ranked_by(heard: Heard, order: Sequence[Any]) -> list[Any]:
    """``order`` as her mind stands on it: what it stands most for first, what it ruled out left out, and those it
    stands on alike in the order given."""
    standing = heard.standing
    if not standing:
        return list(order)
    at = {id(one): i for i, one in enumerate(order)}
    kept = [one for one in order if str(one.name) in standing]
    return sorted(kept, key=lambda one: (-standing[str(one.name)], at[id(one)]))


def what_came_of_it(heard: Heard | None, act: str, good: bool) -> None:
    """What came of taking ``act``: kept for her mind, so each faculty that had a view on it is scored by whether it
    was borne out."""
    if heard is None or act not in heard.asked.options:
        return
    came_of_it(heard, act, good)


async def _where_each_leads(asked: Asked) -> Answer | None:
    """Her look ahead's judgement of each act it could judge, from the best (+1) to the worst (-1) of them. One alone
    that it can see leading anywhere is the one it is for."""
    ahead = dict(asked.situation.get("ahead") or {})
    if not ahead:
        return None
    if len(ahead) == 1:
        return Answer(WHERE_EACH_LEADS, {next(iter(ahead)): 1.0},
                      because="it is the only one I can see leading anywhere")
    low, high = min(ahead.values()), max(ahead.values())
    if high - low <= 0.0:
        return None
    return Answer(WHERE_EACH_LEADS, {name: 2.0 * (score - low) / (high - low) - 1.0 for name, score in ahead.items()},
                  because="it is the best of the ways this could go")


async def _what_just_failed(asked: Asked) -> Answer | None:
    """Each act that just failed, against it by half again for each time."""
    failed = dict(asked.situation.get("failed") or {})
    favours = {name: -(1.0 - 0.5 ** int(times)) for name, times in failed.items() if name in asked.options}
    return Answer(WHAT_JUST_FAILED, favours, because="it was just tried and failed") if favours else None


async def _what_waiting_costs(asked: Asked) -> Answer | None:
    """Waiting against acting now, by how much of what the world does she would miss while she waited
    (core/cognition/what_happens_while_she_acts.py): for waiting where she would miss nothing, against it as what she
    would miss passes one of the world's own moves, and no view at one; and the other way about for every act that does
    not wait. A way of waiting is offered only where waiting would do something for her, and where the world does
    nothing meanwhile, whatever she would do now she can do as well after it."""
    waits = {name: float(seconds) for name, seconds in dict(asked.situation.get("waits") or {}).items()
             if name in asked.options}
    if not waits:
        return None
    per_s = float(asked.situation.get("world_moves_per_s") or 0.0)
    favours = {name: max(-1.0, min(1.0, 1.0 - seconds * per_s)) for name, seconds in waits.items()}
    best = max(favours.values())
    if best == 0.0:
        return None
    favours |= {name: -best for name in asked.options if name not in waits}
    because = ("I can wait here without missing anything" if max(favours.values()) > 0
               else "the world would move on while I waited")
    return Answer(WHAT_WAITING_COSTS, favours, because=because)


#: Each faculty that answers here: its name, how it answers, and what its view rests on that another's may too.
_FACULTIES: tuple[tuple[str, Any, tuple[str, ...]], ...] = (
    (WHERE_EACH_LEADS, _where_each_leads, ()),
    (WHAT_JUST_FAILED, _what_just_failed, (WHAT_CAME_OF_IT,)),
    (WHAT_WAITING_COSTS, _what_waiting_costs, ()),
)


def _ensure_heard() -> None:
    """Each faculty here registered for ``WHICH_ACT``, again where something has cleared what was registered."""
    have = set(faculties_for(WHICH_ACT))
    for name, answerer, rests_on in _FACULTIES:
        if name not in have:
            answers(name, kinds=(WHICH_ACT,), rests_on=rests_on)(answerer)


_ensure_heard()
