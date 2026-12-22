"""Which of the things she is offered she would rather have, from what each has been to her.

Somebody asks "tea or coffee". The answer is hers, so it is read off her record (core/conation/what_she_wants.py) and her
model is not asked. Each thing offered is appraised as every thing she wants is: what its turns have been worth to her,
what it is pictured to be worth from its company, what she still has to find out about it, and what having just had it does
to the want. So the answer moves with how she is and with what she has lately had, and a thing she has found she dislikes
stands below one she knows nothing of.

Where nothing offered is anything she has met, or two come out level, she has no preference, and that is the answer. Nothing
is picked for her.

    worth     the appraisal's own decision value where the thing has been worth something to her or is still to be found
              out; her liking where that is below nothing, so what she dislikes counts against it
    sure      the chance that the one she would rather have has been worth more to her than the next, from how unsure her
              record is of each. Below a half where she has liked the other more and has more still to find out about this
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from core.conation.state import Incentive

__all__ = ["Drawn", "Rather", "how_she_is_drawn", "which_she_would_rather"]


@dataclass(frozen=True)
class Drawn:
    """How one thing draws her at this moment, and what that was worked out from."""

    state: Any
    utility: float
    pictured: float
    stake: float


def how_she_is_drawn(record: Any, thing: Any, engine: Any, noise: float, floor: float, *, after_s: float = 0.0) -> Drawn:
    """One thing of hers, appraised as it stands now, or as it will ``after_s`` seconds from now. ``floor`` is the least
    variance a contact can leave."""
    gain = thing.unsure / (thing.unsure + noise)
    after = max(floor, thing.unsure * (1.0 - gain))
    # What she has to go on. Curiosity needs a foothold: it rises with how much of an exchange the thing was, and something
    # mentioned in passing leaves little to be curious about (Loewenstein 1994; Silvia 2005). A thing no exchange named is
    # one she went to, and that is a whole foothold. A stake in a thing is something to go on, however briefly it was
    # mentioned: she wants to find out about what comes with a thing she cares about for that thing's sake.
    stake = record.care.stake(thing.key)
    pictured = record.pictured(thing.key)
    state = engine.appraise(
        Incentive(
            key=thing.key,
            description=thing.label,
            # Her own share of what its turns were worth, or what it is pictured to be worth from its company, whichever is
            # more: she can want what she has only pictured. And what the doing was worth while it lasted: a thing worth
            # doing is wanted whatever it came to.
            cached_value=max(
                max(0.0, thing.liking), pictured, max(0.0, thing.during.liking) if thing.during.times else 0.0,
            ) if thing.contacts else None,
            cue_salience=thing.stood_out,
        ),
        epistemic_affordance=max(thing.stood_out if thing.named else 1.0, stake),
        observed_errors=tuple(thing.prediction_errors),
        prior_variance=[thing.unsure],
        posterior_variance=[after],
        after_s=after_s,
    )
    return Drawn(state, float(engine.utility(state)), pictured, stake)


@dataclass(frozen=True)
class Rather:
    #: The one she would rather have, or None where her record tells none of them apart.
    chosen: str | None
    sure: float
    worth: dict[str, float]
    #: What was offered that she has never met.
    unmet: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"chosen": self.chosen, "sure": round(self.sure, 4), "unmet": list(self.unmet),
                "worth": {key: round(value, 6) for key, value in self.worth.items()}}


def which_she_would_rather(record: Any, offered: Iterable[str], *, after_s: float = 0.0) -> Rather:
    """Her preference among ``offered``, each a thing's key in her record ("topic:Tea"): the one she has now, or the one she
    will have ``after_s`` seconds from now."""
    keys = [str(key) for key in dict.fromkeys(offered) if str(key).strip()]
    met = {key: thing for key in keys if (thing := record.thing(key)) is not None and thing.contacts > 0}
    drawn = record.drawn_to(met.values(), after_s=after_s)
    worth = {}
    for key in keys:
        thing = met.get(key)
        if thing is None:
            worth[key] = 0.0
        elif record.known(key) is False or thing.liking < 0.0 and drawn[key].utility <= 0.0:
            worth[key] = min(thing.liking, 0.0)
        else:
            worth[key] = max(0.0, drawn[key].utility)
    unmet = tuple(key for key in keys if key not in met)
    if len(keys) < 2 or not met:
        return Rather(None, 0.0, worth, unmet)
    first, second = sorted(keys, key=lambda key: -worth[key])[:2]
    if worth[first] <= worth[second]:
        return Rather(None, 0.5, worth, unmet)
    apart = _likes(met.get(first)) - _likes(met.get(second))
    doubt = math.sqrt(sum(_doubt(record, met.get(key)) for key in (first, second)))
    return Rather(first, 0.5 * (1.0 + math.erf(apart / (doubt * math.sqrt(2.0)))) if doubt else 1.0, worth, unmet)


def _likes(thing: Any) -> float:
    return thing.liking if thing is not None else 0.0


def _doubt(record: Any, thing: Any) -> float:
    return thing.unsure if thing is not None else record.unknown
