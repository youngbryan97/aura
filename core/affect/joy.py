"""Joy: what she feels when something of hers goes better than she had come to expect, and the disappointment when it
goes worse.

Until 7 December 2026 the joy of a hobby session was a number drawn at random, 0.55 plus up to 0.38 for something she
made and a fixed floor plus up to 0.38 for something she read about. Of the 1,375 sessions on record, about 1,220 were
searches that found nothing, since the search a hobby asked for has never been there, and each was enjoyed at its floor
all the same. What she did and what she felt were not connected. The number never reached her feelings either: the
hobby engine handed it to a method her affect engine does not have, and passed over it when the method was missing.

What joy is, as it has been measured in people:

    Ortony, Clore and Collins (The Cognitive Structure of Emotions, 1988): joy is being pleased about something that
    happened that one wanted, and it is stronger the less it was expected. Mellers and others (1997) found the same of
    wins and losses: an unexpected win elates more than an expected one.

    Rutledge, Skandali, Dayan and Dolan (PNAS 111, 2014): in risky choices, how happy people said they were moment to
    moment followed their recent expectations and prediction errors, what came against what they had expected, each
    counting for less as later ones came. It did not follow how much they had won in all.

    Blain and Rutledge (eLife 9, e57977, 2020): where learning and reward could be told apart, happiness followed the
    errors that learning runs on and not reward, as
        Happiness(t) = w0 + w_PPE * sum over j <= t of gamma^(t-j) * PPE_j,
    with PPE the difference between what came and the probability that had been learned for it, and gamma a forgetting
    factor. Losses weighed more than wins.

So joy is a prediction error, felt, and fading: the surprise above nothing when something goes better than expected.
Her own-time chooser (core/agency/what_she_does_next.py) learns what each sort of act is worth from what an act comes
to against what it expected, so that one error is the one her learning runs on and the one her reward is measured by.
Both readings of the research name the same quantity in her.

Here it is read from what she already measures:

    what came       what an act came to in all (CameOf.reward): how far it got, and what it was worth to her where
                    that was read off her (core/affect/what_an_act_was_worth.py)
    what she        for an act of her own time, what her chooser expected of it when she chose it; for a hobby, what
    expected        sessions of it had come to (skills/hobbies.py)
    the surprise    what came less what she expected, in [-1, 1]

The surprise reaches her affect engine (core/affect/damasio_v2.py) as the valence of an observed event, and its size
as the arousal. There, a surprise above nothing raises her joy and one below raises her sadness, and both fall back
to rest over time. Her joy is then a sum of recent surprises, the latest counting most: the form of the models above,
with her engine's own rate of return to rest as the forgetting.

What it changes: her joy and sadness, and whatever reads her affect, such as how hopeful or afraid she is before a turn
(core/affect/appraisal.py) and the valence what an act was worth is read beside. In the hobbies it is also which one
she goes back to: a hobby's pull is what its sessions have come to.

What it does not change, measured on her 308 acts of her own time up to 7 December 2026. A trace of recent surprises did
not predict the next one: the correlation of one with the next was 0.001, and the trace that fitted the first half
best gave a held-out squared error of 0.1351 against 0.1345 for none. Learning progress in a sort of act, the fall in
its errors that Oudeyer and Kaplan (Frontiers in Neurorobotics 1, 2007) and Schmidhuber (2010) take as the pleasure of
an activity, did not predict how the next act of that sort went either (0.1421 against 0.1426 at five acts a window,
worse at eight). So joy is not made to steer her chooser. Nor does it judge what she made: a hobby's poem counts as
made when it has words, and whether it is good is not measured here.
"""
from __future__ import annotations

import logging
import math
from typing import Any

logger = logging.getLogger("Aura.Joy")

__all__ = ["SOURCE", "feel", "surprise_of"]

#: The source her affect engine trusts this as, with the outcome and expectation it came from as its evidence.
SOURCE = "outcome_against_expectation"


def surprise_of(came: float, expected: float) -> float:
    """How much better than she expected something went, above 0, or worse, below: in [-1, 1]."""
    surprise = float(came) - float(expected)
    if not math.isfinite(surprise):
        raise ValueError("an outcome and an expectation must be numbers")
    return max(-1.0, min(1.0, surprise))


async def feel(event_id: str, of: str, came: float, expected: float) -> float | None:
    """Carry what an outcome came to against what she expected of it into her affect, once for each ``event_id``.

    Returns the surprise she felt, or None where there is no affect engine to feel it.
    """
    from core.container import ServiceContainer

    surprise = surprise_of(came, expected)
    affect: Any = ServiceContainer.get("affect_engine", default=None)
    react = getattr(affect, "react", None)
    if not callable(react):
        return None
    await react(
        SOURCE,
        {
            "event_id": event_id,
            "source": SOURCE,
            "intensity": 1.0,
            "evidence": {"of": str(of)[:160], "came": round(float(came), 4), "expected": round(float(expected), 4)},
            # Engagement is not measured by an outcome, so the outcome claims none.
            "appraisal": {"v": surprise, "a": abs(surprise), "e": 0.0},
        },
    )
    logger.debug("Felt %+.2f from %s (came %+.2f, expected %+.2f).", surprise, of[:80], came, expected)
    return surprise
