"""Joy: what she feels when something of hers goes better than she had come to expect, and the disappointment when it
goes worse; frustration, when what she expected to be good did not come; and boredom, when resting gives up what trying
something might have come to.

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

Frustration. Amsel (Psychological Bulletin, 1958; Frustration Theory, 1992) named frustrative nonreward: an aversive
state that comes when a reward that was expected does not, and only where it was expected. So it is the part of a
disappointment where something good was expected: an outcome below what she expected, where she expected it to be worth
something. It reaches her affect as its own kind of event, and her engine raises her frustration by it the way it does
for an error. Of the 164 acts with an outcome on her record on 8 December 2026, 51 were expected to be worth something
and 32 of those came to less, by 0.25 on average. Her Will refused 13 acts, 2 of which were expected to be worth
something. Until then her frustration moved only on errors of her runtime.

Boredom. Eastwood, Frischen, Fenske and Smilek (Perspectives on Psychological Science 7, 2012) define it as wanting to
engage and being unable to. Kurzban, Duckworth, Kable and Myers (Behavioral and Brain Sciences 36, 2013) take the
feeling of effort, and boredom with it, to be how the cost of not doing something better is felt. Agrawal, Mattar,
Cohen and Daw (Psychological Review 129, 2022) make it exact: boredom tracks the value of exploring, what trying
something could come to that staying put gives up. Her chooser holds that when she rests: of the acts she could have
done, what each is expected to be worth and how unsure that is. What resting gives up is the most any of them is
expected to come to above nothing, E[max(0, X)] for X ~ N(expected, unsure^2), the expected improvement of Jones, Schonlau
and Welch (1998). That is felt as boredom, and as nothing else. Until 8 December 2026 her boredom rose by the minute
whenever nobody had spoken to her for five minutes, whatever she was doing.

What boredom does not do: on her 164 acts with an outcome, the value of exploring when she chose did not tell whether the
act would come to more than she expected (correlation -0.08 with the surprise, permutation p 0.28, and of opposite sign in
the two halves of the record). Her chooser already tries what she is unsure of because she is unsure of it, which is the
work boredom does in people, so boredom tells her how resting stands; it is not made to steer her.
"""
from __future__ import annotations

import logging
import math
from typing import Any

logger = logging.getLogger("Aura.Joy")

__all__ = ["EXPLORING_GIVEN_UP", "SOURCE", "WITHHELD", "feel", "feel_resting", "surprise_of", "withheld_of", "worth_trying"]

#: The source her affect engine trusts this as, with the outcome and expectation it came from as its evidence.
SOURCE = "outcome_against_expectation"
#: The kind of event an outcome is where something good was expected and did not come: frustrative nonreward.
WITHHELD = "expected_reward_withheld"
#: The kind of event resting is, felt as what trying something could have come to.
EXPLORING_GIVEN_UP = "exploring_given_up"


def surprise_of(came: float, expected: float) -> float:
    """How much better than she expected something went, above 0, or worse, below: in [-1, 1]."""
    surprise = float(came) - float(expected)
    if not math.isfinite(surprise):
        raise ValueError("an outcome and an expectation must be numbers")
    return max(-1.0, min(1.0, surprise))


def withheld_of(came: float, expected: float) -> float:
    """How much of something good she expected did not come: above nothing only where she expected it to be worth something
    and it came to less."""
    if float(expected) <= 0.0:
        return 0.0
    # What came below nothing is a loss besides: only the good that was expected can be withheld.
    return max(0.0, min(float(expected), float(expected) - float(came), 1.0))


def worth_trying(expected: float, unsure: float) -> float:
    """What trying an act is expected to come to above resting, which comes to nothing: E[max(0, X)] for X ~ N(expected,
    unsure^2). Where nothing is unsure it is the expected worth itself, or nothing."""
    mean, spread = float(expected), max(0.0, float(unsure))
    if not (math.isfinite(mean) and math.isfinite(spread)):
        raise ValueError("an expectation and how unsure it is must be numbers")
    if spread == 0.0:
        return max(0.0, mean)
    z = mean / spread
    return spread * math.exp(-z * z / 2.0) / math.sqrt(2.0 * math.pi) + mean * 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _react_of() -> Any:
    from core.container import ServiceContainer

    affect: Any = ServiceContainer.get("affect_engine", default=None)
    react = getattr(affect, "react", None)
    return react if callable(react) else None


async def feel(event_id: str, of: str, came: float, expected: float) -> float | None:
    """Carry what an outcome came to against what she expected of it into her affect, once for each ``event_id``: as
    frustration besides where something good was expected and did not come.

    Returns the surprise she felt, or None where there is no affect engine to feel it.
    """
    surprise = surprise_of(came, expected)
    react = _react_of()
    if react is None:
        return None
    await react(
        WITHHELD if withheld_of(came, expected) > 0.0 else SOURCE,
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


async def feel_resting(event_id: str, could_have: list[tuple[float, float]]) -> float | None:
    """Carry what resting gives up into her affect as boredom, once for each ``event_id``: of the acts she could have done,
    each as what it was expected to be worth and how unsure that was, the most trying one is expected to come to above
    resting. Returns what was given up, or None where there was nothing to try or no affect engine to feel it."""
    given_up = max((worth_trying(mean, spread) for mean, spread in could_have), default=None)
    react = _react_of()
    if given_up is None or react is None:
        return None
    given_up = min(1.0, given_up)
    await react(
        EXPLORING_GIVEN_UP,
        {
            "event_id": event_id,
            "source": SOURCE,
            "intensity": 1.0,
            "evidence": {"could_have": len(could_have), "given_up": round(given_up, 4)},
            # Resting is quiet: what it gives up is a cost, with nothing to rouse her.
            "appraisal": {"v": -given_up, "a": 0.0, "e": 0.0},
        },
    )
    logger.debug("Resting gives up %.2f of what trying something could come to.", given_up)
    return given_up
