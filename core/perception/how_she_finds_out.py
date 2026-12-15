"""core/perception/how_she_finds_out.py — the loop, over the real inventory.

`expected_information_gain.py` computes what one observation is worth. It is
correct and it is a calculator: somebody has to hand it a hypothesis set, a
model of the instrument, and a cost, and then do something with the answer.
Nobody did. There is information-gain reasoning elsewhere, experiment
proposal and selection, active sensing loops, and cost machinery relating gain
to spend — and no single controller that goes

    uncertainty -> candidate observations -> P(o|h) -> EIG - C
        -> take the best one -> update the belief

over the things she can actually do. So she could seek information, and had no
general policy for deciding what to seek.

This is that controller, and the design constraint is that it must not know
what a screen is. A controller holding a list of sensors is a controller that
covers the sensors somebody thought of; the inventory is registered by the
subsystems that own each way of finding out, and the controller only knows
that a way has a cost, a reliability and something it can be asked.

Where the instrument model comes from
-------------------------------------
Writing down P(outcome | hypothesis) is most of the work, and inventing one is
worse than having none. So the model here has exactly one parameter — how
often this way of finding out has actually been right — and that parameter is
measured rather than declared. A way used forty times and right thirty-two of
them has a reliability with an interval around it; a way used never has a
uniform one, which is the honest statement that nothing is known about it.

That creates the usual cold start: a way with reliability one-half
discriminates nothing, has zero expected gain, is never taken, and never
learns. The fix is not a constant nudging it upward. It is to score on a
reliability DRAWN from the posterior rather than its mean — an untried way is
sometimes optimistic and gets its trial, a way that has failed forty times
almost never is, and neither behaviour is written down anywhere. The draw is
seeded, because a ranking that changes per process is a ranking that cannot be
debugged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import threading
import time
from contextlib import contextmanager
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.perception.expected_information_gain import (
    Observation,
    Recommendation,
    Score,
    choose,
)

logger = logging.getLogger("Aura.Perception.HowSheFindsOut")


def _checked_lock(name: str, *, reentrant: bool=False) -> Any:
    """The repo's instrumented lock, so lockdep can see this one too.

    A raw threading.Lock is invisible to the ABBA detector, and a detector
    that only sees some of the locks reports clean while the deadlock it
    exists to find is being assembled out of the others.
    """

    from core.runtime.lockdep import checked_lock

    return checked_lock(name, reentrant=reentrant)


__all__ = [
    "Finding",
    "WayOfFindingOut",
    "clear_the_inventory",
    "find_out",
    "how_it_went",
    "register_a_way",
    "the_inventory",
    "what_to_look_at",
]

#: Uniform. Nothing is known about a way nobody has used, and a prior that
#: says otherwise is a claim about an instrument nobody has held.
_PRIOR = (1.0, 1.0)


@dataclass
class WayOfFindingOut:
    """One thing she can do to find something out.

    ``take`` returns the outcome it observed, as one of ``outcomes``, or None
    when it could not be made. A way that cannot say what it saw is a way that
    saw nothing, and the belief is left alone.
    """

    name: str
    #: What this way is for. A subject it does not cover is not a candidate.
    about: tuple[str, ...]
    #: What it costs, in the same unit as the value of the question.
    cost: float
    #: What it can come back with. Two at minimum: a way with one outcome
    #: cannot discriminate anything.
    outcomes: tuple[str, ...]
    take: Callable[[str], str | None]
    description: str = ""
    #: Times it was right, and times it was wrong, counted from use.
    right: int = 0
    wrong: int = 0
    #: Times it could not be made at all. Kept apart from being wrong: a
    #: sensor that is not running is not an inaccurate sensor.
    unavailable: int = 0
    last_used: float = 0.0
    #: Translate a caller's hypothesis identity to the instrument's declared
    #: outcome. Exact identity works without an adapter.
    predicts_outcome: Callable[[str, str], str | None] | None = None

    @property
    def used(self) -> int:
        return self.right + self.wrong

    @property
    def reliability(self) -> float:
        """The posterior mean. What to report; not what to rank on."""
        a, b = _PRIOR
        mean = (a + self.right) / (a + b + self.used)
        # The Beta prior always leaves support for a wrong reading, even at the precision of the runtime float.
        return max(math.nextafter(0.0, 1.0), min(mean, math.nextafter(1.0, 0.0)))

    def drawn_reliability(self, draw: Callable[[float, float], float]) -> float:
        a, b = _PRIOR
        return draw(a + self.right, b + self.wrong)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "about": list(self.about),
            "cost": self.cost,
            "outcomes": list(self.outcomes),
            "used": self.used,
            "right": self.right,
            "unavailable": self.unavailable,
            "reliability": round(self.reliability, 4),
            "description": self.description,
        }


@dataclass(frozen=True)
class Finding:
    """What happened when she went and looked."""

    subject: str
    #: The way taken, or "" when nothing was worth taking.
    way: str = ""
    #: What it came back with.
    saw: str = ""
    #: The scores, best first, so a refusal can be read as well as a choice.
    considered: tuple[Score, ...] = ()
    before: Mapping[str, float] = field(default_factory=dict)
    after: Mapping[str, float] = field(default_factory=dict)
    because: str = ""
    # Costs are expressed in the same unit as the question's value.
    attempted: tuple[tuple[str, float, str], ...] = ()

    @property
    def looked(self) -> bool:
        return bool(self.way)

    @property
    def bits_gained(self) -> float:
        """Entropy that actually fell, which is not what was expected to."""
        from core.perception.expected_information_gain import entropy

        if not self.before or not self.after:
            return 0.0
        return entropy(self.before) - entropy(self.after)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "way": self.way,
            "saw": self.saw,
            "looked": self.looked,
            "bits_gained": round(self.bits_gained, 5),
            "considered": [one.to_dict() for one in self.considered],
            "because": self.because,
            "attempted": [{"way": way, "cost": cost, "status": status} for way, cost, status in self.attempted],
        }


_INVENTORY: dict[str, WayOfFindingOut] = {}
_LOCK = _checked_lock("how_she_finds_out", reentrant=True)


def register_a_way(way: WayOfFindingOut) -> WayOfFindingOut:
    """Declare something she can do to find out. Owned by its own subsystem.

    Registration rather than a list here, so the controller never has to know
    what a screen is, and so a new sense arrives by being declared rather than
    by an edit to this file.
    """

    if len(way.outcomes) < 2:
        raise ValueError(
            f"{way.name} has {len(way.outcomes)} outcome(s); a way of finding "
            "out that can only come back one way discriminates nothing"
        )
    if len(set(way.outcomes)) != len(way.outcomes):
        raise ValueError("an instrument needs distinct outcome identities")
    with _LOCK:
        held = _INVENTORY.get(way.name)
        if held is not None:
            # Re-registration keeps what was learned. A boot that forgot the
            # track record would make every way look untried every morning.
            way.right, way.wrong = held.right, held.wrong
            way.unavailable = held.unavailable
            way.last_used = held.last_used
        _INVENTORY[way.name] = way
    return way


#: Whether the body has been asked what it can do, in this process. Emptying
#: the inventory counts as having asked: a caller that clears it is saying it
#: will supply the ways itself, and re-declaring underneath that would hand it
#: an inventory it did not ask for.
_THE_BODY_HAS_SPOKEN = False


def whatever_the_body_can_do() -> None:
    """Ask the senses to declare themselves, once per process.

    The controller ranks the ways she has. If nothing declared any, it ranks
    nothing, takes nothing, and reports "there was nothing worth looking at" —
    which is indistinguishable from a considered refusal and is what the live
    runtime did: ``declare_the_ways_she_has`` had no caller outside its own
    test, so every epistemic decision in production was made over an empty
    inventory.

    Called from the two readers rather than from a boot hook, because a boot
    hook is one path and these are every path.
    """

    global _THE_BODY_HAS_SPOKEN
    with _LOCK:
        if _THE_BODY_HAS_SPOKEN:
            return
        _THE_BODY_HAS_SPOKEN = True
    try:
        from core.perception.the_ways_she_has import declare_the_ways_she_has

        declare_the_ways_she_has()
    except Exception as exc:  # noqa: BLE001 - a sense that cannot declare is not fatal
        from core.runtime.errors import record_degradation

        record_degradation(
            "how_she_finds_out",
            exc,
            severity="warning",
            action="ranked only the ways that had already been declared",
        )


def the_inventory(about: str = "") -> tuple[WayOfFindingOut, ...]:
    """Every way she has of finding out, or every one that covers this."""

    whatever_the_body_can_do()
    with _LOCK:
        ways = tuple(_INVENTORY.values())
    if not about:
        return tuple(sorted(ways, key=lambda one: one.name))
    return tuple(
        sorted(
            (one for one in ways if not one.about or about in one.about),
            key=lambda one: one.name,
        )
    )


def clear_the_inventory() -> None:
    global _THE_BODY_HAS_SPOKEN
    with _LOCK:
        _INVENTORY.clear()
        _THE_BODY_HAS_SPOKEN = True


def _predicted_outcomes(
    way: WayOfFindingOut, subject: str, hypotheses: Sequence[str],
) -> dict[str, str]:
    """Bind each hypothesis to a predicted reading by identity or an owner callback."""
    predictions = {}
    for hypothesis in hypotheses:
        try:
            outcome = (way.predicts_outcome(subject, hypothesis)
                       if way.predicts_outcome is not None else hypothesis)
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Could not bind an observation outcome for %s: %s", way.name, type(exc).__name__)
            continue
        if outcome in way.outcomes:
            predictions[hypothesis] = outcome
    return predictions


def _instrument(way: WayOfFindingOut, predictions: Mapping[str, str], reliability: float) -> Observation:
    """P(outcome | hypothesis), using typed outcomes and measured reliability."""
    others = len(way.outcomes) - 1
    return Observation(
        name=way.name,
        likelihoods={outcome: {
            hypothesis: reliability if expected == outcome else (1.0 - reliability) / others
            for hypothesis, expected in predictions.items()
        } for outcome in way.outcomes},
        cost=way.cost,
        description=way.description,
    )


def _inquiry_candidates(
    beliefs: Mapping[str, float], about: str, value_per_bit: float,
    draw: Callable[[float, float], float] | None,
) -> tuple[tuple[Score, ...], dict[str, tuple[WayOfFindingOut, Observation]]]:
    ways = the_inventory(about)
    if not ways or len(beliefs) < 2:
        return (), {}
    sample = draw or random.Random(_seed_for(about, beliefs)).betavariate
    instruments = {}
    observations = []
    for way in ways:
        predictions = _predicted_outcomes(way, about, sorted(beliefs))
        instruments[way.name] = (way, _instrument(way, predictions, way.reliability))
        observations.append(_instrument(way, predictions, way.drawn_reliability(sample)))
    return choose(beliefs, observations, value_per_bit=value_per_bit), instruments


def what_to_look_at(
    beliefs: Mapping[str, float],
    *,
    about: str = "",
    value_per_bit: float = 1.0,
    draw: Callable[[float, float], float] | None = None,
) -> tuple[Score, ...]:
    """Rank the ways of finding out, best first. Empty when there are none."""
    ranked, _ = _inquiry_candidates(beliefs, about, value_per_bit, draw)
    return ranked


def _seed_for(about: str, beliefs: Mapping[str, float]) -> int:
    """The draw is random and it is not arbitrary.

    Seeded on the question, so asking the same question twice in one state
    ranks the same way twice. A ranking that changes per process is a ranking
    where one sample never settles whether a failure was yours.
    """

    encoded = json.dumps(
        [str(about), sorted(beliefs)], ensure_ascii=True, separators=(",", ":")
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def find_out(
    subject: str,
    beliefs: Mapping[str, float],
    *,
    value_per_bit: float = 1.0,
    draw: Callable[[float, float], float] | None = None,
) -> Finding:
    """The whole loop. Rank, take the best if it is worth it, update.

    Returns without looking when nothing discriminates, when the best costs
    more than the question is worth, or when there is nothing left to be
    unsure about — and says which, because "I did not look" and "there was
    nothing worth looking at" are different answers.
    """

    with _reported(subject) as spent:
        return _find_out(
            subject, beliefs, value_per_bit=value_per_bit, draw=draw, spent=spent
        )


@contextmanager
def _reported(subject: str) -> Iterator[dict[str, Any]]:
    """What this cost, told to the developmental record.

    Perception is one of the parts of her the developmental policy had no
    evidence about, so a slow or useless way of finding out could never be
    the thing it chose to fix.
    """

    try:
        from core.cognition.what_the_whole_organism_costs import while_doing
    # not a failure: the module is optional here, and its absence is the answer.
    except ImportError:
        yield {}
        return
    with while_doing("perception", f"finding out about {subject}") as said:
        yield said


def _find_out(
    subject: str,
    beliefs: Mapping[str, float],
    *,
    value_per_bit: float,
    draw: Callable[[float, float], float] | None,
    spent: dict[str, Any],
) -> Finding:
    ranked, instruments = _inquiry_candidates(beliefs, subject, value_per_bit, draw)
    if not ranked:
        return Finding(
            subject=subject,
            before=dict(beliefs),
            after=dict(beliefs),
            because=(
                "nothing registered can find this out"
                if len(beliefs) >= 2
                else "fewer than two hypotheses; there is nothing to tell apart"
            ),
        )
    from core.perception.expected_information_gain import posterior

    admitted = tuple(score for score in ranked if score.take)
    if not admitted:
        return Finding(subject, considered=ranked, before=dict(beliefs), after=dict(beliefs), because=ranked[0].because)

    # Even a perfect reading can yield at most the current entropy.
    remaining = ranked[0].prior_bits * value_per_bit
    attempted = []
    last_way, last_saw, reason = "", "", "No further informative observation fits the remaining budget."
    for candidate in admitted:
        way, instrument = instruments[candidate.observation]
        with _LOCK:
            registered = _INVENTORY.get(candidate.observation) is way
        if not registered:
            attempted.append((candidate.observation, 0.0, "registration_changed"))
            continue
        if candidate.cost > remaining:
            attempted.append((way.name, 0.0, "outside_remaining_budget"))
            reason = "No further informative observation fits the remaining budget."
            continue
        remaining -= candidate.cost
        saw, status, reason = _take_observation(way, subject)
        attempted.append((way.name, candidate.cost, status))
        if status == "unavailable":
            continue
        last_way, last_saw = way.name, saw or ""
        if saw is None:
            continue
        try:
            updated = posterior(beliefs, instrument.likelihoods[saw], exact=True)
        except ValueError:
            attempted[-1] = (way.name, candidate.cost, "model_mismatch")
            reason = f"{way.name} returned a reading its model could not account for."
            continue
        spent["admitted"] = f"{way.name} said {saw}"
        return Finding(subject, way.name, saw, ranked, dict(beliefs), updated, candidate.because, tuple(attempted))
    return Finding(subject, last_way, last_saw, ranked, dict(beliefs), dict(beliefs), reason, tuple(attempted))


def _take_observation(way: WayOfFindingOut, subject: str) -> tuple[str | None, str, str]:
    """Distinguish a working instrument from something it could not read."""
    try:
        saw = way.take(subject)
    except (AttributeError, RuntimeError, TypeError, ValueError, OSError) as exc:
        logger.info("%s could not be taken: %s", way.name, type(exc).__name__)
        with _LOCK:
            way.unavailable += 1
        return None, "unavailable", f"{way.name} was unavailable."
    with _LOCK:
        way.last_used = time.time()
        if saw is None or saw not in way.outcomes:
            way.unavailable += 1
            return None, "no_declared_outcome", f"{way.name} did not return a declared observation."
    return saw, "observed", ""


def how_it_went(name: str, *, right: bool) -> WayOfFindingOut | None:
    """Record whether a way of finding out was actually right.

    The one number the instrument model has, and the only place it comes
    from. Called when the question later settles, not when the observation is
    made: an observation is not right because it was taken.
    """

    with _LOCK:
        way = _INVENTORY.get(str(name))
        if way is None:
            return None
        if right:
            way.right += 1
        else:
            way.wrong += 1
        return way


def snapshot() -> dict[str, Any]:
    """What she can find out, and how well each way has worked."""

    ways = the_inventory()
    return {
        "ways": len(ways),
        "measured": sum(1 for one in ways if one.used),
        "subjects": sorted({one for way in ways for one in way.about}),
        "inventory": [one.to_dict() for one in ways],
    }
