"""Where practice pays: time to practise spent on the kinds of practice that have lately changed what she will do,
without leaving the others untried.

A learner with several ways to practise (rehearsing, preparing, going over what went wrong, working a small case out
to the end) and a little time between turns does best to spend it where practice has been changing something, the way
a player drills the part of their game that is moving. A round pays the chance that what she does next goes otherwise
for it, and better by its own test: one where a round kept a new way of judging, the chance of meeting what it worked
out where it worked something out ahead, nothing where it ran and changed nothing.

A round may only gather for a test that comes later, by itself or by a round of another kind. What it paid is not
known until then. It is counted as tried, and as paying what rounds of its kind have paid so far, until the test is
decided (``turned_out``); then every round that gathered for it is paid what it came to. Paid for having gathered, a
kind that gathers for what is never kept would be chosen before the rest for ever. LIVE, 9 to 12 December 2026: of 270
rounds between games, 112 worked out ahead situations that one game in fifty or fewer would reach, 106 looked again at
positions for a judgement that was not kept once, and 16 learned from the judges her record shows to be better than
hers; the test of what they had taught her stood at 65 openings after two days, of the 60 to 480 it takes to decide.

The kind tried next is drawn by how likely each is to be the one that pays most for its time (Thompson 1933): for
each kind a share of rounds that pay is drawn from those its record leaves open (a beta distribution of the rounds that
paid and those that did not), and divided by how long a round of it takes, since time spent on one kind is time not
spent on another. A kind that has paid nothing is tried less and less often, and one hardly tried is tried on a fair
chance that it pays. A kind never tried comes first. Later rounds count for more than old ones (each round's record
fades by FADES), because what pays changes as she learns.

The rule before this one took the kind with the highest bound on its share (UCB1), whose margin takes no account of how
little a share near nought can vary. SIMULATED 12 December 2026, hundreds of rounds of four kinds as long as hers, one
paying at the end of every twelve of its rounds three times in five. Paid for gathering and ranked by that rule, it was
given 0.07 of the time. Paid for what came of it and ranked by a bound that does take account of it (Garivier and Cappe
2011), it was given 0.18 of the first 40 rounds and 0.52 of the first 400; drawn as here, 0.50 of the first 40 and 0.84
of the last 400.

Nothing here knows what is practised: a kind is a name.
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["FADES", "WherePracticePays"]

#: How much of a kind's record each later round of any kind leaves. In the same simulation the kind that paid was given
#: 0.71, 0.83 and 0.90 of the last 400 rounds' time at 0.98, 0.99 and 0.995, and where it had stopped paying 0.33, 0.28
#: and 0.20: the slower the fading, the longer too before a kind that begins to pay is found.
FADES = 0.99
#: The least a round is counted as taking, in seconds.
LEAST_SECONDS = 1.0


@dataclass
class WherePracticePays:
    """For each kind of practice, its rounds whose worth is known, what they paid, and the rounds whose worth waits on
    a test not yet decided, each fading as rounds go by."""

    tried: dict[str, float] = field(default_factory=dict)
    paid: dict[str, float] = field(default_factory=dict)
    waiting: dict[str, float] = field(default_factory=dict)
    #: Seconds its rounds took, fading as its rounds do: a round's length is the record's seconds over its rounds.
    seconds: dict[str, float] = field(default_factory=dict)

    def _rounds(self, kind: str) -> float:
        return self.tried.get(kind, 0.0) + self.waiting.get(kind, 0.0)

    def ranked(self, kinds: Sequence[str]) -> list[str]:
        """``kinds`` in the order to try them now: those never tried first, in the order given, then by a share of
        rounds paying drawn for each from what its record leaves open, over how long a round of it takes. The draw is
        made from the record itself: the same record gives the same order, and each round changes it."""
        drawn = random.Random(json.dumps(self.as_memory(), sort_keys=True))

        def promise(kind: str) -> float:
            rounds = self._rounds(kind)
            if rounds < 1e-9:
                return math.inf
            paid, tried = self.paid.get(kind, 0.0), self.tried.get(kind, 0.0)
            # What waits is counted as paying what its kind has paid, read as if once more each way had been seen.
            paying = paid + self.waiting.get(kind, 0.0) * (paid + 1.0) / (tried + 2.0)
            # A round is counted as taking a second at least: shorter, how long it took says nothing of what it costs.
            length = max(LEAST_SECONDS, self.seconds.get(kind, 0.0) / rounds)
            return drawn.betavariate(1.0 + paying, 1.0 + max(0.0, rounds - paying)) / length

        promised = {kind: promise(kind) for kind in kinds}
        order = {kind: i for i, kind in enumerate(kinds)}
        return sorted(kinds, key=lambda kind: (-promised[kind], order[kind]))

    def came_to(self, kind: str, paid: float | None, seconds: float = 0.0) -> None:
        """A round of ``kind`` that had something to do, how long it took, and what it paid: the chance that what she
        does next goes otherwise for it, and better by its own test; None where that waits on a test not yet
        decided."""
        for held in (self.tried, self.paid, self.waiting, self.seconds):
            for name in held:
                held[name] *= FADES
        if paid is None:
            self.waiting[kind] = self.waiting.get(kind, 0.0) + 1.0
        else:
            self.tried[kind] = self.tried.get(kind, 0.0) + 1.0
            self.paid[kind] = self.paid.get(kind, 0.0) + min(1.0, max(0.0, float(paid)))
        self.seconds[kind] = self.seconds.get(kind, 0.0) + max(0.0, float(seconds))

    def turned_out(self, kind: str, paid: float) -> None:
        """The test the waiting rounds of ``kind`` gathered for is decided, and paid this."""
        waited = self.waiting.pop(kind, 0.0)
        if waited > 0.0:
            self.tried[kind] = self.tried.get(kind, 0.0) + waited
            self.paid[kind] = self.paid.get(kind, 0.0) + waited * min(1.0, max(0.0, float(paid)))

    def as_memory(self) -> dict[str, Any]:
        return {"tried": dict(self.tried), "paid": dict(self.paid), "waiting": dict(self.waiting),
                "seconds": dict(self.seconds)}

    @classmethod
    def from_memory(cls, held: Any) -> WherePracticePays:
        if not isinstance(held, dict):
            return cls()

        def numbers(name: str) -> dict[str, float]:
            return {str(kind): float(number) for kind, number in (held.get(name) or {}).items()}

        return cls(tried=numbers("tried"), paid=numbers("paid"), waiting=numbers("waiting"),
                   seconds=numbers("seconds"))
