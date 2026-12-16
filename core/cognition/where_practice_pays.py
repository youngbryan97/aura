"""Where practice pays: time to practise spent on the kinds of practice that have lately changed what she will do,
without leaving the others untried.

A learner with several ways to practise (rehearsing, preparing, going over what went wrong, working a small case out
to the end) and a little time between turns does best to spend it where practice has been changing something, the way
a player drills the part of their game that is moving. A round pays the chance that what she does next goes otherwise
for it, and better by its own test: one where a round kept a new way of judging, which bears on all she does; where it
worked something out ahead, the chance that what she does next is in what it worked out; nothing where it ran and
changed nothing. Every kind is to be paid by the same measure, the next thing she does: paid by whether a whole game
would meet it, one answer worked out ahead counts as much as a new way of judging.

A round may only gather for a test that comes later, by itself or by a round of another kind. What it paid is not
known until then, and it says nothing of its kind until the test is decided (``turned_out``); then every round that
gathered for it is paid what it came to. Paid for having gathered, a kind that gathers for what is never kept would be
chosen before the rest for ever. LIVE, 9 to 12 December 2026: of 270 rounds between games, 112 worked out ahead
situations that one game in fifty or fewer would reach, 106 looked again at positions for a judgement that was not kept
once, and 16 learned from the judges her record shows to be better than hers; the test of what they had taught her
stood at 65 openings after two days, of the 60 to 480 it takes to decide.

The kind tried next is drawn by how likely each is to be the one that pays most for its time (Thompson 1933): for
each kind a rate of pay, so much a second, is drawn from those its record leaves open (a gamma distribution of what it
has paid and the time that took). A kind that has paid nothing is tried less and less often. One whose worth is not
known is taken to pay as much a second as any other, as if once in the time a round of any kind takes; a kind never
tried comes first. Later rounds count for more than old ones (each round's record fades by FADES), because what pays
changes as she learns.

Pay is reckoned by the second from the start because rounds differ in length. Until 12 December 2026 a share of
*rounds* that pay was drawn, then divided by how long a round takes, so a kind not yet known to pay was taken to be
worth less the longer its rounds. LIVE that morning a round of lessons took 620 s and a round of looking again 130 s,
neither yet decided by its test: lessons would have been drawn once in 500 rounds, looking again three times in four.

SIMULATED 12 December 2026 with rounds as long as hers that morning, one kind paying at the end of every twelve of its
600 s rounds, three times in five. By the second, that kind was given 0.71 of the first 40 rounds' time and 0.83 of the
last 300 of 600; by the round, 0.28 and 0.82. Where it never paid, 0.36 and 0.32 of the last 300.

How much what she does has changed since she last played a whole game is kept beside: the sum of what the rounds since
paid, a round whose worth waits on a test being counted once the test is decided, for until then nothing it gathered
for is part of how she plays. It is the number of her turns in the next game expected to go otherwise than in the last,
and a whole game against the same player is worth playing again only once it is one or more: before that it plays the
same player as the last, and its result says nothing the last did not.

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
#: 0.83 and 0.90 of the last 300 rounds' time at 0.99 and 0.995, and where it never paid 0.36 and 0.28: the slower the
#: fading, the longer too before a kind that begins to pay is found.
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
    #: How many of her turns in a game are expected to go otherwise than in the last game she played, by the rounds
    #: of every kind since.
    since_a_game: float = 0.0

    def _rounds(self, kind: str) -> float:
        return self.tried.get(kind, 0.0) + self.waiting.get(kind, 0.0)

    def ranked(self, kinds: Sequence[str]) -> list[str]:
        """``kinds`` in the order to try them now: those never tried first, in the order given, then by a rate of pay
        drawn for each from what its record leaves open. The draw is made from the record itself: the same record
        gives the same order, and each round changes it."""
        drawn = random.Random(json.dumps(self.as_memory(), sort_keys=True))
        rounds = {kind: self._rounds(kind) for kind in self.seconds}
        # A round is counted as taking a second at least: shorter, how long it took says nothing of what it costs.
        a_round = max(LEAST_SECONDS, sum(self.seconds.values()) / max(1e-9, sum(rounds.values())))
        # Only the time of rounds whose worth is known says what a kind pays.
        known = {kind: self.seconds[kind] * self.tried.get(kind, 0.0) / rounds[kind]
                 for kind in self.seconds if rounds[kind] >= 1e-9}
        # What a kind is taken to pay before its worth is known: what her rounds of every kind have paid a second
        # together, once more in a round's time, held as firmly as one round of its own. Taken as once in a round's
        # time, a kind whose test had not yet decided was drawn before one that had paid. LIVE 16 December 2026 her
        # record had paid 5.8 for 11,600 known seconds, all of it to the rounds that learn from a judge better than
        # her; those were drawn first one time in a hundred, and a kind with 39 rounds waiting on a test, 5,500
        # seconds, more than one time in two.
        a_second = (1.0 + sum(self.paid.values())) / (a_round + sum(known.values()))

        def promise(kind: str) -> float:
            if rounds.get(kind, 0.0) < 1e-9:
                return math.inf
            return drawn.gammavariate(a_second * a_round + self.paid.get(kind, 0.0), 1.0 / (a_round + known[kind]))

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
            self.since_a_game += min(1.0, max(0.0, float(paid)))
        self.seconds[kind] = self.seconds.get(kind, 0.0) + max(0.0, float(seconds))

    def paying(self) -> float:
        """What her rounds whose worth is known have paid a round, of every kind together, the later counting more."""
        tried = sum(self.tried.values())
        return sum(self.paid.values()) / tried if tried > 1e-9 else 0.0

    def a_game_begun(self) -> None:
        """A whole game is begun: what has changed is what it plays, and what changes after it is counted afresh."""
        self.since_a_game = 0.0

    def turned_out(self, kind: str, paid: float) -> None:
        """The test the waiting rounds of ``kind`` gathered for is decided, and paid this."""
        waited = self.waiting.pop(kind, 0.0)
        if waited > 0.0:
            self.tried[kind] = self.tried.get(kind, 0.0) + waited
            self.paid[kind] = self.paid.get(kind, 0.0) + waited * min(1.0, max(0.0, float(paid)))
            self.since_a_game += waited * min(1.0, max(0.0, float(paid)))

    def forget(self, kinds: Sequence[str]) -> None:
        """What ``kinds`` have paid, and how long they took, as if none had been tried."""
        for held in (self.tried, self.paid, self.waiting, self.seconds):
            for kind in kinds:
                held.pop(kind, None)

    def as_memory(self) -> dict[str, Any]:
        return {"tried": dict(self.tried), "paid": dict(self.paid), "waiting": dict(self.waiting),
                "seconds": dict(self.seconds), "since a game": self.since_a_game}

    @classmethod
    def from_memory(cls, held: Any) -> WherePracticePays:
        if not isinstance(held, dict):
            return cls()

        def numbers(name: str) -> dict[str, float]:
            return {str(kind): float(number) for kind, number in (held.get(name) or {}).items()}

        return cls(tried=numbers("tried"), paid=numbers("paid"), waiting=numbers("waiting"),
                   seconds=numbers("seconds"), since_a_game=float(held.get("since a game") or 0.0))
