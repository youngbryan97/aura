"""What meeting a kind does, by what she is when she meets it: a thing worth meeting in one state of hers and costly in
another.

A crystal the colour of the top of her tower adds to it; one of another colour blows it apart. A ghost is to be kept
clear of, until she has eaten the thing that turns the tables, and then it is worth chasing. Learned as one stance a
kind, such a thing is a mess of gains and losses that settles nowhere. A person sees what was different the times it
went well, and keeps to that.

So each meeting is kept with what she was at that moment, in two plain terms that hold in any game:

- whether the thing looked like her: its colour close to the colour of her own thing or of what goes with her (the
  crystals already stacked on her base, what she carries);
- which kinds of thing she had met in the few seconds before.

Where one such term splits a kind's meetings cleanly, gains on one side and losses on the other, the kind is met or
kept clear of by that term as it stands now. Where none does, the kind is left to its one stance, as before
(core/agency/what_meeting_things_does.py). Nothing here knows a colour, a game or a power.

A meeting is also kept with how it came (core/agency/how_a_meeting_comes.py): from above it or beside it, ahead of its
going or behind it, and which of the two closed the gap. Those terms hold of a meeting, not of her, so nothing holds
them now. Where one of them splits a kind, the kind is kept clear of until a meeting she imagines says how it would
come (``stance_of_a_meeting``): a thing that is beaten from above and costs from the side is not walked up to.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

__all__ = ["MeetingByWhatSheIs", "what_she_is"]

#: How near, on its most different channel, a thing's colour must be to one of hers to look like her.
LIKE_HER = 48

#: How long after meeting a kind it still counts as met lately, in seconds.
LATELY_S = 8.0

#: The fewest meetings on each side of a term for it to say anything, and the most of the other outcome either side
#: may hold, as a share of it.
LEAST_EACH_SIDE = 2
STRAY_SHARE = 0.2

#: Where more strays than that are held, a term still splits a kind where each side goes its own way by more than
#: half and a split as wide comes by chance less often than this: Fisher's exact test, at the level conventional for
#: one, shared among the terms tried for the kind (Bonferroni's correction), as one of many terms splits by chance
#: more often than one alone. A gain counted to the wrong meeting, as a score that changed while two things were met,
#: is such a stray.
BY_CHANCE = 0.05

GOOD, BAD = "meet", "avoid"


def _like(a: Sequence[int], b: Sequence[int]) -> bool:
    return max(abs(int(x) - int(y)) for x, y in zip(a, b, strict=False)) <= LIKE_HER


def what_she_is(colour: Sequence[int], her_colours: Iterable[Sequence[int]], met_lately: Iterable[int]) -> frozenset[str]:
    """The terms that hold of her for a thing of ``colour``: "like her", and "after <kind>" for each kind met lately."""
    terms = {f"after {kind}" for kind in met_lately}
    if any(_like(colour, hers) for hers in her_colours):
        terms.add("like her")
    return frozenset(terms)


@dataclass
class MeetingByWhatSheIs:
    """For each kind, its meetings: the terms that held of her, and whether it went better or worse."""

    meetings: dict[int, list[tuple[frozenset[str], float]]] = field(default_factory=lambda: defaultdict(list))
    #: The kinds she met, and when, for "after <kind>".
    lately: deque = field(default_factory=lambda: deque(maxlen=40))
    #: The kinds that look like a kind, whose meetings are counted with its own: a thing seen facing the other way,
    #: or cut off at the edge of the picture, is given a kind of its own by the picture and is met as the same thing.
    alike: Callable[[int], Iterable[int]] | None = field(default=None, repr=False, compare=False)
    #: Each kind's split as last found, until the next meeting is settled.
    _found: dict = field(default_factory=dict, repr=False, compare=False)

    def met(self, kind: int, at: float) -> None:
        """She met a thing of ``kind`` at ``at``."""
        self.lately.append((at, kind))

    def met_lately(self, at: float, besides: int | None = None) -> set[int]:
        return {kind for when, kind in self.lately if 0.0 < at - when <= LATELY_S and kind != besides}

    def settled(self, kind: int, terms: frozenset[str], better: float) -> None:
        """A meeting of ``kind`` came to ``better`` (above nought a gain, below a loss), with ``terms`` holding of her."""
        if better == 0:
            return
        kept = self.meetings[kind]
        kept.append((terms, better))
        del kept[:-60]
        # A kind's split counts the meetings of kinds like it, so any meeting settled can change any kind's.
        self._found.clear()

    def split(self, kind: int) -> tuple[str, bool] | None:
        """The term that splits ``kind``'s meetings, and whether gains go with it; None where none does. Where several
        do, the one the most meetings agree with."""
        if kind not in self._found:
            self._found[kind] = self._split(kind)
        return self._found[kind]

    def _split(self, kind: int) -> tuple[str, bool] | None:
        kept = list(self.meetings.get(kind) or [])
        for other in (self.alike(kind) if self.alike is not None else ()):
            if other != kind:
                kept.extend(self.meetings.get(other) or [])
        if len(kept) < 2 * LEAST_EACH_SIDE:
            return None
        found = []
        tried = sorted({t for terms, _ in kept for t in terms})
        for term in tried:
            with_it = [better for terms, better in kept if term in terms]
            without = [better for terms, better in kept if term not in terms]
            way = _splits(with_it, without, BY_CHANCE / len(tried))
            if way is None:
                continue
            agree = (sum(1 for better in with_it if (better > 0) == way)
                     + sum(1 for better in without if (better > 0) != way))
            # Of splits as good, one that says when meeting it pays before one that says when it does not: the
            # narrower claim to go and meet a thing.
            found.append((-agree, not way, term, way))
        if not found:
            return None
        _against, _narrower, term, way = min(found)
        return term, way

    def stance(self, kind: int, terms_now: frozenset[str]) -> str | None:
        """Meet or keep clear of ``kind``, by the term that splits its meetings, as that term holds of her now; None
        where no term splits them. A term of how a meeting comes holds of no moment but a meeting's: where one splits
        the kind and ``terms_now`` says nothing of how she would meet it, it is kept clear of."""
        from core.agency.how_a_meeting_comes import HOW_MET

        found = self.split(kind)
        if found is None:
            return None
        term, good_with = found
        if term in HOW_MET and not (terms_now & HOW_MET):
            return BAD
        return GOOD if (term in terms_now) == good_with else BAD

    def split_by_how_met(self, kind: int) -> bool:
        """Whether ``kind``'s meetings are split by how they came."""
        from core.agency.how_a_meeting_comes import HOW_MET

        found = self.split(kind)
        return found is not None and found[0] in HOW_MET


def _splits(with_it: list[float], without: list[float], by_chance: float = BY_CHANCE) -> bool | None:
    """Whether a term splits meetings into gains on one side and losses on the other: True where gains go with it,
    False where losses do; None where it does not split them."""
    if len(with_it) < LEAST_EACH_SIDE or len(without) < LEAST_EACH_SIDE:
        return None

    def mostly(values: list[float], gains: bool) -> bool:
        same = sum(1 for v in values if (v > 0) == gains)
        return same >= LEAST_EACH_SIDE and len(values) - same <= STRAY_SHARE * len(values)

    if mostly(with_it, True) and mostly(without, False):
        return True
    if mostly(with_it, False) and mostly(without, True):
        return False
    gains_with, gains_without = sum(1 for v in with_it if v > 0), sum(1 for v in without if v > 0)
    with_gains = 2 * gains_with > len(with_it) and 2 * gains_without < len(without)
    with_losses = 2 * gains_with < len(with_it) and 2 * gains_without > len(without)
    if not (with_gains or with_losses):
        return None
    if _as_wide_by_chance(gains_with, len(with_it), gains_without, len(without), with_gains) >= by_chance:
        return None
    return with_gains


def _as_wide_by_chance(gains_with: int, with_it: int, gains_without: int, without: int, more_with: bool) -> float:
    """How often gains would fall between the two sides as unevenly as they did, or more so, were the term to say
    nothing of them: the one-sided tail of Fisher's exact test, from the counts as they are."""
    gains, total = gains_with + gains_without, with_it + without
    ways = math.comb(total, gains)
    least, most = max(0, gains - without), min(gains, with_it)
    tail = range(gains_with, most + 1) if more_with else range(least, gains_with + 1)
    return sum(math.comb(with_it, k) * math.comb(without, gains - k) for k in tail) / ways
