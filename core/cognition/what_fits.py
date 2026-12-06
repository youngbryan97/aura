"""Whether something of hers fits what she is thinking about at all, by her encoder, whatever else there is.

A way of hers had counted as fitting where it stood 2.8 deviations above the others she had. Of as many ways as n, none
can stand more than the square root of n - 1 above them. So where she had eight or fewer, and she has few wherever what
she may do is limited, no way ever fitted however plainly one did, and adding ways that had nothing to do with it
changed which did.

Each way is held here beside how near everyday thoughts of no one kind come to it. A way that fits is nearer what she
is thinking about than everyday thoughts are to that way, by FITS deviations of them. That says nothing of her other
ways, so it is the same however many there are. The best that fits must also be AHEAD of the next: two that fit as well
as each other are left to the rest of her mind.

Measured 29 November 2026 with her encoder, on 64 invented concerns, 48 that some of her 119 ways are for and 16 that
none is, by the half of them it was not settled on. With one way that is for it among 4, 8, 20, 60 and 119, it was found
52%, 46%, 40%, 34% and 38% of the time, where standing out of the others found it 0%, 0%, 26%, 36% and 42%. Another was
taken for it 1%, 1%, 5%, 3% and 0% of the time, where that was 0%, 0%, 0%, 3% and 12%. With what it was for left out,
something was taken 7%, 10%, 15%, 19% and 21% of the time, where that was 0%, 0%, 1%, 11% and 21%. With nothing that
could be meant, neither took anything. Each half has 24 that something is for, so each of those is four in a hundred.
On the other half, standing out of the others took something for what none was for 25% of the time among 119.

Those are with FITS at 4.2 and AHEAD at 1.0. On 30 November 2026 her model stopped having a say in what she turns to,
so what is taken where nothing fits is all her own. Of her 119 ways, they were settled again on the first half alone, as
the highest that found as many there (6 of 24) and took nothing wrong. On the other half the one that was for it was
found 8 of 24 times, where it had been 9. Another was taken for it 0 times, as before. With what it was for left out,
something was taken once in 24, where that had been 5. For what would reach beyond her own, it must be SURELY_AHEAD.
There nothing wrong was taken in either half, in 112 chances of it, and 11 of 48 were found. That bar was settled on
both halves, so nothing is left to say how often it would be wrong on others.

How far ahead mattered more than being like it: counting ways nearer each other than what she is thinking of is to
either as one found a few more and took more that were wrong, and so did holding it to a share of what it could stand
out of the others.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

__all__ = ["AHEAD", "EVERYDAY", "FITS", "SURELY_AHEAD", "how_each_fits", "how_parts_fit", "what_fits"]

#: How far above how near everyday thoughts are to it something must be to fit, in their deviations; and how far the best
#: must be ahead of the next. Both were settled on half of the concerns, and measured on the other.
FITS, AHEAD = 5.0, 1.5
#: How far ahead it must be for what would reach beyond her own.
SURELY_AHEAD = 2.0

#: Everyday thoughts, of no one kind and for none of her ways. What is said of them does not matter, and how near they
#: are to each way does: it is how near a thought that has nothing to do with it comes.
EVERYDAY: tuple[str, ...] = (
    "the kettle has just boiled", "a letter came this morning", "the train leaves from the far platform",
    "they painted the fence green", "somebody left the light on", "the dog needs a walk", "it snowed all night",
    "the shop shuts at six", "he forgot his umbrella", "the old radio still works", "they argued about the map",
    "the bread is nearly ready", "a friend is moving house", "the river is high this week", "she lost her keys again",
    "the choir sings on Thursdays", "his tooth hurts", "the garden needs weeding", "they are saving for a trip",
    "the film was too long", "the neighbour plays the cello", "a window is stuck", "the children built a den",
    "the price of eggs went up", "he is learning to swim", "the clock on the wall has stopped",
    "they planted an apple tree", "the concert was cancelled", "her coat is missing a button",
    "the road to the farm is muddy", "an owl lives in the barn", "the team lost in the last minute",
    "his shoes are worn through", "the lake froze over", "they moved the chairs outside", "the post office was busy",
    "she is writing to her cousin", "the paint has not dried", "the tea went cold", "a storm is on its way",
    "the bakery has a new sign", "they found a box of old photographs", "the stairs creak at night",
    "his brother works nights", "the kite got caught in a tree", "the heating is on too high",
    "the museum is free on Sundays", "they missed the last ferry", "her plants are doing well", "the moon is very bright",
)


def how_each_fits(what: str, purposes: Mapping[str, str]) -> dict[str, float]:
    """How much nearer ``what`` is to what each of ``purposes`` is for than everyday thoughts are, in deviations of them;
    {} where her encoder is not there to say. What she is thinking about and each purpose is read once, and kept by what
    holds her encoder."""
    return how_parts_fit((what,), purposes).get(what, {})


def how_parts_fit(parts: Iterable[str], purposes: Mapping[str, str]) -> dict[str, dict[str, float]]:
    """Read all distinct parts against one observation of the same purposes."""
    from core.cognition.evidence_relevance import vectors_if_ready

    observed = list(dict.fromkeys(part for part in parts if part.strip()))
    names = list(purposes)
    if not observed or not names:
        return {}
    count = len(observed)
    boundary = count + len(EVERYDAY)
    vectors = vectors_if_ready([*observed, *EVERYDAY, *(purposes[name] for name in names)])
    if len(vectors) != boundary + len(names):
        return {}
    matrix = np.asarray(vectors, dtype=np.float64)
    if not np.isfinite(matrix).all():
        return {}
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    near = matrix[boundary:] @ matrix[:boundary].T
    everyday = near[:, count:]
    spread = everyday.std(axis=1)
    average = everyday.mean(axis=1)
    admitted = [(at, name) for at, name in enumerate(names) if spread[at] > 1e-9]
    return {
        part: {name: float((near[at, index] - average[at]) / spread[at]) for at, name in admitted}
        for index, part in enumerate(observed)
    }


def what_fits(what: str, purposes: Mapping[str, str], *, ahead: float = AHEAD) -> tuple[str, float] | None:
    """The one of ``purposes`` that fits ``what``, and by how much; None where none does, or the best is not ``ahead`` of
    the next."""
    fits = sorted(how_each_fits(what, purposes).items(), key=lambda one: -one[1])
    if not fits or fits[0][1] < FITS or (len(fits) > 1 and fits[0][1] - fits[1][1] < ahead):
        return None
    return fits[0]
