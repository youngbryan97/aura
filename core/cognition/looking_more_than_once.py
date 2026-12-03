"""How far past nothing a difference must stand, in standard errors, to be called better when the test is looked at
more than once.

A test looked at after 250 pairs, again after 500, and so on, has more than one chance to call a difference that is
not there. The bound here is the one at which a difference of nothing is called better at any look with no more than
the chance asked for, worked out for the looks the test will take. Pocock (1977) tabled it for looks evenly spaced;
the looks here may be spaced as the caller likes, and where several things are tested against one on the same pairs,
the caller divides the chance among them.

Under no difference the running sum of the pairs is a random walk: its value at each look is normal, and what it adds
between two looks is normal and independent of what came before. The chance of never crossing the bound is worked
out look by look on a grid of the sum's values (Armitage, McPherson and Rowe, 1969), with each step's spread put on
by a Fourier transform, and the bound is found by halving the interval it lies in.
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import numpy as np

__all__ = ["the_bound"]

#: Points of the grid over the running sum, from eight standard errors below nothing to eight above.
_POINTS = 8192
_REACH = 8.0


def _never_crossed(fractions: tuple[float, ...], bound: float) -> float:
    """The chance that a walk with no drift, read at ``fractions`` of its whole length, is never above ``bound``
    standard errors at any of them."""
    x = np.linspace(-_REACH, _REACH, _POINTS)
    step = float(x[1] - x[0])
    first = fractions[0]
    density = np.exp(-x ** 2 / (2.0 * first)) / np.sqrt(2.0 * np.pi * first)
    density[x > bound * np.sqrt(first)] = 0.0
    length = 1 << int(np.ceil(np.log2(3 * _POINTS)))
    for before, now in zip(fractions, fractions[1:], strict=False):
        spread = now - before
        offsets = (np.arange(length) - length // 2) * step
        kernel = np.exp(-offsets ** 2 / (2.0 * spread)) / np.sqrt(2.0 * np.pi * spread) * step
        spread_out = np.fft.irfft(np.fft.rfft(density, length) * np.fft.rfft(np.fft.ifftshift(kernel), length),
                                  length)[:_POINTS]
        density = np.clip(spread_out, 0.0, None)
        density[x > bound * np.sqrt(now)] = 0.0
    return float(density.sum() * step)


@cache
def _bound(fractions: tuple[float, ...], chance: float) -> float:
    low, high = 0.0, _REACH
    for _ in range(60):
        middle = (low + high) / 2.0
        if 1.0 - _never_crossed(fractions, middle) > chance:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def the_bound(looks: Sequence[int], chance: float) -> float:
    """The standard errors a difference must stand above nothing, at any of ``looks`` (the pairs counted at each), for
    a difference of nothing to be called better with no more than ``chance`` over the whole test."""
    if not looks or not 0.0 < chance < 1.0:
        raise ValueError("a bound needs at least one look and a chance between nothing and one")
    whole = float(looks[-1])
    return _bound(tuple(float(n) / whole for n in looks), float(chance))
