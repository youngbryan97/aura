"""What acts are worth, learned from what came of them: the learner under her choices (core/agency/what_she_does_next.py).

A linear model of what is known of an act before it is done, held as a distribution. How it learns turns on a few numbers: how
unsure it is at the start, how far one outcome is from what an act is worth, how much sorts of act have in common, how fast old
outcomes fade, and how far a draw may go from what is expected. Hers were set by hand, each with its reason beside it. Here they
are a ``Temper``, which something other than her can hold different values of (core/organism/her_kind.py).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

__all__ = ["HERS", "Temper", "WhatActsAreWorth"]


@dataclass(frozen=True, slots=True)
class Temper:
    """How a learner takes what comes of its acts."""

    #: How sure she is of an act's worth before any has been done: worth lies in [-1, 1], and this is the spread of a number
    #: that could be anywhere in it.
    unsure: float = 1.0 / 3.0
    #: How far one outcome is from what the act is worth, as far as is known beforehand.
    noise: float = 1.0 / 3.0
    #: How unsure she is at the start of what acts of every sort have in common, as a part of ``unsure``: a quarter of it, since
    #: what one sort of act comes to says less of another sort than of its own. LIVE 25 November 2026, held as unsure of both, one
    #: search that came to nothing took as much off every goal, request and telling as off looking things up, and she rested.
    shared: float = 0.25
    #: How much the outcomes before still count when a new one comes: the last two or three hundred acts are what is learned from.
    keeps: float = 0.995
    #: How far a draw goes from what is expected, in what is held unsure: at 1 an act is tried as often as it may be the best
    #: (Thompson 1933), at 0 the best expected is always taken.
    bold: float = 1.0

    def unsure_of(self, feature: str) -> float:
        """How unsure it is at the start of what a feature is worth: less of what every sort of act has."""
        of_its_own = feature.startswith("kind:") or "/" in feature or "<" in feature
        return self.unsure if of_its_own else self.unsure * self.shared


HERS = Temper()


class WhatActsAreWorth:
    """What has been learned of what the features of acts are worth."""

    def __init__(self, temper: Temper = HERS) -> None:
        self.temper = temper
        self._names: dict[str, int] = {}
        self._precision = np.zeros((0, 0))
        self._pulled = np.zeros(0)

    def _forget(self) -> None:
        self._names, self._precision, self._pulled = {}, np.zeros((0, 0)), np.zeros(0)

    def _vector(self, features: Mapping[str, float], *, grow: bool) -> np.ndarray:
        if grow:
            for name in features:
                if name not in self._names:
                    self._names[name] = len(self._names)
            n = len(self._names)
            if n > len(self._pulled):
                wider = self._at_the_start()
                wider[: len(self._pulled), : len(self._pulled)] = self._precision
                self._precision, self._pulled = wider, np.concatenate([self._pulled, np.zeros(n - len(self._pulled))])
        x = np.zeros(len(self._names))
        for name, value in features.items():
            at = self._names.get(name)
            if at is not None:
                x[at] = value
        return x

    def _at_the_start(self) -> np.ndarray:
        """How sure it is of each feature's worth before anything is done, as a precision."""
        return np.diag([1.0 / self.temper.unsure_of(name) for name in self._names])

    def _posterior(self) -> tuple[np.ndarray, np.ndarray]:
        spread = np.linalg.inv(self._precision) if len(self._pulled) else np.zeros((0, 0))
        return spread @ self._pulled, spread

    def _drawn(self, mean: np.ndarray, spread: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One draw of what features are worth, from what has been learned."""
        if not len(mean):
            return mean
        drawn = rng.multivariate_normal(mean, spread, method="cholesky")
        return drawn if self.temper.bold == 1.0 else mean + self.temper.bold * (drawn - mean)

    def _take_in(self, features: Mapping[str, float], reward: float, counts: float) -> None:
        """One outcome, into what acts are expected to be worth, as much as it counts. What was learned before counts for a
        little less, and never for less than was known at the start."""
        x, keeps, noise = self._vector(features, grow=True), self.temper.keeps, self.temper.noise
        self._precision = keeps * self._precision + (1.0 - keeps) * self._at_the_start() + counts * np.outer(x, x) / noise
        self._pulled = keeps * self._pulled + counts * x * reward / noise
