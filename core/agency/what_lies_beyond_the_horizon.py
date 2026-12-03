"""What lies beyond the horizon of her search: what a position comes to long after any line she looks at ends.

A search sees as far as it looks and judges where it stops. What changes little in a move and decides games long after
is outside every line it looks at, however deep: a piece that only goes forward and becomes another kind, with nothing
of the other side ahead of it to stop it; such a piece with no quiet move forward; pieces held by others of their side;
ground in the other side's half that one side reaches and the other does not; and what stands beside the piece that
must be kept safe. Her compiled search counts these for each side from the rules she has learned
(rust_extensions/aura_board_search/src/lib.rs, BEYOND); nothing here or there knows a game.

What each is worth cannot be taught by a longer look of hers, which has a horizon of its own. It is taught by how her
games ended: of each position she rehearsed, what her search scored it and what the game came to, and the worths fitted
are what the results show that her search's score did not. Her search's score is held fixed in the fit and only what
lies beyond is fitted, so the fit cannot take back what her other groups earned. It is tried only once it foretells
games held back from it better than her search's score alone, and kept, as every group is, only where it wins its
match (core/agency/what_a_kind_is_worth.py).
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field

import numpy as np

from core.agency.pieces_by_their_kind import Family
from core.utils.compressed_arrays import arrays_as_bytes

__all__ = ["BEYOND", "WhatGamesCameTo", "beyond_at"]

#: The quantities her compiled search counts, in its order.
BEYOND = ("how far an unopposed runner has come", "runners with no quiet move forward", "pieces held by their own",
          "ground held in the other half", "pieces beside the royal one")
#: The positions kept, the latest, in about thirty-two megabytes of her memory.
KEPT_IN_BYTES = 32 * 1024 * 1024
#: How far a fit is held back toward nothing, as rehearsal's are.
HELD_BACK = 1.0
#: One game in this many is held back from the fit, to judge what it foretells.
HELD_OUT_EVERY = 5


def beyond_at(family: Family) -> int:
    """Where what lies beyond the horizon begins in a position's features from her compiled search."""
    kinds = len(family.kinds)
    return 2 * kinds + 2 + kinds * family.rows * family.columns + kinds


def _logistic(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass
class WhatGamesCameTo:
    """Each position she rehearsed: what it was made of (its features, the first side's less the second's), what her
    search scored it for the first side, what the game came to for the first side, and which game it was, in the
    order the games went."""

    rows: list[np.ndarray] = field(default_factory=list)
    score: list[float] = field(default_factory=list)
    result: list[float] = field(default_factory=list)
    game: list[int] = field(default_factory=list)
    #: Where what lies beyond the horizon begins in a row.
    at: int = 0

    @property
    def beyond(self) -> list[np.ndarray]:
        return [row[self.at:self.at + len(BEYOND)].astype(np.float32) for row in self.rows]

    def add(self, played: dict, came_to: list[float], round_: int, at: int) -> None:
        """The positions of one round of her games, where her compiled search counted what lies beyond them."""
        samples = played.get("samples") or []
        scores = played.get("sample_scores") or []
        games = played.get("sample_games") or []
        if len(scores) != len(samples) or len(came_to) != len(samples):
            return
        if self.rows and samples and (self.at != at or len(self.rows[0]) != len(samples[0][0])):
            # Rows of another shape are of rules read another way: what they came to is not this game's.
            self.rows, self.score, self.result, self.game = [], [], [], []
        self.at = at
        for n, ((features, _result), score) in enumerate(zip(samples, scores, strict=True)):
            if len(features) < at + len(BEYOND) or abs(float(score)) >= 3000:
                continue
            self.rows.append(np.asarray(features, dtype=np.float16))
            self.score.append(float(score))
            self.result.append(float(came_to[n]))
            self.game.append(round_ * 10_000 + (int(games[n]) if n < len(games) else 0))
        most = max(1, KEPT_IN_BYTES // max(1, 2 * len(self.rows[0]))) if self.rows else 0
        extra = len(self.result) - most
        if extra > 0:
            del self.rows[:extra], self.score[:extra], self.result[:extra], self.game[:extra]

    def worth(self, *, seed: int = 0) -> tuple[list[float] | None, str]:
        """What each quantity is worth, in the units her search scores in, fitted to how her games ended with her
        search's score held fixed; and why not, where the fit foretells games held back from it no better than her
        search's score alone."""
        from core.agency.what_a_kind_is_worth import calibrated_scale

        if len(self.result) < 50 * len(BEYOND):
            return None, "too few positions to fit"
        x = np.array(self.beyond, dtype=np.float64)
        s = np.array(self.score, dtype=np.float64)
        y = np.array(self.result, dtype=np.float64)
        games = np.array(self.game)
        scale = calibrated_scale(list(s), list(y))
        offset = s / scale
        # Games, not positions, are held back: a game's positions are alike, and one held back with its neighbours
        # in the fit would be foretold by them.
        held = np.isin(games, np.unique(games)[np.random.default_rng(seed).permutation(len(np.unique(games)))
                                               [:max(1, len(np.unique(games)) // HELD_OUT_EVERY)]])
        if held.all() or not held.any():
            return None, "too few games to hold any back"
        # A quantity at a time, each kept only where adding it foretells the games held back better: a quantity whose
        # worth the fit gives only because it goes with others that matter (holding ground with having more pieces)
        # is not kept. LIVE-like 23 November 2026 all five fitted at once lost three matches in three, 0.27 to 0.35.
        chosen: list[int] = []
        best = _loss(_logistic(offset[held]), y[held])
        while True:
            tried = []
            for q in range(x.shape[1]):
                if q in chosen:
                    continue
                cols = [*chosen, q]
                theta = self._fitted(x[~held][:, cols], offset[~held], y[~held])
                if theta is not None:
                    tried.append((_loss(_logistic(offset[held] + x[held][:, cols] @ theta), y[held]), q))
            if not tried or min(tried)[0] >= best:
                break
            best, q = min(tried)
            chosen.append(q)
        if not chosen:
            return None, "no quantity foretells games held back better than her search does"
        theta = self._fitted(x[:, chosen], offset, y)
        if theta is None:
            return None, "positions too alike to fit"
        worth = [0.0] * x.shape[1]
        for q, t in zip(chosen, theta, strict=True):
            worth[q] = round(float(t * scale), 2)
        return worth, ""

    def slow_and_deciding(self, *, seed: int = 0) -> tuple[np.ndarray | None, str]:
        """What changes slowly through her games and decides how they end, beyond her search's score, found in the
        positions themselves with no quantity named (core/cognition/what_changes_slowly_and_decides.py): one weight on
        each of a position's features, in the units her search scores in; and why not, where nothing is found."""
        from core.cognition.what_changes_slowly_and_decides import learned

        if not self.rows:
            return None, "no positions"
        rows = np.array(self.rows, dtype=np.float64)
        games = np.array(self.game)
        episodes, ends, offsets = [], [], []
        for one in dict.fromkeys(self.game):
            mine = games == one
            if mine.sum() < 2:
                continue
            episodes.append(rows[mine])
            ends.append(float(np.array(self.result)[mine][0]))
            offsets.append(np.array(self.score)[mine])
        found = learned(episodes, ends, offsets, seed=seed)
        if found is None:
            return None, "nothing slow foretells games held back better than her search does"
        weights = found.in_units_held()
        if weights is None:
            return None, "her search's score says nothing of how her games ended"
        return weights, ""

    @staticmethod
    def _fitted(x: np.ndarray, offset: np.ndarray, y: np.ndarray) -> np.ndarray | None:
        theta = np.zeros(x.shape[1])
        penalty = HELD_BACK * np.eye(x.shape[1])
        for _ in range(30):
            p = _logistic(offset + x @ theta)
            try:
                step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + penalty, x.T @ (p - y) + penalty @ theta)
            # not a failure: positions too alike to fit say nothing yet.
            except np.linalg.LinAlgError:
                return None
            theta -= step
            if float(np.abs(step).max()) < 1e-7:
                break
        return theta if all(math.isfinite(float(t)) for t in theta) else None

    def as_bytes(self) -> bytes:
        """Kept on disk as one compressed file of arrays."""
        width = len(self.rows[0]) if self.rows else 0
        return arrays_as_bytes(rows=np.array(self.rows, dtype=np.float16).reshape(-1, width),
                               score=np.array(self.score, dtype=np.float32),
                               result=np.array(self.result, dtype=np.float32),
                               game=np.array(self.game, dtype=np.int64), at=np.array(self.at))

    @classmethod
    def from_bytes(cls, data: bytes) -> WhatGamesCameTo:
        held = np.load(io.BytesIO(data), allow_pickle=False)
        if "rows" not in held or held["rows"].ndim != 2:
            return cls()
        return cls(rows=[row for row in held["rows"]], score=[float(v) for v in held["score"]],
                   result=[float(v) for v in held["result"]], game=[int(v) for v in held["game"]], at=int(held["at"]))
