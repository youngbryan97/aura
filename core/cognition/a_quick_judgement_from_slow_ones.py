"""A quick judgement learned from slow ones: what her first look misses, fitted to what her longer looks found.

Anything she judges two ways, at a glance and after thinking it through, gives her pairs to learn from: the thing, what
the glance said, and what the thinking found. Where the two differ, the glance missed something, and what it missed can
be learned, so that next time the glance says what thinking would have found without the thinking. A player's sense
of a position grows this way, and so does a craftsman's eye.

The glance here is a weighted sum (each part of the thing counted on its own); what it misses is how the parts go
together, so what is learned is one hidden layer over which parts are present. A thing is the set of its parts present,
as indices; nothing here knows what the parts are. The fit is to the chance of the outcome each judgement implies, on
the scale her own outcomes showed, so a large difference between two judgements of a thing already lost counts for
little. How wide the layer is, and how long it is fitted, are chosen by how well it foretells what it was not fitted
on: things from separate occasions are held back, and the narrowest layer that foretells them best is kept.

A thing may have another side: a position is also what the other player sees. Where the number each part has from there
is given, the same rows of weights read the thing from both sides, and the output weighs what each side sees apart. So
every thing teaches the rows twice over. MEASURED 12 December 2026 on positions of her practice and of her games against
Stockfish, judged by Stockfish looking at 1,500 positions each, 128 hidden units, the error on games held back: with
0.49 million of them 0.01455 seen from the mover's side alone and 0.01298 seen from both; with 0.98 million, 0.01263
and 0.01130. Her search with the layer from both sides, at 30,000 positions a move against the judgement she kept that
day, won 0.549 +- 0.024 a game taught 0.49 million, 0.641 +- 0.023 taught 1.7 million and 0.674 +- 0.022 taught 2.9
million: what such a layer is worth goes on growing with how much it is taught.

And a thing may have an image of which what was judged of it holds as well: a position in a mirror, where the rules of
its game are the same in one. Where the number each part has in the image is given, with what the glance says of it, the
layer is fitted on both and judged on the things themselves. MEASURED 12 December 2026, the error on games held back at
128 units: with 0.49 million positions 0.01221 without their images and 0.01131 with them, with 4.6 million 0.00872 and
0.00864; a layer taught by those images, over a first look by its pieces alone
(core/agency/what_pieces_say_alone.py), won 0.550 +- 0.019 a game against one taught without, at 30,000 positions a move.

The fit itself is compiled where the compiled search is built with it (rust_extensions/aura_board_search, a_layer_fitted),
which reads only the rows of the parts present and shares a step among threads; here it is the same fit in numpy, for
where it is not.

The fit runs in a process of its own. LIVE 4 December 2026, 15:08, between games: fitted on a thread of her runtime it
held a core for minutes, and her event loop waited 12.4 seconds on 3% of a core while it did ("Ran meanwhile:
Aura_Cognition_5 92% of a core at a_quick_judgement_from_slow_ones.py:61 _dense").
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["LearnedJudgement", "chance_of", "held_back", "learned_from_slow_ones"]

#: Of the occasions the things came from, the share held back to judge a fit by.
HELD_BACK_SHARE = 0.1
#: Widths of the hidden layer tried, narrowest first: each twice the last.
WIDTHS = (8, 16, 32, 64)
#: Passes over what it is fitted on without the held-back loss improving, before its steps are made smaller or it stops.
#: MEASURED 12 December 2026, waiting one, two and four passes: 0.01511, 0.01479 and 0.01463 held back on 200,000
#: positions, 0.01060, 0.01052 and 0.01051 on 980,000; and on a small problem whose answer only pairs of parts give,
#: waiting one or two stopped it at half the error it was to take away, and four went on to a twelfth.
PATIENCE = 4
#: How many times smaller the steps are made then, and how often, each time from the best weights so far. MEASURED 12
#: December 2026 on 0.49 million positions: 0.01443 held back with steps of one size, 0.01351 with them made smaller twice.
SMALLER = 3.0
MADE_SMALLER = 2
#: Passes at most: more than any fit measured here asked for before what was held back said to stop, 5 to 22 passes on
#: 20,000 to 2.9 million positions, and as many as a few thousand things take, whose passes are a few steps each.
PASSES_AT_MOST = 200
#: The fit's learning rate (Adam, with its usual moments).
RATE = 1e-3
#: The fit's pull toward nothing, by how many things it is fitted on: the pull that held back best at the counts
#: measured, read between them on a log scale, and the nearest one's outside them. MEASURED 14 December 2026 on her
#: own positions, held-back error, the mean of three starts of the fit where marked (3):
#:     200,000, 32 wide: 1e-5 0.02120, 1e-6 0.02130, 2.3e-5 0.02197 (3)
#:     1,000,000, 64 wide: 1e-5 0.01203, 4.65e-6 0.01219, 1e-6 0.01261 (3)
#:     4,650,000, 128 wide: 1e-5 0.00910, 1e-6 0.00882 (3); 1e-7 0.00911, none 0.00922
#:     18,500,000, 128 wide: 1e-5 0.00928, 1e-6 0.00802, 2.5e-7 0.00805
#: A pull of one over the count, as a prior's weight would be, did worse at the two smaller counts.
PULLS_MEASURED = ((1_000_000, 1e-5), (4_650_000, 1e-6))
#: Things fitted together in one step.
BATCH = 1024
#: The unit the layer's output is learned in, in the judgement's own units: the layer is fitted on numbers near one.
UNIT = 100.0
#: The background operation owns at most two hours, including its child. MEASURED 12 December 2026: 128 units on 4.6
#: million positions and their images took five threads 591 seconds, and she keeps up to seventeen million.
FIT_WORKER_BUDGET_S = 7200.0


@dataclass
class LearnedJudgement:
    """One hidden layer: a row of weights into it for each part, its biases, and its output's weights and bias; the
    output is in the judgement's own units. ``out_across`` weighs the layer as the thing's other side sees it, where it
    was learned from both. Where there is a second hidden layer, ``upper`` holds a row of weights into it for each unit
    of the first as each side sees the thing, the mover's first, and ``upper_bias`` its bias; ``out`` then weighs its
    units, and there is no ``out_across``."""

    first: np.ndarray
    first_bias: np.ndarray
    out: np.ndarray
    out_bias: float
    held_out_before: float
    held_out_after: float
    out_across: np.ndarray | None = None
    upper: np.ndarray | None = None
    upper_bias: np.ndarray | None = None
    #: Where each side's parts are also read in a zone: parts numbered below ``zoned`` are then read in the zone of
    #: the side seeing the thing as well, part ``p`` in zone ``z`` through the row numbered ``zoned_at + z * zoned + p``.
    zoned: int = 0
    zoned_at: int = 0

    def of(self, parts: Any, across: np.ndarray | None = None, zones: np.ndarray | None = None) -> np.ndarray:
        """What the layer adds to the first look, for each thing given as the indices of its parts, with ``across`` the
        number each part has from its other side where the layer was learned from both, and ``zones`` the zone each
        side sees each thing from (a row a thing, a column a side) where it reads zones."""
        if not isinstance(parts, np.ndarray):
            wide = max((len(p) for p in parts), default=0)
            parts = np.array([[*p, *[-1] * (wide - len(p))] for p in parts], dtype=np.int64).reshape(len(parts), wide)
        # The number -1 of no part reads the row past the last, which adds nothing.
        rows = np.concatenate([self.first, np.zeros((1, self.first.shape[1]), dtype=self.first.dtype)])
        views = [(self.out, np.arange(len(self.first)))]
        if self.out_across is not None or (self.upper is not None and len(self.upper) == 2 * self.first.shape[1]):
            views.append((self.out_across, np.asarray(across)))
        added = np.full(len(parts), self.out_bias, dtype=np.float64)

        def seen(some: np.ndarray, numbered: np.ndarray, side: int, start: int) -> np.ndarray:
            given = np.append(numbered, -1)[some].astype(np.int64)
            if not self.zoned or zones is None:
                return given
            zone = np.asarray(zones[start:start + len(some), side], dtype=np.int64)[:, None]
            also = np.where((given >= 0) & (given < self.zoned), self.zoned_at + zone * self.zoned + given, -1)
            return np.concatenate([given, also], axis=1)

        for start in range(0, len(parts), 1024):
            some = parts[start:start + 1024]
            units = [np.maximum(self.first_bias + rows[seen(some, numbered, side, start)].sum(axis=1), 0.0)
                     for side, (_out, numbered) in enumerate(views)]
            if self.upper is None:
                added[start:start + 1024] += sum(each @ out for each, (out, _numbered) in zip(units, views, strict=True))
            else:
                above = np.maximum(np.concatenate(units, axis=1) @ self.upper + self.upper_bias, 0.0)
                added[start:start + 1024] += above @ self.out
        return added


def chance_of(judgement: np.ndarray, scale: float) -> np.ndarray:
    """The chance a judgement implies, on the scale where ``scale`` reads as about three chances in four."""
    return 1 / (1 + np.exp(-np.clip(np.asarray(judgement, dtype=np.float64), -30 * scale, 30 * scale) / scale))


def held_back(occasions: np.ndarray, seed: int = 0) -> np.ndarray:
    """Which things are held back to judge a fit by: all those of about HELD_BACK_SHARE of the occasions, one at the
    least and never all. An occasion is drawn by its own number and ``seed``, whatever others there are, so fits on
    different things from the same occasions hold back the same ones and can be judged side by side. Nothing where
    there are fewer than two occasions."""
    distinct, which = np.unique(np.asarray(occasions, dtype=np.int64), return_inverse=True)
    if len(distinct) < 2:
        return np.zeros(len(which), dtype=bool)
    # Each number well stirred (the last steps of splitmix64), so that occasions numbered in a row are drawn apart.
    drawn = distinct.astype(np.uint64) + np.uint64((int(seed) * 0x9E3779B97F4A7C15 + 0x9E3779B97F4A7C15) & (2 ** 64 - 1))
    drawn = (drawn ^ (drawn >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    drawn = (drawn ^ (drawn >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    drawn = (drawn ^ (drawn >> np.uint64(31))) / 2.0 ** 64
    back = drawn < HELD_BACK_SHARE
    if not back.any() or back.all():
        back = drawn == drawn.min()
    return back[which.reshape(-1)]


def _dense(parts: np.ndarray, width: int) -> np.ndarray:
    present = np.zeros((len(parts), width), dtype=np.float32)
    rows, columns = np.nonzero(parts >= 0)
    present[rows, parts[rows, columns]] = 1.0
    return present


def how_it_fits(*, zones: bool = True) -> str:
    """Every setting that decides what a fit comes to, in one line: two fits with the same line were made the same way,
    and a fit made with another was made another way. ``zones``: whether the fit is asked to read zones at all."""
    return (f"rate {RATE} batch {BATCH} patience {PATIENCE} smaller {SMALLER} x{MADE_SMALLER} passes {PASSES_AT_MOST} "
            f"unit {UNIT} pulls {PULLS_MEASURED} "
            + (f"zones pulled x{ZONES_PULLED} moved every {ZONE_ROWS_MOVE_EVERY}" if zones else "no zones"))


#: How much harder the rows of each zone (``Zoned``) are pulled back to nothing than the rest, at any count. MEASURED 15
#: December 2026 on 4.65 million of her positions, a layer 128 wide reading each side's pieces in the zone its royal
#: piece stood in as well, three starts each, missed 0.008734 of what was held back with the zones pulled three times as
#: hard as the rest, 0.009208 as hard, and 0.009003 without zones.
ZONES_PULLED = 3.0

#: How many steps the rows of the zones gather what is asked of them before they move, on the mean of those steps: the
#: rest move every step. A step reads few zones' rows and moving all of them took most of a pass. MEASURED 15 December
#: 2026 on a million of her positions, 64 zones, with their rows moved every step the error on positions held back was
#: 0.013028 in 596 s, and every 16 steps 0.012868 in 381 s (0.013304 with no zones). Only 1 and 16 were tried; with the
#: rows' step made 4 or 16 times longer, 0.013117 and 0.013106.
ZONE_ROWS_MOVE_EVERY = 16


def pull_for(count: int) -> float:
    """The pull toward nothing for a fit of ``count`` things (``PULLS_MEASURED``)."""
    (few, most), (many, least) = PULLS_MEASURED
    if count <= few:
        return most
    if count >= many:
        return least
    along = (np.log(count) - np.log(few)) / (np.log(many) - np.log(few))
    return float(np.exp(np.log(most) + along * (np.log(least) - np.log(most))))


@dataclass(frozen=True)
class Zoned:
    """How a fit reads each side's parts in a zone as well: ``zones`` the zone each side sees each thing from (a row a
    thing, a column a side), parts numbered below ``zoned`` read in it too, part ``p`` in zone ``z`` through the row
    numbered ``at + z * zoned + p``; ``count`` how many zones there are, ``image`` each zone's number in a thing's
    image, and ``pull`` how hard the zones' rows are pulled back to nothing."""

    zones: np.ndarray
    zoned: int
    at: int
    count: int
    image: np.ndarray | None = None
    pull: float = 0.0


def _compiled_fit() -> Any | None:
    """The same fit compiled, where the compiled search is built with it."""
    try:
        import aura_board_search
    # not a failure: without a build of it the fit is done in numpy.
    except ImportError:
        return None
    return getattr(aura_board_search, "a_layer_fitted", None)


def _fit_compiled(compiled: Any, parts: np.ndarray, glance: np.ndarray, target: np.ndarray, scale: float,
                  fitted_on: np.ndarray, held: np.ndarray, inputs: int, hidden: int, rng: np.random.Generator,
                  across: np.ndarray | None, threads: int, image: np.ndarray | None = None,
                  glance_of_image: np.ndarray | None = None, pull: float | None = None,
                  second: int = 0, zoned: Zoned | None = None) -> tuple[float, list[np.ndarray]]:
    """A layer fitted compiled: its held-back error, and its first layer's rows and bias, its output's weights and bias,
    and, where it has ``second`` units in a second layer, the rows into that layer and its bias. ``zoned``, where given,
    reads each side's parts in its zone as well."""
    seen_too = {} if across is None else {"across": across.astype(np.int32)}
    if second:
        seen_too["second"] = int(second)
    if zoned is not None:
        seen_too |= {"zones": np.ascontiguousarray(zoned.zones, dtype=np.uint8).reshape(-1), "zoned": zoned.zoned,
                     "zoned_at": zoned.at, "zone_pull": zoned.pull, "zone_every": ZONE_ROWS_MOVE_EVERY}
        if image is not None and glance_of_image is not None:
            seen_too["zone_image"] = np.asarray(zoned.image, dtype=np.int32)
    if image is not None and glance_of_image is not None:
        fitted_on = np.concatenate([fitted_on, fitted_on + np.int32(len(parts))])
        seen_too |= {"image": image.astype(np.int32), "glance_of_image": glance_of_image.astype(np.float32, copy=False)}
    _before, best, flat, _came = compiled(
        parts, parts.shape[1], glance.astype(np.float32, copy=False), target.astype(np.float32, copy=False), fitted_on,
        held, inputs=inputs, hidden=hidden, scale=scale, unit=UNIT, batch=BATCH, rate=RATE,
        pull=pull_for(len(parts)) if pull is None else pull,
        passes=PASSES_AT_MOST, patience=PATIENCE, seed=int(rng.integers(1 << 62)), threads=threads, smaller=SMALLER,
        times=MADE_SMALLER, **seen_too)
    w = np.frombuffer(flat, dtype=np.float32)
    rows = inputs * hidden
    if not second:
        return best, [w[:rows].reshape(inputs, hidden), w[rows:rows + hidden], w[rows + hidden:-1], w[-1:]]
    into = (1 if across is None else 2) * hidden * second
    at = rows + hidden + into
    return best, [w[:rows].reshape(inputs, hidden), w[rows:rows + hidden], w[at + second:at + 2 * second], w[-1:],
                  w[rows + hidden:at].reshape(-1, second), w[at:at + second]]


def _fit(parts: np.ndarray, glance: np.ndarray, target: np.ndarray, scale: float, fitted_on: np.ndarray,
         held: np.ndarray, inputs: int, hidden: int, rng: np.random.Generator,
         across: np.ndarray | None = None, pull: float | None = None) -> tuple[float, list[np.ndarray]]:
    pull = pull_for(len(parts)) if pull is None else pull
    # Column c of what the other side sees is the part that has the number c from there.
    from_there = None if across is None else np.argsort(across)
    sides = 1 if across is None else 2
    weights = [rng.normal(0, 0.05, (inputs, hidden)).astype(np.float32), np.zeros(hidden, dtype=np.float32),
               rng.normal(0, 0.05, sides * hidden).astype(np.float32), np.zeros(1, dtype=np.float32)]
    first_moment = [np.zeros_like(w) for w in weights]
    second_moment = [np.zeros_like(w) for w in weights]

    def chance(index: np.ndarray, w: list[np.ndarray]) -> tuple[Any, ...]:
        mine = _dense(parts[index], inputs)
        present = [mine] if from_there is None else [mine, mine[:, from_there]]
        inner = np.concatenate([seen @ w[0] + w[1] for seen in present], axis=1)
        hidden_out = np.maximum(inner, 0)
        added = (hidden_out @ w[2] + w[3][0]) * UNIT
        return present, inner, hidden_out, 1 / (1 + np.exp(-(glance[index] + added) / scale))

    def loss(index: np.ndarray, w: list[np.ndarray]) -> float:
        total = 0.0
        for start in range(0, len(index), 8192):
            part = index[start:start + 8192]
            total += float(np.sum((chance(part, w)[3] - target[part]) ** 2))
        return total / max(1, len(index))

    best, best_weights = loss(held, weights), [w.copy() for w in weights]
    waited, step, rate, made_smaller = 0, 0, RATE, 0
    for _ in range(PASSES_AT_MOST):
        order = rng.permutation(fitted_on)
        for start in range(0, len(order), BATCH):
            index = order[start:start + BATCH]
            present, inner, hidden_out, p = chance(index, weights)
            g = (2 * (p - target[index]) * p * (1 - p) / scale * UNIT / len(index)).astype(np.float32)
            into_hidden = (g[:, None] * weights[2][None, :]) * (inner > 0)
            by_side = [into_hidden[:, n * hidden:(n + 1) * hidden] for n in range(sides)]
            grads = [sum(seen.T @ into for seen, into in zip(present, by_side, strict=True)),
                     sum(into.sum(axis=0) for into in by_side), hidden_out.T @ g, np.array([g.sum()])]
            step += 1
            for k, (w, grad) in enumerate(zip(weights, grads, strict=True)):
                grad = grad + pull * w
                first_moment[k] = 0.9 * first_moment[k] + 0.1 * grad
                second_moment[k] = 0.999 * second_moment[k] + 0.001 * grad * grad
                w -= (rate * (first_moment[k] / (1 - 0.9 ** step))
                      / (np.sqrt(second_moment[k] / (1 - 0.999 ** step)) + 1e-8)).astype(np.float32)
        now = loss(held, weights)
        if now < best:
            best, best_weights, waited = now, [w.copy() for w in weights], 0
            continue
        waited += 1
        if waited < PATIENCE:
            continue
        if made_smaller >= MADE_SMALLER:
            break
        made_smaller, waited, rate = made_smaller + 1, 0, rate / SMALLER
        weights = [w.copy() for w in best_weights]
    return best, best_weights


#: Some of the things learned from, as ``learned_from_slow_ones`` names them: parts, glance, slow and occasions; where
#: the things have images, what the glance says of each one's; and where each side sees a thing from a zone, its zones
#: (``Zoned``), with None in place of what the glance says of the images where there are none.
Block = tuple[np.ndarray | None, ...]
_BLOCK = ("parts", "glance", "slow", "occasions", "glance_of_image", "zones")
_KINDS = (np.int32, np.float32, np.float32, np.int64, np.float32, np.uint8)


def learned_from_slow_ones(parts: np.ndarray, glance: np.ndarray, slow: np.ndarray, occasions: np.ndarray, *,
                           inputs: int, scale: float, seed: int = 0, widths: tuple[int, ...] = WIDTHS,
                           across: np.ndarray | None = None, threads: int = 1) -> LearnedJudgement | None:
    """What a glance misses, learned: ``parts`` holds each thing's present parts as indices below ``inputs`` (padded
    with -1), ``glance`` and ``slow`` its two judgements in one unit, ``occasions`` which occasion it came from, and
    ``scale`` the judgement that reads as about three chances in four; ``widths`` are the layer's widths tried,
    narrowest first; ``across``, where things are seen from their other side too, the number each part has from there, a
    part for each number; ``threads`` how many the compiled fit is shared among. None where too few occasions to hold
    any back, or where no layer foretells what it was not fitted on better than the glance alone.

    Fitted in a child process. A live runtime can keep its existing judgement
    if that fit is unavailable; offline callers may complete the fit locally."""
    return learned_a_block_at_a_time(lambda: iter([(parts, glance, slow, occasions)]), inputs=inputs, scale=scale,
                                     seed=seed, widths=widths, across=across, threads=threads)


def learned_a_block_at_a_time(blocks: Callable[[], Iterable[Block]], *, inputs: int, scale: float, seed: int = 0,
                              widths: tuple[int, ...] = WIDTHS, across: np.ndarray | None = None,
                              threads: int = 1, image: np.ndarray | None = None,
                              seconds: tuple[int, ...] = (0,), zoned: int = 0, zoned_at: int = 0,
                              zone_image: np.ndarray | None = None,
                              zones_tried: tuple[bool, ...] = (False,)) -> LearnedJudgement | None:
    """``learned_from_slow_ones``, of things given some at a time: ``blocks`` goes through them all from the first, as
    often as it is called. The caller holds one block and the child holds them all, so what is learned from may be more
    than the caller has room for. ``image``, where what is judged of a thing holds of its image too, is the number each
    part has there, a part for each number, and each block then ends with what the glance says of each thing's image.
    ``seconds`` are the sizes of a second hidden layer tried at each width, nought for none
    (core/agency/learning_from_a_better_one_at_a_board.SECONDS_TAUGHT). Where ``zoned``, each block ends with the zone each
    side sees each thing from, and the layer may read parts in them as well (``_learned_here``)."""
    numbered: dict[str, np.ndarray] = {}
    for name, given in (("across", across), ("image", image), ("zone_image", zone_image)):
        if given is None:
            continue
        numbered[name] = np.asarray(given, dtype=np.int32)
        if name != "zone_image" and not np.array_equal(np.sort(numbered[name]), np.arange(int(inputs))):
            raise ValueError("a part has no number of its own from the other side or in the image")
    asked = {
        "inputs": np.array(int(inputs)),
        "scale": np.array(float(scale)),
        "seed": np.array(int(seed)),
        "widths": np.asarray(widths, dtype=np.int64),
        "seconds": np.asarray(seconds, dtype=np.int64),
        "threads": np.array(max(1, int(threads))),
        **numbered,
        **({"zoned": np.array(int(zoned)), "zoned_at": np.array(int(zoned_at)),
            "zones_tried": np.asarray(zones_tried, dtype=bool)} if zoned else {}),
    }
    found = _in_a_process_of_its_own(asked, blocks)
    if found is None:
        from core.runtime.state_ownership import RuntimeProfile, runtime_profile

        if runtime_profile() is RuntimeProfile.LIVE:
            return None
        held = [list(block) for block in blocks()]
        together = _put_together([np.shape(block[0]) for block in held], lambda n, k: held[n][k], int(inputs),
                                 image is not None, bool(zoned))
        return _learned_here(*together, inputs=inputs, scale=scale, seed=seed, widths=widths, threads=threads,
                             seconds=seconds, zoned=zoned, zoned_at=zoned_at, zones_tried=zones_tried, **numbered)
    if not bool(found["learned"]):
        return None
    return LearnedJudgement(first=found["first"], first_bias=found["first_bias"], out=found["out"],
                            out_bias=float(found["out_bias"]), held_out_before=float(found["held_out_before"]),
                            held_out_after=float(found["held_out_after"]), out_across=found.get("out_across"),
                            upper=found.get("upper"), upper_bias=found.get("upper_bias"),
                            zoned=int(found.get("zoned", 0)), zoned_at=int(found.get("zoned_at", 0)))


def _number_of_a_part(inputs: int) -> type[np.signedinteger]:
    return np.int16 if int(inputs) <= np.iinfo(np.int16).max else np.int32


def _put_together(shapes: Sequence[Sequence[int]], column: Callable[[int, int], np.ndarray], inputs: int,
                  with_images: bool = False, with_zones: bool = False) -> Block:
    """Every block as one: ``shapes`` the shape of each one's parts, ``column`` of a block's number and which of its
    arrays is wanted (as ``_BLOCK`` numbers them), what the glance says of the images only ``with_images`` and the zones
    only ``with_zones``, None in their place otherwise. Room for all of them is made once, and each is read into its
    place and let go."""
    many, wide = sum(int(shape[0]) for shape in shapes), max((int(shape[1]) for shape in shapes), default=0)
    parts = np.full((many, wide), -1, dtype=_number_of_a_part(inputs))
    given = [1, 2, 3, *([4] if with_images else []), *([5] if with_zones else [])]
    rest: list[np.ndarray | None] = [None] * (len(_BLOCK) - 1)
    for k in given:
        rest[k - 1] = np.empty((many, 2) if _BLOCK[k] == "zones" else many, dtype=_KINDS[k])
    at = 0
    for n, (rows, columns) in enumerate(shapes):
        parts[at:at + rows, :columns] = column(n, 0)
        for k in given:
            rest[k - 1][at:at + rows] = column(n, k)
        at += int(rows)
    return parts, *rest


def _asked_for(request: IO[bytes], asked: dict[str, np.ndarray], blocks: Iterable[Block]) -> None:
    """The request as ``np.savez`` writes one, with each block's arrays added as it comes."""
    def add(name: str, array: Any) -> None:
        with written.open(f"{name}.npy", "w", force_zip64=True) as member:
            np.lib.format.write_array(member, np.asanyarray(array), allow_pickle=False)

    number, shapes = _number_of_a_part(int(asked["inputs"])), []
    with ZipFile(request, "w", ZIP_STORED) as written:
        for n, block in enumerate(blocks):
            for name, column, kind in zip(_BLOCK, block, (number, *_KINDS[1:]), strict=False):
                if column is not None:
                    add(f"{name}-{n}", np.asarray(column, dtype=kind))
            shapes.append(np.shape(block[0]))
        for name, array in asked.items():
            add(name, array)
        add("shapes", np.array(shapes, dtype=np.int64).reshape(-1, 2))


def _in_a_process_of_its_own(asked: dict[str, np.ndarray],
                             blocks: Callable[[], Iterable[Block]]) -> dict[str, np.ndarray] | None:
    """Give the child seekable files so the caller only waits for completion."""
    from core.governance_context import GovernanceViolation
    from core.runtime.errors import record_degradation
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    root = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(root) + os.pathsep + environment.get("PYTHONPATH", "")
    for threads in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[threads] = "1"
    try:
        with tempfile.TemporaryFile() as request, tempfile.TemporaryFile() as result, tempfile.TemporaryFile() as errors:
            _asked_for(request, asked, blocks())
            request.seek(0)
            child = get_subprocess_gateway().spawn(
                [sys.executable, "-m", "core.cognition.a_quick_judgement_from_slow_ones"],
                cwd=root, env=environment, stdin=request, stdout=result, stderr=errors,
                text=False, start_new_session=False, read_only=True,
                source="cognition.a_quick_judgement_from_slow_ones",
                accelerator_capability="none",
            )
            try:
                child.wait(timeout=FIT_WORKER_BUDGET_S)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise
            if child.returncode != 0:
                errors.seek(max(0, errors.tell() - 600))
                tail = errors.read(600).decode("utf-8", "replace")
                raise RuntimeError(f"exit {child.returncode}: {tail}")
            result.seek(0)
            with np.load(result, allow_pickle=False) as found:
                return {name: found[name] for name in found.files}
    except (BadZipFile, GovernanceViolation, OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        record_degradation(
            "cognition.a_quick_judgement_from_slow_ones", exc, severity="warning",
            action="the isolated fit gave no result; the existing judgement stays in service",
        )
        return None


def _learned_here(parts: np.ndarray, glance: np.ndarray, slow: np.ndarray, occasions: np.ndarray,
                  glance_of_image: np.ndarray | None = None, zones: np.ndarray | None = None, *, inputs: int,
                  scale: float, seed: int = 0, widths: tuple[int, ...] = WIDTHS, across: np.ndarray | None = None,
                  threads: int = 1, image: np.ndarray | None = None, seconds: tuple[int, ...] = (0,), zoned: int = 0,
                  zoned_at: int = 0, zone_image: np.ndarray | None = None,
                  zones_tried: tuple[bool, ...] = (False,)) -> LearnedJudgement | None:
    """``learned_from_slow_ones``, fitted in this process. ``zones``, where given, is the zone each side sees each
    thing from, parts numbered below ``zoned`` read in it too through the rows from ``zoned_at`` (``Zoned``); ``inputs``
    then counts the zones' rows, and ``zones_tried`` says whether a layer is fitted without them, with them, or
    both. Zones are read by the compiled fit only."""
    if len(parts) < 2:
        return None
    is_held = held_back(occasions, seed)
    # Each thing costs the fit some hundred bytes, most of it the parts it is made of, so the rest is kept small.
    held, fitted_on = (np.flatnonzero(which).astype(np.int32) for which in (is_held, ~is_held))
    if not len(held) or not len(fitted_on):
        return None
    rng = np.random.default_rng(seed)
    # The rows read in zones are numbered inside the fit, from the parts and each side's zone: the parts themselves never
    # number past them, and two bytes a part held 4.65 million positions and their images in half the room four did.
    parts = np.ascontiguousarray(parts, dtype=np.int16 if int(inputs if zones is None else zoned_at) <= np.iinfo(
        np.int16).max else np.int32)
    glance = np.asarray(glance, dtype=np.float32)
    target = np.empty(len(parts), dtype=np.float32)
    for at in range(0, len(parts), 1 << 20):
        target[at:at + (1 << 20)] = chance_of(slow[at:at + (1 << 20)], scale)
    before = float(np.mean((chance_of(glance[held], scale) - target[held]) ** 2))
    compiled = _compiled_fit()
    best: tuple[float, list[np.ndarray]] | None = None
    # Read from the things themselves, before the numpy fit writes their images out beside them.
    pull = pull_for(len(parts))
    if image is not None and glance_of_image is not None and compiled is None:
        # In numpy the images are written out beside the things: the number -1 of no part is none in the image either.
        fitted_on = np.concatenate([fitted_on, fitted_on + len(parts)])
        parts = np.concatenate([parts, np.append(image, -1)[parts].astype(parts.dtype)])
        glance, target = np.concatenate([glance, glance_of_image]), np.concatenate([target, target])
    # A second layer and zones are fitted compiled only; in numpy each width is tried with one layer and none.
    with_zones = zones is not None and compiled is not None
    tried_as = [(hidden, second, in_zones) for in_zones in (zones_tried if with_zones else (False,))
                for second in (seconds if compiled is not None else (0,)) for hidden in widths]
    zones_read = None if not with_zones else Zoned(zones, int(zoned), int(zoned_at), 0, zone_image,
                                                   ZONES_PULLED * pull)
    best_in_zones = False
    for hidden, second, in_zones in tried_as:
        # Without zones a layer has none of their rows, and its parts' numbers from the other side and in the image are
        # those of the parts alone.
        here = int(inputs) if in_zones or zones is None else int(zoned_at)
        if compiled is not None:
            try:
                tried = _fit_compiled(compiled, parts, glance, target, scale, fitted_on, held, here, hidden, rng,
                                      None if across is None else across[:here], threads,
                                      None if image is None else image[:here], glance_of_image, pull, second,
                                      zones_read if in_zones else None)
            except TypeError:
                # A build of her search from before second layers or zones: it fits neither, and so none is kept that
                # it cannot read.
                if not (second or in_zones):
                    raise
                logger.info("her search as it is built fits no second layer or zones")
                continue
        else:
            tried = _fit(parts, glance, target, scale, fitted_on, held, here, hidden, rng,
                         None if across is None else across[:here], pull)
        if best is not None and tried[0] >= best[0]:
            # A wider layer that foretells no better is not kept. It may be chance, so the compiled fit, seconds a width,
            # goes on to them all: on 325,480 of her positions (12 December 2026) layers 8 to 128 wide missed 0.0230,
            # 0.0229, 0.0224, 0.0223 and 0.0214, and from another start the one 16 wide missed 0.0221, after which 32 did
            # no better. In numpy a width more is minutes, and the first that does no better is the last.
            if compiled is None:
                break
            continue
        best, best_in_zones = tried, in_zones
    if best is None or not best[0] < before:
        return None
    w = best[1]
    hidden = w[0].shape[1]
    zoned_as = {"zoned": int(zoned), "zoned_at": int(zoned_at)} if best_in_zones else {}
    # Kept in the judgement's units: the first layer and its bias scaled up, so the layer's output needs no scaling. The
    # units are cut at nought, so a second layer's bias is scaled up as the first's is, and its weights are not.
    if len(w) > 4:
        return LearnedJudgement(first=w[0] * UNIT, first_bias=w[1] * UNIT, out=w[2].copy(), out_bias=float(w[3][0] * UNIT),
                                held_out_before=before, held_out_after=float(best[0]), upper=w[4].copy(),
                                upper_bias=w[5] * UNIT, **zoned_as)
    return LearnedJudgement(first=w[0] * UNIT, first_bias=w[1] * UNIT, out=w[2][:hidden].copy(),
                            out_bias=float(w[3][0] * UNIT), held_out_before=before, held_out_after=float(best[0]),
                            out_across=None if across is None else w[2][hidden:].copy(), **zoned_as)


def _answer_one() -> int:
    """Read one private request file and leave the fitted result in another."""
    if hasattr(os, "nice"):
        os.nice(10)
    with np.load(sys.stdin.buffer, allow_pickle=False) as asked:
        zoned = "zoned" in asked.files
        together = _put_together(asked["shapes"].tolist(), lambda n, k: asked[f"{_BLOCK[k]}-{n}"],
                                 int(asked["inputs"]), "image" in asked.files, zoned)
        zones_as = {"zoned": int(asked["zoned"]), "zoned_at": int(asked["zoned_at"]),
                    "zones_tried": tuple(bool(z) for z in asked["zones_tried"])} if zoned else {}
        learned = _learned_here(*together,
                                inputs=int(asked["inputs"]), scale=float(asked["scale"]), seed=int(asked["seed"]),
                                widths=tuple(int(w) for w in asked["widths"]),
                                seconds=tuple(int(k) for k in asked["seconds"]) if "seconds" in asked.files else (0,),
                                **{name: asked[name] for name in ("across", "image", "zone_image") if name in asked.files},
                                threads=int(asked["threads"]), **zones_as)
    if learned is None:
        np.savez(sys.stdout.buffer, learned=np.array(False))
    else:
        np.savez(
            sys.stdout.buffer, learned=np.array(True), first=learned.first, first_bias=learned.first_bias,
            out=learned.out, out_bias=np.array(learned.out_bias),
            held_out_before=np.array(learned.held_out_before), held_out_after=np.array(learned.held_out_after),
            **({} if learned.out_across is None else {"out_across": learned.out_across}),
            **({} if learned.upper is None else {"upper": learned.upper, "upper_bias": learned.upper_bias}),
            **({"zoned": np.array(learned.zoned), "zoned_at": np.array(learned.zoned_at)} if learned.zoned else {}),
        )
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(_answer_one())
