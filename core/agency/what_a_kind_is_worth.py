"""What a kind of piece, its moves and its safety are worth in a game, measured by her own rehearsal in her model of it.

Nobody tells her what a piece is worth. Before she has played, a kind is worth what it can do: the squares it reaches
on an empty board (core/agency/searching_by_kind.py). That is a guess, and a poor one: a piece that reaches few squares
may decide games. So she finds out the way anyone does, by playing: games in her own model of the game (the rules she
has learned), her search against itself, and then which positions went on to be won. Weights are fitted to them by a
logistic fit of the outcome on what a position is made of.

What is fitted grows a group at a time, because a weak player's games say little: first what each kind held is worth,
then whose turn it is and how pressed a royal piece stands, then each kind's moves, then where each kind stands. Each
group is kept only where the weights it gives beat the ones she plays by now, in a paired match in her model with
colours swapped, by more than the match's standard error; a group that does not is tried again when more games are in.
Each side of the match looks at as many positions a move as its own pace affords in the same time, because a game is
played on a clock: a judgement that slows her search is judged with what it costs.
Measured on chess in its test world, 19 November 2026: fitting worth alone scored 0.56 against the first guess, and
fitting moves too on the same games scored 0.43 and 0.28.

Results of weak games teach what a kind is worth and little more. A group they fail to earn twice, once worth is
earned, is taught by her longer look instead: each position she rehearses is also searched twenty times as long, and
what that search finds it worth, read as a chance to win on the scale her own results show, is the label. Her slow
thinking teaches her quick judgement what it would have found. It cannot teach worth itself, which it reads from the
weights it searches with.

Once every group a weighted sum can hold is earned, what is left is how the pieces stand together: what a piece is
worth where it stands depends on where the others stand. The quiet positions her longer look searched are kept, and a
judgement over which kind stands where, from the side to move, is learned from what her first look missed of what the
longer look found (core/cognition/a_quick_judgement_from_slow_ones.py). It is tried as a group like any other, once it
foretells positions it was not fitted on better than her first look does, and kept only where it wins its match.
Measured 22 November 2026 on 84,299 such positions against Stockfish held to depth 5, 40 games on each of four seeds:
0.447, 0.474, 0.550 and 0.538 with it, 0.412, 0.450, 0.350 and 0.425 without.

Two groups are taught by how her games ended whoever teaches the rest, since a longer look has a horizon of its own:
what lies beyond the horizon (core/agency/what_lies_beyond_the_horizon.py), and what changes slowly and decides
(core/cognition/what_changes_slowly_and_decides.py). Once every other group is earned they take turns, with how the
pieces stand together learned again on the positions she has by then; each is kept only where it wins its match.

What she measures is hers, about this one game, kept with what she learned of it. Nothing is measured for her and
shipped; nothing here knows a game.
"""
from __future__ import annotations

import io
import logging
import math
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from core.agency.pieces_by_their_kind import Family, Position
from core.agency.searching_by_kind import PER_SQUARE, Weights, described, first_weights, placed
from core.agency.what_lies_beyond_the_horizon import WhatGamesCameTo, beyond_at
from core.agency.what_pieces_say_alone import PiecesAlone, each_part_in_a_mirror
from core.utils.compressed_arrays import arrays_as_bytes

logger = logging.getLogger("Aura.WhatAKindIsWorth")

__all__ = ["BEYOND_THE_HORIZON", "EMPTYING", "GROUPS", "SLOW_AND_DECIDING", "added_to", "what_to_try", "HER_LONGER_LOOK", "RESULTS", "TOGETHER", "LookedAtLonger", "Rehearsal",
           "a_first_rehearsal",
           "calibrated_scale", "fitted", "rehearse", "tried_as"]

#: Games a round of rehearsal plays, and the nodes each move is searched to: small, so a round fits in the other
#: side's turn.
GAMES_A_ROUND = 40
NODES_A_MOVE = 1_500
#: Plies at the start of each rehearsal game chosen at random, so the games are not one game played over and over.
RANDOM_PLIES = 8
#: How far a fit is held back toward nothing: a weight is earned by the positions that show it.
HELD_BACK = 1.0
#: What a weighted sum cannot hold: how the pieces stand together, learned from her longer look.
TOGETHER = "how the pieces stand together"
#: What a search cannot see the end of, taught by how her games ended (core/agency/what_lies_beyond_the_horizon.py).
BEYOND_THE_HORIZON = "what lies beyond the horizon"
#: What changes slowly through her games and decides how they end, found in the positions with no quantity named
#: (core/cognition/what_changes_slowly_and_decides.py), taught by how her games ended.
SLOW_AND_DECIDING = "what changes slowly and decides"
#: What each square adds as the board empties: where a kind stands is worth one thing with every piece on the board
#: and another with few left.
EMPTYING = "where each stands as the board empties"
#: What is fitted, a group at a time, in the order a weak player's games can tell them apart.
GROUPS = ("worth", "turn and safety", "moves", "what is left to be taken", "where each stands", TOGETHER,
          BEYOND_THE_HORIZON, SLOW_AND_DECIDING, EMPTYING)
#: Groups taught by how her games ended, whoever teaches the rest. Once the others are earned they take turns: one that
#: is not earned does not keep the next from being tried.
TAUGHT_BY_RESULTS = (BEYOND_THE_HORIZON, SLOW_AND_DECIDING)
#: Who teaches her a position: how her games ended, or what a much longer look of hers finds it worth.
RESULTS = "how her games ended"
HER_LONGER_LOOK = "her longer look"
#: Nodes of the longer look that teaches a position once results cannot: twenty times a rehearsal move's.
LONGER_LOOK_NODES = 30_000
#: Tries of a group taught by results, failed, before her longer look teaches instead.
RESULTS_TRIED_AT_MOST = 2
#: The most plies a practice game is played to; one that gets there is unfinished, not drawn.
GAME_PLIES_AT_MOST = 300
#: Positions her games gave, kept at most, the latest, by size: a quarter of a gigabyte, and the copy a fit makes of
#: them twice that. A chess-sized row is 793 numbers, 3.17 KB, so about 85,000 positions, two dozen rounds of forty
#: games. Kept without bound, a million rows took 3.17 GB and their copy 6.34 GB more, beside her model (suggestions
#: of 23 November 2026).
SAMPLES_HELD_AT_MOST_BYTES = 256 * 2 ** 20
#: Positions her longer look searched, kept at most, the latest: about seven and a half megabytes of her disk.
LOOKED_AT_LONGER_AT_MOST = 100_000


def _rounds_among(game: Sequence[int]) -> int:
    """How many rounds the kept positions came from: a position's game is its round times 10,000 and its game in it."""
    return max(1, len({int(g) // 10_000 for g in game}))


def _carried_on(earlier: Sequence[float], later: Sequence[float]) -> list[float]:
    """Two round-at-a-time histories as one, where the later carries on from the earlier: the longest end of the
    earlier that the later begins with is counted once."""
    earlier, later = list(earlier), list(later)
    for size in range(min(len(earlier), len(later)), 0, -1):
        if earlier[-size:] == later[:size]:
            return earlier + later[size:]
    return earlier + later


def _named(parts: list[np.ndarray], slots: np.ndarray, games: list[int], span: int) -> list[tuple[bytes, int]]:
    """Each position's name: its pieces with each kind put in its place in ``slots``, sorted, and its game, so that a
    position has the same name whichever store holds it. Worked out for every position at once: one at a time, the
    100,000 a store holds took half a second of every save (3 December 2026)."""
    if not parts:
        return []
    lengths = np.fromiter((len(p) for p in parts), dtype=np.int64, count=len(parts))
    slot, rest = np.divmod(np.concatenate(parts).astype(np.int64), span)
    grid = np.full((len(parts), int(lengths.max(initial=0))), np.iinfo(np.int64).max, dtype=np.int64)
    grid[np.arange(grid.shape[1]) < lengths[:, None]] = slots[slot] * span + rest
    grid.sort(axis=1)
    return [(row[:k].tobytes(), int(g)) for row, k, g in zip(grid, lengths, games, strict=True)]


def side_by_side(parts: Sequence[np.ndarray]) -> np.ndarray:
    """Positions' pieces, a row for each, padded with -1 past its last."""
    lengths = np.fromiter(map(len, parts), dtype=np.int64, count=len(parts))
    rows = np.full((len(parts), int(lengths.max(initial=0))), -1, dtype=np.int16)
    if len(parts):
        rows[np.arange(rows.shape[1]) < lengths[:, None]] = np.concatenate(parts)
    return rows


@dataclass
class Together:
    """How the pieces stand together, as it was learned: the layer, the kinds and the board it was learned on, and how
    many steps the board spans where it also weighs how far each piece stands from the royal ones."""

    layer: Any
    kinds: list[str]
    squares: int
    columns: int
    around: int | None
    across: np.ndarray
    #: Whether the first look it was learned over is the pieces' alone (core/agency/what_pieces_say_alone.py).
    by_pieces_alone: bool = False
    #: Where each side's pieces are also read in the zone its royal piece stands in: the zone of each square in the
    #: side's own frame, and one more for a side with no royal piece or more than one (``zones_seen``); and the kinds,
    #: by their number here, that are royal.
    zones: np.ndarray | None = None
    royal: tuple[int, ...] = ()
    #: Where it also weighs how many of each kind each side has: the first of those rows, and how many numbers each kind
    #: and side is read by, the last for that number and more (``kinds_counted``). Nought where it does not.
    kinds_counted_at: int = 0
    counted_up_to: int = 0

    def as_weights(self) -> dict[str, Any]:
        """As her compiled search reads it, and as she keeps it."""
        learned, rows, counted_at = self.layer, self.layer.first, len(self.kinds) * 2 * self.squares

        def by_kind(theirs: int) -> dict[str, list[list[float]]]:
            return {letter: _to_three_places(rows[(k * 2 + theirs) * self.squares:(k * 2 + theirs + 1) * self.squares])
                    for k, letter in enumerate(self.kinds)}

        out = {"hidden": int(rows.shape[1]), "columns": self.columns, "own": by_kind(0), "theirs": by_kind(1),
               "count": _to_three_places(rows[counted_at:counted_at + self.squares + 1]),
               "first_bias": _to_three_places(learned.first_bias),
               "out": [round(float(x), 5) for x in learned.out], "out_bias": round(float(learned.out_bias), 3),
               "held_out": [round(learned.held_out_before, 6), round(learned.held_out_after, 6)]}
        if learned.out_across is not None:
            out["across"] = [round(float(x), 5) for x in learned.out_across]
        if getattr(learned, "upper", None) is not None:
            # A second hidden layer: a row into it for each unit of the first as each side sees the position.
            out["upper"] = np.round(np.asarray(learned.upper, dtype=np.float64), 5).tolist()
            out["upper_bias"] = [round(float(x), 3) for x in learned.upper_bias]
        if self.by_pieces_alone:
            out["by_pieces_alone"] = True
        if self.zones is not None and learned.zoned:
            # Per zone, the rows it adds to each kind's, its own and the other side's: only those that add anything,
            # kept small (core/agency/rows_read_in_zones.py).
            from core.agency.rows_read_in_zones import rows_kept

            out["zones"] = [int(z) for z in self.zones]
            out["zoned"] = rows_kept(rows[learned.zoned_at:].reshape(-1, learned.zoned, rows.shape[1]), self.kinds,
                                     squares=self.squares)
        if self.counted_up_to:
            # Per kind, a row for each number of it the viewing side has, and the same for the other side's.
            def counted(theirs: int) -> dict[str, list[list[float]]]:
                at = lambda k: self.kinds_counted_at + (k * 2 + theirs) * self.counted_up_to  # noqa: E731
                return {letter: _to_three_places(rows[at(k):at(k) + self.counted_up_to])
                        for k, letter in enumerate(self.kinds)}

            out["counted_own"], out["counted_theirs"] = counted(0), counted(1)
        if self.around:
            # Per kind, its pieces' rows by (theirs, whose royal, steps away): 4 * span rows each.
            at, each = counted_at + self.squares + 1, 4 * self.around
            out["around"] = {letter: _to_three_places(rows[at + k * each:at + (k + 1) * each])
                             for k, letter in enumerate(self.kinds)}
        return out

    def added(self, pieces: np.ndarray) -> np.ndarray:
        """What it adds to the first look of each position given by its pieces (``side_by_side``), where the layer
        weighs no more than which pieces stand where and how many."""
        counted = np.minimum((pieces >= 0).sum(axis=1), self.squares) + len(self.kinds) * 2 * self.squares
        zones = None if self.zones is None else zones_seen(pieces, squares=self.squares, columns=self.columns,
                                                           royal=self.royal, zone_of=self.zones)
        parts = [pieces.astype(np.int32), counted[:, None].astype(np.int32)]
        if self.counted_up_to:
            parts.append(kinds_counted(pieces, len(self.kinds), self.squares, self.kinds_counted_at,
                                       self.counted_up_to).astype(np.int32))
        return self.layer.of(np.concatenate(parts, axis=1), self.across, zones)


def each_kind_counted(pieces: np.ndarray, kinds: int, squares: int) -> np.ndarray:
    """How many pieces of each kind each side has in each position given by its pieces (``side_by_side``): a column for
    each kind as the side to move has it, then as the other side has it, in the order the pieces are numbered."""
    group = np.where(pieces >= 0, pieces // squares, -1)
    return np.stack([(group == g).sum(axis=1) for g in range(2 * kinds)], axis=1)


def kinds_counted(pieces: np.ndarray, kinds: int, squares: int, at: int, up_to: int) -> np.ndarray:
    """For each position, the part for how many of each kind each side has: a part from ``at`` for each kind and side,
    ``up_to`` numbers each, the last for that number and more."""
    return at + np.arange(2 * kinds) * up_to + np.minimum(each_kind_counted(pieces, kinds, squares), up_to - 1)


def zones_seen(pieces: np.ndarray, *, squares: int, columns: int, royal: Sequence[int],
               zone_of: np.ndarray) -> np.ndarray:
    """The zone each side sees each position from, given by its pieces as the side to move sees them (``side_by_side``):
    a row a position, the mover's column first. A side's zone is that of the square, in its own frame, of its one
    piece of a ``royal`` kind (by number), and ``zone_of[squares]`` where it has none of them or more than one."""
    pieces = np.asarray(pieces)
    have = pieces >= 0
    numbered = np.where(have, pieces, 0).astype(np.int64)
    kind, theirs, square = numbered // (2 * squares), (numbered // squares) % 2, numbered % squares
    is_royal = have & np.isin(kind, np.asarray(royal, dtype=np.int64))
    rows = squares // max(1, columns)
    zones = np.empty((len(pieces), 2), dtype=np.uint8)
    for side in (0, 1):
        mine = is_royal & (theirs == side)
        at = square[np.arange(len(pieces)), mine.argmax(axis=1)] if pieces.shape[1] else np.zeros(len(pieces), int)
        if side == 1:
            # The other side's own frame: its back row is the mover's far row.
            at = (rows - 1 - at // columns) * columns + at % columns
        zones[:, side] = np.where(mine.sum(axis=1) == 1, np.asarray(zone_of)[at], zone_of[squares])
    return zones


def zones_where_royal_pieces_stand(some: Callable[[], Iterable[tuple[np.ndarray, ...]]], *, squares: int, columns: int,
                                   royal: Sequence[int], mirrored: bool = False) -> np.ndarray | None:
    """Zones for ``zones_seen``, of where each side's royal piece stood in the positions ``some`` gives (``side_by_side``
    pieces first in each): a zone for each square of a side's own frame a royal piece stood on, and one more for every
    other square and for a side with no one royal piece. Where ``mirrored``, a square whose image in the mirror was
    stood on has a zone of its own as well, so that the mirror takes the zones whole onto one another. None where there
    are no ``royal`` kinds, no columns, or no royal piece stood anywhere, or where there would be more zones than one
    byte numbers.

    MEASURED 15 December 2026 on 4.65 million of her positions, a layer 128 wide read in a zone for each square missed
    0.008423 of what was held back, in twelve bands 0.008682, and in none 0.009184. Against the layer read in none, each
    given as many positions as it searches in the same time (27,714 and 30,000), the one read in a zone for each square
    won 0.547 +- 0.015 a game (864 games)."""
    if not royal or not columns:
        return None
    stood, every = np.zeros(squares + 1, dtype=np.int64), np.append(np.arange(squares), squares)
    for pieces, *_rest in some():
        zones = zones_seen(pieces, squares=squares, columns=columns, royal=royal, zone_of=every)
        stood += np.bincount(zones.ravel(), minlength=squares + 1)
    on = stood[:squares] > 0
    if not on.any():
        return None
    if mirrored:
        row, column = np.divmod(np.arange(squares), columns)
        on |= on[row * columns + columns - 1 - column]
    if int(on.sum()) + 1 > np.iinfo(np.uint8).max + 1:
        return None
    beyond = int(on.sum())
    return np.append(np.where(on, np.cumsum(on) - 1, beyond), beyond).astype(np.uint8)


def _zones_read(zone_of: np.ndarray | None, royal: Sequence[int], *, squares: int, columns: int,
                mirrored: bool) -> tuple[np.ndarray, int, np.ndarray | None] | None:
    """The zones a fit may read each side's pieces in (``zone_of``, as ``zones_seen`` takes it), how many there are, and,
    ``mirrored``, the zone each one is in the mirror; None where there are no zones to read: no ``royal`` kinds, no
    columns, or zones that the mirror does not take whole onto one another."""
    if zone_of is None or not royal or not columns:
        return None
    zone_of = np.asarray(zone_of, dtype=np.uint8)
    if zone_of.shape != (squares + 1,):
        raise ValueError("a zone for each square and one more is wanted")
    count = int(zone_of.max()) + 1
    if not mirrored:
        return zone_of, count, None
    row, column = np.divmod(np.arange(squares), columns)
    seen = zone_of[row * columns + columns - 1 - column]
    image = np.full(count, -1, dtype=np.int32)
    image[zone_of[squares]] = zone_of[squares]
    for zone, there in zip(zone_of[:squares], seen, strict=True):
        if image[zone] not in (-1, there):
            logger.info("the zones are not taken whole onto one another in a mirror, so none is read")
            return None
        image[zone] = there
    return zone_of, count, np.where(image < 0, np.arange(count), image).astype(np.int32)


def _to_three_places(rows: np.ndarray) -> list[Any]:
    return np.round(np.asarray(rows, dtype=np.float64), 3).tolist()


def from_the_other_side_counted(kinds: int, squares: int, columns: int, up_to: int) -> np.ndarray:
    """``_from_the_other_side`` with no rows around the royal pieces, then the parts for how many of each kind each side
    has, read ``up_to`` numbers each (``kinds_counted``): how many of a kind the side to move has is, from the other side,
    how many the side not to move has."""
    side_kind = np.arange(2 * kinds)
    return np.concatenate([_from_the_other_side(kinds, squares, columns, None),
                           (kinds * 2 * squares + squares + 1 + (side_kind ^ 1)[:, None] * up_to
                            + np.arange(up_to)).reshape(-1)]).astype(np.int32)


def _from_the_other_side(kinds: int, squares: int, columns: int, around: int | None) -> np.ndarray:
    """For each part a position can have, the number it has as the side not to move sees it: each piece is the other
    side's, on the square that lies as far from that side's back row; how many stand is the same; and a piece as far
    from a royal piece is as far, each of them the other side's."""
    place = np.arange(kinds * 2 * squares)
    whose, square = np.divmod(place, squares)
    row, column = np.divmod(square, columns)
    seen = [(whose ^ 1) * squares + (squares // columns - 1 - row) * columns + column,
            kinds * 2 * squares + np.arange(squares + 1)]
    if around:
        which, steps = np.divmod(np.arange(kinds * 4 * around), around)
        seen.append(kinds * 2 * squares + squares + 1 + (which ^ 3) * around + steps)
    return np.concatenate(seen).astype(np.int32)


def learned_together(pieces: np.ndarray, glance: np.ndarray, slow: np.ndarray, games: np.ndarray, *,
                     kinds: Sequence[str], squares: int, columns: int, scale: float, seed: int = 0,
                     royal: Sequence[str] = (), widths: tuple[int, ...] | None = None,
                     threads: int = 1) -> Together | None:
    """How the pieces stand together, learned from what a first look (``glance``) missed of what a slower judgement
    (``slow``) found of each position: ``pieces`` its pieces as the side to move sees them (``side_by_side``), ``games``
    the game it came from. None where nothing learned foretells positions it was not fitted on better than the first
    look. Every position is read from both its sides (core/cognition/a_quick_judgement_from_slow_ones.py). Where her
    rules hold some kinds ``royal``, a layer that also weighs how far each piece stands from each side's royal pieces
    (core/agency/standing_to_what_is_kept_safe.py) is learned beside it, on the same positions with the same held back,
    and kept where it foretells those better. ``widths`` are the widths of layer tried, where not the usual ones."""
    return learned_together_from(lambda: iter([(pieces, glance, slow, games)]), kinds=kinds, squares=squares,
                                 columns=columns, scale=scale, seed=seed, royal=royal, widths=widths, threads=threads)


def learned_together_from(some: Callable[[], Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]], *,
                          kinds: Sequence[str], squares: int, columns: int, scale: float, seed: int = 0,
                          royal: Sequence[str] = (), widths: tuple[int, ...] | None = None, threads: int = 1,
                          alone: PiecesAlone | None = None, mirrored: bool = False,
                          seconds: tuple[int, ...] = (0,), zone_of: np.ndarray | None = None,
                          around: bool = True) -> Together | None:
    """``learned_together``, of positions given some at a time, as ``learned_a_block_at_a_time`` takes them: ``some``
    goes through all of them from the first, as often as it is called. ``alone``, where given, is the first look it is
    learned over in place of each position's own: what the pieces say by themselves. Then, ``mirrored``, each position
    also teaches as it stands in a mirror (core/agency/what_pieces_say_alone.py). ``seconds`` are the sizes of a second
    hidden layer tried at each width, nought for none. ``zone_of``, where her rules hold some kinds ``royal``, is the
    zone of each square in a side's own frame and one more (``zones_seen``): a layer that also reads each side's pieces
    in the zone its royal piece stands in is then fitted beside one that does not, and kept where it foretells better.
    ``around`` says whether one that weighs how far each piece stands from the royal pieces is fitted too
    (``learned_together``)."""
    from core.agency.standing_to_what_is_kept_safe import span, with_standing_parts
    from core.cognition.a_quick_judgement_from_slow_ones import WIDTHS, learned_a_block_at_a_time

    widths, kinds = widths or WIDTHS, list(kinds)
    # How many pieces stand is one more input, after every kind's: the same pieces in the same places stand
    # differently on a board that has emptied. Measured 23 November 2026 on her 74,454 positions: what her layer
    # leaves of her first look's error on positions held back, 0.700 without it and 0.687 with it.
    counted_at = len(kinds) * 2 * squares
    around_at = counted_at + squares + 1
    # How many of each kind each side has, read as parts after those: what two of a kind are worth together beside each
    # alone, which a part for each piece where it stands cannot say. A row for each number up to the most of one kind any
    # side has in what she learns from. Measured 15 December 2026 on her gathered positions, the program at 1,500
    # thousand positions a look teaching, a layer 128 wide: what it missed of positions held back, 0.020292 without and
    # 0.015115 with on 200,000, and 0.013304 and 0.011742 on a million.
    up_to = 1 + max((int(each_kind_counted(pieces, len(kinds), squares).max(initial=0)) for pieces, *_ in some()),
                    default=0)
    zoned_at = around_at + 2 * len(kinds) * up_to

    def counted(pieces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        piece_counts = (pieces >= 0).sum(axis=1)
        parts = np.full((len(pieces), pieces.shape[1] + 1), -1, dtype=np.int16 if zoned_at < 1 << 15 else np.int32)
        parts[:, :-1] = pieces
        parts[np.arange(len(pieces)), piece_counts] = counted_at + np.minimum(piece_counts, squares)
        return parts, piece_counts

    def with_kinds_counted(pieces: np.ndarray) -> np.ndarray:
        parts = counted(pieces)[0]
        return np.concatenate([parts, kinds_counted(pieces, len(kinds), squares, around_at, up_to).astype(parts.dtype)],
                              axis=1)

    image = each_part_in_a_mirror(len(kinds), squares, columns) if alone is not None and mirrored else None
    slots = [k for k, letter in enumerate(kinds) if letter in set(royal)]
    zones = _zones_read(zone_of, slots, squares=squares, columns=columns, mirrored=image is not None)

    def blocks() -> Iterator[tuple[np.ndarray | None, ...]]:
        for pieces, glance, slow, games in some():
            if alone is not None:
                glance = alone.look(pieces)
            # The number -1 of no piece is none in the mirror either.
            seen: list[np.ndarray | None] = [] if image is None else [alone.look(np.append(image, -1)[pieces])]
            if zones is not None:
                seen = (seen or [None]) + [zones_seen(pieces, squares=squares, columns=columns, royal=slots,
                                                      zone_of=zones[0])]
            yield with_kinds_counted(pieces), glance, slow, games, *seen

    # How many of each kind each side has is the same in the mirror.
    across = from_the_other_side_counted(len(kinds), squares, columns, up_to)
    # The zones' rows come after every other, the same from the other side and in the mirror: what moves a part
    # there is the zone it is read in.
    inputs = zoned_at + (0 if zones is None else zones[1] * counted_at)
    rest = np.arange(zoned_at, inputs)
    learned = learned_a_block_at_a_time(
        blocks, inputs=inputs, scale=scale, seed=seed, widths=widths, across=np.concatenate([across, rest]),
        threads=threads, image=None if image is None else np.concatenate([image, np.arange(around_at, inputs)]),
        seconds=seconds, **({} if zones is None else {"zoned": counted_at, "zoned_at": zoned_at,
                                                      "zone_image": zones[2], "zones_tried": (False, True)}))
    found = None if learned is None else Together(
        learned, kinds, squares, columns, None, across, alone is not None,
        **({"zones": zones[0], "royal": tuple(slots)} if zones is not None and learned.zoned else {}),
        kinds_counted_at=around_at, counted_up_to=up_to)
    if found is not None and zones is not None:
        logger.info("each side's pieces read in the zone its royal piece stands in as well: %s",
                    "kept, as it foretells her longer look better" if learned.zoned else "not kept")
    if not around or not slots or not columns:
        return found
    each = span(squares // columns, columns)

    def wider(pieces: np.ndarray) -> np.ndarray:
        parts, piece_counts = counted(pieces)
        return with_standing_parts(parts.astype(np.int64), piece_counts, squares=squares, columns=columns, royal=slots,
                                   at=around_at)

    across = _from_the_other_side(len(kinds), squares, columns, each)
    with_royal = learned_a_block_at_a_time(lambda: ((wider(pieces), *rest) for pieces, *rest in some()),
                                           inputs=len(across), scale=scale, seed=seed, widths=widths, across=across,
                                           threads=threads)
    if with_royal is not None and (learned is None or with_royal.held_out_after < learned.held_out_after):
        logger.info("how far each piece stands from the royal pieces foretells her longer look better: %.6f "
                    "against %s held back", with_royal.held_out_after,
                    "nothing" if learned is None else f"{learned.held_out_after:.6f}")
        return Together(with_royal, kinds, squares, columns, each, across)
    if with_royal is not None:
        logger.info("how far each piece stands from the royal pieces foretells her longer look no better: %.6f "
                    "against %.6f held back", with_royal.held_out_after, learned.held_out_after)
    return found


@dataclass
class LookedAtLonger:
    """The quiet positions her longer look searched: each one's pieces as the side to move sees them, her first
    judgement of it for that side, what the longer look found it worth for that side, and the game it came from. A
    position is quiet where a look at the takes alone leaves her first judgement as it is: what is left to learn there is
    how the pieces stand, not what is about to be taken."""

    #: The kinds in the order a position's parts count them; a kind seen later is added at the end.
    kinds: list[str] = field(default_factory=list)
    squares: int = 0
    columns: int = 0
    parts: list[np.ndarray] = field(default_factory=list)
    glance: list[float] = field(default_factory=list)
    slow: list[float] = field(default_factory=list)
    game: list[int] = field(default_factory=list)
    #: The scale her results showed her longer look's scores on, a round at a time, for the rounds whose positions are
    #: kept and no more. LIVE 26 November 2026 the file kept beside her board held 1,314,914,303 of them beside 100,000
    #: positions, doubled at every merge, and reading it back made 1.3 billion Python floats in her own process: about
    #: 40 GB, which ended her three times in twenty minutes.
    scales: list[float] = field(default_factory=list)
    #: The round of her rehearsal each position's longer look was taken in, or taken again (core/agency/
    #: looking_again_at_what_she_kept.py): the oldest are looked at again first.
    labelled: list[int] = field(default_factory=list)

    def add(self, played: dict, round_: int, rows: int, columns: int) -> None:
        """The positions of one round of her games, where her compiled search gave what is needed of them."""
        cells, statics = played.get("sample_cells"), played.get("sample_static")
        quiet, turns, scores = played.get("sample_quiet"), played.get("sample_turns"), played.get("sample_scores")
        order, games = played.get("kind_order"), played.get("sample_games") or []
        if not (cells and statics and quiet and turns and scores and order) or len({len(cells), len(statics),
                                                                                     len(quiet), len(turns),
                                                                                     len(scores)}) != 1:
            return
        squares = rows * columns
        self.squares, self.columns = squares, columns
        for letter in order:
            if letter not in self.kinds:
                self.kinds.append(letter)
        slot = np.array([self.kinds.index(letter) for letter in order], dtype=np.int64)
        results = [float(result) for _features, result in played.get("samples") or []]
        if len(results) == len(scores):
            self.scales.append(calibrated_scale(list(scores), results))
        for n, (seen, glance, settled, turn, score) in enumerate(zip(cells, statics, quiet, turns, scores, strict=True)):
            if not settled or abs(int(score)) >= 3000:
                continue
            index = np.asarray(seen, dtype=np.int64)
            kind, rest = np.divmod(index, 2 * squares)
            self.parts.append(((slot[kind] * 2 * squares) + rest).astype(np.int16))
            self.glance.append(float(glance))
            self.slow.append(float(score) if int(turn) == 0 else -float(score))
            self.game.append(round_ * 10_000 + (int(games[n]) if n < len(games) else 0))
            self.labelled.append(int(round_))
        extra = len(self.parts) - LOOKED_AT_LONGER_AT_MOST
        if extra > 0:
            del self.parts[:extra], self.glance[:extra], self.slow[:extra], self.game[:extra], self.labelled[:extra]
        del self.scales[:-_rounds_among(self.game)]

    def with_what_was_kept(self, kept: LookedAtLonger) -> LookedAtLonger:
        """This store with every position ``kept`` holds that it does not, those first, as they were kept before it:
        what is saved over what was kept never holds less of it than the latest LOOKED_AT_LONGER_AT_MOST allow. A
        position is the same where its pieces and its game are, and this store's own is kept where both hold one: a
        position looked at again holds what the later look found (core/agency/looking_again_at_what_she_kept.py). LIVE 25 November
        2026 a run that began its rehearsal afresh, its weights lost, saved its 5,531 positions over the 83,781 kept,
        and how the pieces stand together was learned again from the few."""
        if not kept.parts or (self.squares and kept.squares and kept.squares != self.squares):
            return self
        kinds = list(self.kinds) + [letter for letter in kept.kinds if letter not in self.kinds]
        span = 2 * (self.squares or kept.squares)

        mine = np.arange(len(self.kinds), dtype=np.int64)
        held = set(_named(self.parts, mine, self.game, span))
        theirs = np.array([kinds.index(letter) for letter in kept.kinds], dtype=np.int64)
        parts: list[np.ndarray] = []
        glance: list[float] = []
        slow: list[float] = []
        game: list[int] = []
        labelled: list[int] = []
        for name, p, first, longer, g, at in zip(_named(kept.parts, theirs, kept.game, span), kept.parts, kept.glance,
                                                 kept.slow, kept.game, kept.rounds_labelled(), strict=True):
            if name in held:
                continue
            slot, rest = np.divmod(p.astype(np.int64), span)
            parts.append((theirs[slot] * span + rest).astype(np.int16))
            glance.append(float(first))
            slow.append(float(longer))
            game.append(int(g))
            labelled.append(int(at))
        if not parts:
            return self
        merged = LookedAtLonger(kinds=kinds, squares=self.squares or kept.squares, columns=self.columns or kept.columns,
                                parts=parts + list(self.parts), glance=glance + list(self.glance),
                                slow=slow + list(self.slow), game=game + list(self.game),
                                scales=_carried_on(kept.scales, self.scales),
                                labelled=labelled + self.rounds_labelled())
        extra = len(merged.parts) - LOOKED_AT_LONGER_AT_MOST
        if extra > 0:
            del merged.parts[:extra], merged.glance[:extra], merged.slow[:extra], merged.game[:extra]
            del merged.labelled[:extra]
        del merged.scales[:-_rounds_among(merged.game)]
        return merged

    def rounds_labelled(self) -> list[int]:
        """The round each position's longer look was taken in: as kept, or, for a store kept before the round was, the
        round its game came from."""
        if len(self.labelled) == len(self.parts):
            return list(self.labelled)
        return [max(0, int(g) // 10_000) for g in self.game]

    def judgement(self, *, seed: int = 0, royal: Sequence[str] = (), widths: tuple[int, ...] | None = None,
                  threads: int = 1) -> dict[str, Any] | None:
        """How the pieces stand together, learned from what her first look missed of what her longer look found, as
        weights her compiled search reads; None where nothing learned yet foretells positions it was not fitted on
        better than her first look (``learned_together``)."""
        if not self.parts or not self.scales or not self.squares:
            return None
        learned = learned_together(side_by_side(self.parts), np.array(self.glance), np.array(self.slow),
                                   np.array(self.game), kinds=self.kinds, squares=self.squares, columns=self.columns,
                                   scale=float(np.median(self.scales)), seed=seed, royal=royal, widths=widths,
                                   threads=threads)
        return None if learned is None else learned.as_weights()

    def as_bytes(self) -> bytes:
        """Kept on disk as one compressed file of arrays."""
        return arrays_as_bytes(kinds=np.array(self.kinds), squares=np.array(self.squares),
                               columns=np.array(self.columns), parts=side_by_side(self.parts),
                               glance=np.array(self.glance, dtype=np.float32),
                               slow=np.array(self.slow, dtype=np.float32), game=np.array(self.game, dtype=np.int64),
                               scales=np.array(self.scales, dtype=np.float32),
                               labelled=np.array(self.rounds_labelled(), dtype=np.int64))

    @classmethod
    def from_bytes(cls, data: bytes) -> LookedAtLonger:
        held = np.load(io.BytesIO(data), allow_pickle=False)
        game = [int(x) for x in held["game"]]
        # Only the scales of the rounds kept are read as Python floats: one file kept before this held 1.3 billion.
        scales = held["scales"][-_rounds_among(game):]
        return cls(kinds=[str(k) for k in held["kinds"]], squares=int(held["squares"]), columns=int(held["columns"]),
                   parts=[row[row >= 0].astype(np.int16) for row in held["parts"]],
                   glance=[float(x) for x in held["glance"]], slow=[float(x) for x in held["slow"]],
                   game=game, scales=[float(x) for x in scales],
                   labelled=[int(x) for x in held["labelled"]] if "labelled" in held.files else [])


@dataclass
class Rehearsal:
    """Her rehearsal of one game: the weights she plays by, the positions gathered, which groups she has earned."""

    weights: Weights
    samples_x: list[np.ndarray] = field(default_factory=list)
    samples_y: list[float] = field(default_factory=list)
    earned: list[str] = field(default_factory=list)
    #: How many plies each rehearsed game ran: what tells her how long a game of this sort goes.
    lengths: list[int] = field(default_factory=list)
    rounds: int = 0
    last: dict[str, Any] = field(default_factory=dict)
    proof_labels_last_round: int = 0
    #: The kinds held to be the one the game keeps safe when these weights were fitted: what a kind is worth is worth
    #: in that game, and none where it is not known. LIVE 21 November 2026 weights fitted while she held the pawns'
    #: kind as the one kept safe valued her rooks at -16.7 and her pawns at -68.4, and were kept for every game after.
    royal: list[str] | None = None
    #: How many times each group has been tried: each try is one more chance for a group that does not help to win a
    #: match by luck, so each asks more of it.
    tries: dict[str, int] = field(default_factory=dict)
    #: Who teaches her positions now (RESULTS or HER_LONGER_LOOK). Results of games between two weak players say what
    #: a kind holds is worth and little more: measured 22 November 2026 on 141,547 positions of hers, where each piece
    #: stands added nothing to how well a fit foretold results it had not seen (log-loss 0.5294 without, 0.5295 with),
    #: and a candidate fitted to them lost its match 0.107 +- 0.048. Taught by what a search twenty times as long found
    #: each position worth, the same group was earned on its first try (0.657 +- 0.071). A longer look cannot teach
    #: what a kind holds is worth, which it reads from the weights it searches with: begun from her first guess, eight
    #: rounds of it earned nothing.
    teacher: str = RESULTS
    #: The quiet positions her longer look searched, for learning how the pieces stand together.
    looked_at_longer: LookedAtLonger = field(default_factory=LookedAtLonger)
    #: How the last judgement of how the pieces stand together that was tried foretold positions held back from it,
    #: as a part of how her first look foretold them: one before any is tried.
    together_tried_at: float = 1.0
    #: What the positions of her games came to, for learning what lies beyond her search's horizon.
    came_to: WhatGamesCameTo = field(default_factory=WhatGamesCameTo)
    #: A run of setting how she looks by trying it, under way (core/agency/how_she_looks_set_by_trying.py).
    trying_looks: dict[str, Any] | None = None
    #: Each group's pairs tested so far, its candidates against the weights she plays by, until a test decides.
    trials: dict[str, list[float]] = field(default_factory=dict)
    #: Where games in the world showed her wrong, looked at again for longer (core/agency/where_she_was_shown_wrong.py).
    shown_wrong: Any = None
    #: Her points against the world's other player at each setting of its strength she has played, and a keep of her
    #: practice on trial there (core/agency/where_her_results_vary.py).
    results_vary: dict[str, list[float]] = field(default_factory=dict)
    on_trial: dict[str, Any] | None = None
    #: Her record of the judges of her positions, and what a better one than her first look has taught her
    #: (core/agency/learning_from_a_better_one_at_a_board.py).
    better_one: Any = None


def _engine() -> Any | None:
    try:
        import aura_board_search

        return aura_board_search
    # not a failure: without the compiled search there is nothing to rehearse in, and a rehearsal is returned as it
    # was given.
    except ImportError:
        return None


def _columns(family: Family, groups: list[str]) -> list[int]:
    kinds = len(family.kinds)
    squares = family.rows * family.columns
    columns: list[int] = []
    if "worth" in groups:
        columns += list(range(kinds))
    if "moves" in groups:
        columns += list(range(kinds, 2 * kinds))
    if "turn and safety" in groups:
        columns += [2 * kinds, 2 * kinds + 1]
    if "where each stands" in groups:
        columns += list(range(2 * kinds + 2, 2 * kinds + 2 + kinds * squares))
    if "what is left to be taken" in groups:
        # What she cannot afford to lose (core/cognition/what_she_cannot_afford_to_lose.py): per kind, the pieces
        # each side leaves attacked and undefended.
        start = 2 * kinds + 2 + kinds * squares
        columns += list(range(start, start + kinds))
    if EMPTYING in groups:
        # After what lies beyond the horizon: per kind and square, the pieces standing there weighed by how far the
        # board has emptied.
        start = beyond_at(family) + 5
        columns += list(range(start, start + kinds * squares))
    return columns


def fitted(family: Family, xs: np.ndarray, ys: np.ndarray, groups: list[str]) -> Weights | None:
    """Weights fitted to positions and how their games ended, on the features of ``groups``: the logistic fit of the
    result on the features, held back toward nothing, scaled so the cheapest kind worth having is worth what the first
    guess's scale puts on reaching four squares."""
    columns = _columns(family, groups)
    if len(ys) < 50 or not columns:
        return None
    chosen = xs[:, columns]
    theta = np.zeros(len(columns))
    penalty = HELD_BACK * np.eye(len(columns))
    for _ in range(30):
        p = 1.0 / (1.0 + np.exp(-np.clip(chosen @ theta, -30, 30)))
        try:
            step = np.linalg.solve((chosen * (p * (1 - p))[:, None]).T @ chosen + penalty,
                                   chosen.T @ (p - ys) + penalty @ theta)
        # not a failure: positions too alike to fit tell her nothing yet, and no candidate is tried this round.
        except np.linalg.LinAlgError:
            return None
        theta -= step
        if float(np.abs(step).max()) < 1e-7:
            break
    full = np.zeros(xs.shape[1])
    full[columns] = theta
    letters = list(family.kinds)
    kinds = len(letters)
    positive = sorted(full[i] for i, letter in enumerate(letters) if full[i] > 0 and not family.kind(letter).royal)
    if not positive:
        return None
    scale = (PER_SQUARE * 4) / positive[0]
    squares = family.rows * family.columns
    table = full[2 * kinds + 2:2 * kinds + 2 + kinds * squares]
    exposed_at = 2 * kinds + 2 + kinds * squares
    return Weights(
        worth={letter: round(float(full[i] * scale), 1) for i, letter in enumerate(letters)},
        mobility={letter: round(float(full[kinds + i] * scale), 2) for i, letter in enumerate(letters)},
        squares=({letter: [[round(float(table[i * squares + r * family.columns + c] * scale), 1)
                            for c in range(family.columns)] for r in range(family.rows)]
                  for i, letter in enumerate(letters)} if "where each stands" in groups else {}),
        # The feature counts squares pressed against the first side as less; the search takes the weight off per square.
        royal_pressed=round(float(full[2 * kinds] * scale), 2),
        tempo=round(float(full[2 * kinds + 1] * scale), 1),
        # The feature counts the other side's exposed pieces less her own; the search takes the weight off per piece.
        exposed=({letter: round(float(full[exposed_at + i] * scale), 2) for i, letter in enumerate(letters)}
                 if "what is left to be taken" in groups and full.shape[0] >= exposed_at + kinds else {}),
        emptying=_emptying_from(full, family, scale) if EMPTYING in groups else {},
    )


def _emptying_from(full: np.ndarray, family: Family, scale: float) -> dict[str, list[list[float]]]:
    letters = list(family.kinds)
    squares = family.rows * family.columns
    at = beyond_at(family) + 5
    if full.shape[0] < at + len(letters) * squares:
        return {}
    return {letter: [[round(float(full[at + i * squares + r * family.columns + c] * scale), 1)
                      for c in range(family.columns)] for r in range(family.rows)]
            for i, letter in enumerate(letters)}


def added_to(weights: Weights, family: Family, per_feature: np.ndarray) -> Weights:
    """``weights`` with one more weight on each of a position's features added, in the units her search scores in:
    the features are what her judgement is a weighted sum of, part by part, as fitted() lays them out."""
    letters = list(family.kinds)
    kinds, squares = len(letters), family.rows * family.columns
    exposed_at = 2 * kinds + 2 + kinds * squares
    d = np.zeros(exposed_at + kinds + 5)
    d[:min(len(d), len(per_feature))] = per_feature[:len(d)]

    def table(i: int, letter: str) -> list[list[float]]:
        held = weights.squares.get(letter) or [[0.0] * family.columns for _ in range(family.rows)]
        return [[round(float(held[r][c] + d[2 * kinds + 2 + i * squares + r * family.columns + c]), 1)
                 for c in range(family.columns)] for r in range(family.rows)]

    beyond = list(weights.beyond) + [0.0] * (5 - len(weights.beyond))
    return replace(
        weights,
        worth={letter: round(float(weights.worth.get(letter, 0.0) + d[i]), 1) for i, letter in enumerate(letters)},
        mobility={letter: round(float(weights.mobility.get(letter, 0.0) + d[kinds + i]), 2)
                  for i, letter in enumerate(letters)},
        squares={letter: table(i, letter) for i, letter in enumerate(letters)},
        royal_pressed=round(float(weights.royal_pressed + d[2 * kinds]), 2),
        tempo=round(float(weights.tempo + d[2 * kinds + 1]), 1),
        exposed={letter: round(float(weights.exposed.get(letter, 0.0) + d[exposed_at + i]), 2)
                 for i, letter in enumerate(letters)},
        beyond=[round(float(b + d[exposed_at + kinds + j]), 2) for j, b in enumerate(beyond)],
    )


def _standing_where_it_stopped(played: dict, weights: Weights, family: Family) -> tuple[list[float], float]:
    """Each game's material where it stopped, first side less second, in what she holds each kind worth; and how widely
    those standings spread, the unit one is read in."""
    letters = list(family.kinds)
    standing = [sum(weights.worth.get(letter, 0.0) * float(count) for letter, count in zip(letters, counts))
                for counts in played.get("final_counts") or []]
    spread = float(np.std(standing)) if len(standing) > 1 else 0.0
    return standing, spread


def _as_a_result(standing: float, spread: float) -> float:
    """A standing read as a result between losing and winning: level is half, a spread ahead about three quarters."""
    return 1.0 / (1.0 + math.exp(-standing / spread))


def _match_scored(match: dict, weights: Weights, family: Family) -> tuple[np.ndarray, bool]:
    """A candidate's points in each game of its match, and whether they are how the games really ended. A candidate
    is kept on how its games ended wherever her model knows how a game ends: a game that stopped unfinished is no win
    for either side. Read from material where it stopped, a match rewards steering toward what her present worths
    like, not winning (suggestions of 23 November 2026). Only where she knows no way a game ends is material the one
    sign there is, and it stays."""
    results = np.array(match["results"], dtype=np.float64)
    ends_known = any(kind.royal or kind.wins_arriving for kind in family.kinds.values())
    standing, spread = _standing_where_it_stopped(match, weights, family)
    if not ends_known and spread > 0 and len(standing) == len(results):
        for game, points in enumerate(results):
            if points == 0.5:
                # The candidate played first in the even games.
                results[game] = _as_a_result(standing[game] if game % 2 == 0 else -standing[game], spread)
    return results, ends_known


def calibrated_scale(scores: list[float], results: list[float]) -> float:
    """The score that reads as about three chances in four to win: the scale on which her search's scores best foretell
    how her games ended. Her own scores, read against her own results; nothing is assumed of what a score means."""
    v = np.clip(np.asarray(scores, dtype=np.float64), -3000, 3000)
    z = np.asarray(results, dtype=np.float64)
    best, best_fit = 200.0, -math.inf
    for scale in np.geomspace(30, 3000, 60):
        p = np.clip(1.0 / (1.0 + np.exp(-v / scale)), 1e-6, 1 - 1e-6)
        fit = float(np.sum(z * np.log(p) + (1 - z) * np.log(1 - p)))
        if fit > best_fit:
            best, best_fit = float(scale), fit
    return best


def _what_her_longer_look_found(played: dict) -> list[float] | None:
    """Each sampled position read as a chance to win from what her longer look found it worth, or None where the
    games carry no such scores (a build of the compiled search from before them)."""
    scores = list(played.get("sample_scores") or [])
    results = [float(result) for _features, result in played.get("samples") or []]
    if not scores or len(scores) != len(results):
        return None
    scale = calibrated_scale(scores, results)
    return [1.0 / (1.0 + math.exp(-max(-3000.0, min(3000.0, float(v))) / scale)) for v in scores]


def _played(engine: Any, *asked: Any, longer: int = 0, **options: Any) -> tuple[dict, bool]:
    """Games of her search in her model, and whether each sampled position was also looked at ``longer`` nodes."""
    if longer:
        try:
            return engine.self_play(*asked, deep_nodes=longer, **options), True
        # not a failure: a build of the compiled search from before longer looks plays the games without them, and
        # the positions are taught by results.
        except TypeError:
            pass
    return engine.self_play(*asked, **options), False


def tried_as(group: str, teacher: str) -> str:
    """What a try of ``group`` is counted under: the group, and who taught it where that is not her results. A group
    taught by another teacher is another candidate, and the tries of the first say nothing of it. LIVE 22 November 2026
    a group tried 71 times was kept by none: its candidates taught by her longer look scored up to 0.646 +- 0.072, two
    standard errors above even, against a bar its candidates taught by results had raised to three."""
    return group if teacher == RESULTS else f"{group}, taught by {teacher}"


def _pace(engine: Any, description: str, begin: str, candidate: str, current: str, nodes: int) -> float:
    """How many positions a second her compiled search looks at with the candidate's weights, as a part of how many it
    looks at with the current ones: from the start, each timed twice by turns, the faster of each pair kept, so that
    whatever else the machine is doing counts against neither. A difference no larger than the two timings of one
    side differ by is no difference: on a busy machine, candidates that differed from her weights only in a weighted
    sum, and so ran at her pace, were timed at 0.907 and 0.982 of it."""
    looks = max(1, nodes * 10)
    timed: dict[str, list[float]] = {candidate: [], current: []}
    for _ in range(2):
        for weights in (candidate, current):
            began = time.perf_counter()
            try:
                found = engine.search(description, begin, weights, 60.0, 64, 4, looks)
            # not a failure: an engine that cannot be timed this way is taken to look at as many either way.
            except (AttributeError, TypeError, ValueError):
                return 1.0
            timed[weights].append((time.perf_counter() - began) / max(1, int(found.get("nodes", looks) or looks)))
    if not all(v > 0 and math.isfinite(v) for times in timed.values() for v in times):
        return 1.0
    pace = min(timed[current]) / min(timed[candidate])
    scatter = max(max(times) / min(times) for times in timed.values())
    return 1.0 if abs(math.log(pace)) <= math.log(scatter) else pace


#: Pairs a group's candidates are given to show themselves better or not: about an hour of her practice, and a test of
#: as many tells a gain of about one game in forty.
PAIRS_TESTED_AT_MOST = 400


def _first_looks_as_they_are_now(rehearsal: Rehearsal, family: Family, start: Position) -> None:
    """Every kept position's first look taken again with the weights she plays by now, before how the pieces stand
    together is learned from the gap between it and her longer look (core/agency/looking_again_at_what_she_kept.py).
    Left as they were where they cannot be taken again."""
    from core.agency.looking_again_at_what_she_kept import first_looks_now

    store = rehearsal.looked_at_longer
    fresh = first_looks_now(store, family, rehearsal.weights, dict(start.cells))
    if fresh is not None and len(fresh) == len(store.glance):
        store.glance = fresh


def _royal_kinds(family: Family) -> list[str]:
    """The kinds her rules hold royal: what each piece's standing to what must be kept safe is read from."""
    return [letter for letter, kind in family.kinds.items() if kind.royal]


def _with_what_she_was_shown(rehearsal: Rehearsal) -> LookedAtLonger:
    """Her practice's positions with those kept from looking again at where games in the world showed her wrong
    (core/agency/where_she_was_shown_wrong.py), under the practice store's order of kinds: what how the pieces stand
    together is learned from."""
    store, shown = rehearsal.looked_at_longer, rehearsal.shown_wrong
    if shown is None or not shown.parts or not store.squares:
        return store
    kinds = list(store.kinds) + [letter for letter in shown.kinds if letter not in store.kinds]
    span = 2 * store.squares
    slot = np.array([kinds.index(letter) for letter in shown.kinds], dtype=np.int64)
    parts = []
    for p in shown.parts:
        kind, rest = np.divmod(np.asarray(p, dtype=np.int64), span)
        parts.append((slot[kind] * span + rest).astype(np.int16))
    return LookedAtLonger(kinds=kinds, squares=store.squares, columns=store.columns, parts=[*store.parts, *parts],
                          glance=[*store.glance, *shown.glance], slow=[*store.slow, *shown.slow],
                          game=[*store.game, *shown.game], scales=list(store.scales))


def _decided(earlier: list[float], pairs: list[float]) -> tuple[str | None, list[float]]:
    """What a group's pairs so far and this round's decide (core/cognition/whether_one_way_is_better.py): "better",
    "no better", or None while they decide neither; and the pairs counted. The margin is what a test of
    PAIRS_TESTED_AT_MOST pairs can tell, two standard errors of pairs that spread as these do; undecided after as many
    is no better."""
    from core.cognition.whether_one_way_is_better import Comparison

    every = [*earlier, *pairs]
    spread = float(np.std(every)) if len(every) > 1 else 0.25
    test = Comparison(better=0.5 + 2 * (spread or 0.25) / math.sqrt(PAIRS_TESTED_AT_MOST), scores=list(earlier))
    for score in pairs:
        said = test.add(float(score))
        if said:
            return said, test.scores
    if len(test.scores) >= PAIRS_TESTED_AT_MOST:
        return "no better", test.scores
    return None, test.scores


def rehearse(family: Family, start: Position, rehearsal: Rehearsal, *, games: int = GAMES_A_ROUND,
             nodes: int = NODES_A_MOVE, seed: int = 1, endings: dict | None = None) -> Rehearsal:
    """One round: games of her search against itself in her model, their positions added to what she has, weights
    fitted on the groups earned and the next one, and kept only where they beat the weights she plays by now. Blocks
    for the round; the compiled games hold no lock of Python's, so it runs beside her in a thread."""
    engine = _engine()
    if engine is None:
        return rehearsal
    description = described(family)
    begin = placed(start)
    longer = LONGER_LOOK_NODES if rehearsal.teacher == HER_LONGER_LOOK else 0
    from core.agency.searching_by_kind import _endings_held

    known = _endings_held(engine, family, endings) if getattr(engine, "BOARD_ENDING_TEACHER", False) else ""
    try:
        played, looked_longer = _played(
            engine, description, begin, rehearsal.weights.as_json(), rehearsal.weights.as_json(),
            games, nodes, longer=longer, random_plies=RANDOM_PLIES, seed=seed, max_plies=GAME_PLIES_AT_MOST,
            **({"endings": known} if known else {}),
        )
    finally:
        if known.startswith("paged-search:"):
            engine.release_endings(known)
    certified = played.get("sample_endings") or []
    if len(certified) != len(played["samples"]):
        certified = []
    rehearsal.proof_labels_last_round = sum(value in (-1, 0, 1) for value in certified)
    taught = _what_her_longer_look_found(played) if looked_longer else None
    if looked_longer:
        rehearsal.looked_at_longer.add(played, rehearsal.rounds, family.rows, family.columns)
    # How long a game of this sort goes, from games that ended with a result: one that stopped on a repetition early, in
    # a model that cannot yet end a game, says nothing of it. LIVE 21 November 2026 such games ran a dozen plies, she
    # expected two or three more moves of her own, and gave each move a third of her clock.
    rehearsal.lengths.extend(int(n) for n, points in zip(played.get("plies", []), played.get("results", []))
                             if float(points) != 0.5)
    # A game that stopped without a result (no piece she knows must be kept safe, so none can be lost; or out of moves
    # to play) is judged by how it stood in material when it stopped. Without that, every game of a sort whose ending
    # she has not learned is level, and there is nothing to learn from: LIVE 20-21 November 2026 she played two games
    # against Stockfish and rehearsed in neither.
    standing, spread = _standing_where_it_stopped(played, rehearsal.weights, family)
    games_of = list(played.get("sample_games") or [])
    plies_of = [int(n) for n in played.get("plies", [])]
    ends_known = any(kind.royal or kind.wins_arriving for kind in family.kinds.values())
    came_to: list[float] = []
    for index, (features, result) in enumerate(played["samples"]):
        label = float(result)
        game = games_of[index] if index < len(games_of) else None
        # A game is unfinished where it ran to the most plies a game is played to (the compiled games count the last
        # ply begun, one short of it), or where her model knows no way a game ends and none could finish. Only an
        # unfinished game has its material read as an estimate of how it would have gone; one her rules ended level is
        # a draw, and is learned as one. Read from material, draws became targets of 0.791 and 0.339, teaching that
        # holding material wins where it drew (suggestions of 23 November 2026).
        ran_out = game is not None and game < len(plies_of) and plies_of[game] >= GAME_PLIES_AT_MOST - 1
        unfinished = game is not None and (ran_out or not ends_known)
        if label == 0.5 and unfinished and spread > 0 and game < len(standing):
            label = _as_a_result(standing[game], spread)
        came_to.append(label)
        if taught is not None:
            label = taught[index]
        if certified and certified[index] in (-1, 0, 1):
            label = (certified[index] + 1) / 2
        # Kept as one compact row of numbers, not a list of Python floats: a position's features as floats took 13 KB,
        # and LIVE 21 November 2026 one game's rehearsal gathered 15,820 of them.
        rehearsal.samples_x.append(np.asarray(features, dtype=np.float32))
        rehearsal.samples_y.append(label)
    # The oldest rows give way, past what practice beside her may hold. Rows are bounded by their size, not their
    # number: a row is as long as a board has squares and kinds.
    row_bytes = max(1, int(rehearsal.samples_x[-1].nbytes)) if rehearsal.samples_x else 1
    extra = len(rehearsal.samples_y) - max(1, SAMPLES_HELD_AT_MOST_BYTES // row_bytes)
    if extra > 0:
        del rehearsal.samples_x[:extra], rehearsal.samples_y[:extra]
    rehearsal.came_to.add(played, came_to, rehearsal.rounds, beyond_at(family))
    rehearsal.rounds += 1
    trying, refreshing = what_to_try(rehearsal)
    groups = [*rehearsal.earned, *([trying] if trying else [])]
    # Whether the candidate is a refit of the weighted sum, fitted afresh on its groups.
    refit = False
    if trying == TOGETHER and refreshing:
        # Learned again, it goes to its match: the layer she plays by was learned on many of the positions any of
        # them would be held back on, so how each foretells them is no fair test between the two.
        _first_looks_as_they_are_now(rehearsal, family, start)
        learned = _with_what_she_was_shown(rehearsal).judgement(seed=seed, royal=_royal_kinds(family))
        if learned is None:
            rehearsal.last = {"samples": len(rehearsal.looked_at_longer.parts), "tried": trying, "kept": False,
                              "why": "nothing learned yet foretells her longer look better than her first look"}
            return rehearsal
        candidate = replace(rehearsal.weights, learned=learned)
    elif trying == TOGETHER:
        _first_looks_as_they_are_now(rehearsal, family, start)
        learned = _with_what_she_was_shown(rehearsal).judgement(seed=seed, royal=_royal_kinds(family))
        if learned is None:
            rehearsal.last = {"samples": len(rehearsal.looked_at_longer.parts), "tried": trying, "kept": False,
                              "why": "nothing learned yet foretells her longer look better than her first look"}
            return rehearsal
        before, after = learned.get("held_out", [1.0, 1.0])
        foretells = after / before if before > 0 else 1.0
        if foretells >= rehearsal.together_tried_at:
            # Each try asks more of the next, so one no better than the last is not tried: LIVE 22 November 2026 her
            # first round between games tried one learned from 1,891 positions.
            rehearsal.last = {"samples": len(rehearsal.looked_at_longer.parts), "tried": trying, "kept": False,
                              "why": "it foretells her longer look no better than the one tried last",
                              "foretells": round(foretells, 4), "tried_at": round(rehearsal.together_tried_at, 4)}
            return rehearsal
        rehearsal.together_tried_at = foretells
        candidate = replace(rehearsal.weights, learned=learned)
    elif trying == BEYOND_THE_HORIZON:
        beyond, why = rehearsal.came_to.worth(seed=seed)
        if beyond is None:
            rehearsal.last = {"samples": len(rehearsal.came_to.result), "tried": trying, "kept": False, "why": why}
            return rehearsal
        candidate = replace(rehearsal.weights, beyond=beyond)
    elif trying == SLOW_AND_DECIDING:
        found, why = rehearsal.came_to.slow_and_deciding(seed=seed)
        if found is None:
            rehearsal.last = {"samples": len(rehearsal.came_to.result), "tried": trying, "kept": False, "why": why}
            return rehearsal
        candidate = added_to(rehearsal.weights, family, found)
    else:
        candidate = fitted(family, np.array(rehearsal.samples_x, dtype=np.float64),
                           np.array(rehearsal.samples_y, dtype=np.float64), groups)
        if candidate is not None:
            # A refit of what a weighted sum holds keeps how the pieces stand together as it was learned.
            candidate.learned = rehearsal.weights.learned
            refit = True
    if candidate is not None:
        # And how she searches with it: a judgement refitted is played with the habits it is measured against.
        candidate.habits = dict(getattr(rehearsal.weights, "habits", None) or {})
    if candidate is None:
        rehearsal.last = {"samples": len(rehearsal.samples_y), "tried": trying, "kept": False,
                          "why": "too few positions to fit"}
        return rehearsal
    theirs, mine = candidate.as_json(), rehearsal.weights.as_json()
    # Each side looks at as many positions a move as its pace affords in the same time: a judgement that slows her
    # search is judged with the time it costs, as it is in a game on a clock.
    pace = _pace(engine, description, begin, theirs, mine, nodes)
    # Each opening played twice, the candidate on each side of it: the compiled games draw their openings from the
    # seed in order and give the first side to each in turn, so the same seed with the two swapped plays the same
    # openings with the sides the other way round. A fresh opening each game left whose opening it was in the result
    # (suggestions of 23 November 2026).
    half = max(1, games // 2)
    paced = max(1, round(nodes * pace))
    try:
        ours = engine.self_play(description, begin, theirs, mine, half, paced, random_plies=RANDOM_PLIES,
                                seed=seed + 7919, nodes_per_move_b=nodes)
        swapped = engine.self_play(description, begin, mine, theirs, half, nodes, random_plies=RANDOM_PLIES,
                                   seed=seed + 7919, nodes_per_move_b=paced)
    # not a failure: a build of the compiled search from before paces gives both sides the same positions.
    except TypeError:
        pace = 1.0
        ours = engine.self_play(description, begin, theirs, mine, half, nodes, random_plies=RANDOM_PLIES,
                                seed=seed + 7919)
        swapped = engine.self_play(description, begin, mine, theirs, half, nodes, random_plies=RANDOM_PLIES,
                                   seed=seed + 7919)
    first, ends_known = _match_scored(ours, rehearsal.weights, family)
    second, _ends = _match_scored(swapped, rehearsal.weights, family)
    count = min(len(first), len(second))
    # The candidate's points over each pair of games on one opening, a pair the unit of what is measured.
    pairs = (first[:count] + (1.0 - second[:count])) / 2.0
    mean = float(pairs.mean()) if count else 0.5
    error = float(pairs.std(ddof=1) / math.sqrt(count)) if count > 1 else 1.0
    counted, tries = "a refit", 1
    if trying:
        # A refit of the groups she has, with none new to try, is no group's try.
        # What lies beyond the horizon is taught by how her games ended, whoever teaches the rest; a layer learned again
        # is a candidate of its own, its tries counted apart from the first one's.
        counted = tried_as(trying, RESULTS if trying in TAUGHT_BY_RESULTS else rehearsal.teacher)
        if refreshing:
            counted = f"{counted}, learned again"
        tries = rehearsal.tries[counted] = rehearsal.tries.get(counted, 0) + 1
    # Whether a candidate is kept is decided as its pairs come in, round after round: each round's candidate of a
    # group adds its pairs to the group's test, the latest is kept once they show the group's candidates better, and
    # the test begins again once they show them no better. A bar raised with every try asked 0.77 of a layer learned
    # again on its 200th: LIVE 27 November 2026 one scored 0.525 +- 0.060 and could not be kept, nor any after it.
    said, tested = _decided(rehearsal.trials.get(counted, []), pairs.tolist())
    kept = said == "better"
    rehearsal.trials[counted] = [] if said else tested
    rehearsal.last = {"samples": len(rehearsal.samples_y), "tried": trying, "scored": round(mean, 3),
                      "error": round(error, 3), "kept": kept, "pace": round(pace, 3),
                      "pairs_tested": len(tested), "decided": said or "not yet",
                      "scored_on": "how the games ended" if ends_known else "material where the games stopped"}
    if kept:
        # What practice keeps answers to her games against the world's other player, where her results there vary
        # (core/agency/where_her_results_vary.py).
        from core.agency.where_her_results_vary import open_a_trial

        open_a_trial(rehearsal, rehearsal.weights)
        rehearsal.weights = candidate
        rehearsal.royal = royal_kinds(family)
        if trying and trying not in rehearsal.earned:
            rehearsal.earned.append(trying)
        if refit and BEYOND_THE_HORIZON in rehearsal.earned:
            # What lies beyond the horizon is fitted with her search's score held fixed, on top of the judgement she
            # had then. A refit fits the rest without it, and what it was worth is taken up by the rest: carried over,
            # it would count twice; left earned and empty, it is never tried again. It is learned again on top of the
            # judgement now kept. LIVE 26 November 2026 refits had left it empty and earned since the 24th; put back
            # on her 474-round weights, the 147-round values scored 0.156 +- 0.075 against Stockfish at depth 7, where
            # the same weights without them scored 0.312 +- 0.077.
            rehearsal.earned.remove(BEYOND_THE_HORIZON)
    elif (rehearsal.teacher == RESULTS and trying and trying not in TAUGHT_BY_RESULTS and "worth" in rehearsal.earned
          and tries >= RESULTS_TRIED_AT_MOST):
        # What results could teach they have taught: from here her longer look teaches, on positions of its own.
        rehearsal.teacher = HER_LONGER_LOOK
        rehearsal.samples_x, rehearsal.samples_y = [], []
        rehearsal.last["teacher"] = HER_LONGER_LOOK
    logger.info("rehearsal round %d: %s", rehearsal.rounds, rehearsal.last)
    return rehearsal


def what_to_try(rehearsal: Rehearsal) -> tuple[str | None, bool]:
    """The group a round tries, and whether it is one earned before and learned again: the first not earned, in order,
    until how the pieces stand together is earned; after it, every group not earned and that one take turns. An earned group
    was never fitted again, and her positions go on growing: LIVE 23 November 2026 her layer had been learned once, and
    her record held 74,454 positions her longer look had searched."""
    unearned = [group for group in GROUPS if group not in rehearsal.earned]
    # Groups before how the pieces stand together are earned in order; after it, every group not earned takes its
    # turn with the others, so none that keeps losing stops the rest being tried.
    if TOGETHER not in rehearsal.earned:
        return (unearned[0] if unearned else None), False
    turns = [*unearned, TOGETHER]
    trying = turns[rehearsal.rounds % len(turns)]
    return trying, trying == TOGETHER


def a_first_rehearsal(family: Family) -> Rehearsal:
    return Rehearsal(weights=first_weights(family), royal=royal_kinds(family))


def royal_kinds(family: Family) -> list[str]:
    """The kinds the game keeps safe, as she holds the game now."""
    return sorted(letter for letter, kind in family.kinds.items() if kind.royal)
