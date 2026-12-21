"""What a small ending comes to: a board with few pieces left, worked out to the end under the rules she holds.

With few pieces on a board, every placement of them can be listed (three on a board of 64 squares is half a million
situations), and the general working-out of a small world (core/cognition/what_a_small_world_comes_to.py) settles
each: won for her, lost, or neither, and in how many turns under best play on both sides. What each move leads to is
what her rules say; the ends are the ones her rules give (a side with no move, a piece that wins by arriving). A take,
or a piece that becomes another, leads into an ending of other pieces, which is listed and worked out with it.

An ending rests only on the board, on how a side with no move fares, and on the rules of the kinds in it, so a change
to her rules for any other kind leaves it worked out. Nothing here knows a game: an ending is a list of pieces by side
and kind, a situation a placement of them.

Measured 23 November 2026 under the rules of chess held as a test's reference: the royal and the strongest piece
against a lone royal took 48 s and 417 MB at most to work out, every one of its situations with the stronger side to
move came out won, and the longest took 19 turns, the longest such ending known (ten moves).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import lzma
import math
import os
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from typing import Any, BinaryIO, Literal

import numpy as np

logger = logging.getLogger("Aura.WhatASmallEndingComesTo")

__all__ = ["Ending", "an_ending_worked_out", "endings_as_bytes", "endings_from_bytes", "endings_worth_working_out",
           "rules_of_the_ending", "seen_from_the_other_side", "the_ending_of", "what_it_leads_into", "worked_to_the_end"]

Piece = tuple[int, str]
EndingLayout = Literal["geometry-blocks-v1", "distinct-geometry-v2", "dense-v1"]
_ENDING_SOLVES = itertools.count()


def the_ending_of(position: Any) -> tuple[Piece, ...]:
    """The pieces a situation has, by side and kind, in a fixed order: which ending it belongs to."""
    return tuple(sorted(position.cells.values()))


def _reachable_kinds(family: Any, pieces: tuple[Piece, ...]) -> dict[str, tuple[str, ...]]:
    pending = [kind for _, kind in pieces]
    kinds: dict[str, tuple[str, ...]] = {}
    while pending:
        letter = pending.pop()
        if letter not in kinds:
            kinds[letter] = family.kind(letter).becomes
            pending.extend(kinds[letter])
    return kinds


def rules_of_the_ending(family: Any, pieces: tuple[Piece, ...]) -> str:
    """What an ending rests on, as a short name: the board, how a side with no move fares, and how its kinds go."""
    from core.agency.searching_by_kind import described

    held = json.loads(described(family))
    # Its kinds and every kind they may become: a piece that becomes another leads into an ending of that kind.
    kinds = _reachable_kinds(family, pieces)
    rested = {key: value for key, value in held.items() if key != "kinds"}
    rested["kinds"] = [kind for kind in held.get("kinds", []) if str(kind.get("letter")) in kinds]
    rested["unmoved_home_rows"] = [row for row in rested["unmoved_home_rows"] if row[1] in kinds]
    if rested["unmoved_home_rows"]:
        rested["placement_scope"] = "inferred-directional-origins"
    return hashlib.sha1(json.dumps(rested, sort_keys=True).encode()).hexdigest()[:16]


def _placed(cells: dict, pieces: tuple[Piece, ...], columns: int) -> tuple[int, ...] | None:
    """Where each of ``pieces`` stands, each square as one number, pieces alike in rising order: one name for one
    placement."""
    by_piece: dict[Piece, list[int]] = {}
    for (row, column), held in cells.items():
        by_piece.setdefault(held, []).append(row * columns + column)
    flat: list[int] = []
    for piece, alike in itertools.groupby(pieces):
        have = sorted(by_piece.get(piece, []))
        if len(have) != len(list(alike)):
            return None
        flat.extend(have)
    return tuple(flat)


def _index_of(flat: tuple[int, ...], turn: int, squares: int) -> int:
    index = 0
    for at in flat:
        index = index * squares + at
    return index * 2 + turn


@dataclass
class Ending:
    """One ending worked out, for every placement of its pieces and either side to move: above nought, won for her
    (the first side) in that many turns less one; below nought, lost in that many less one; nought, neither."""

    pieces: tuple[Piece, ...]
    rows: int
    columns: int
    rules: str
    values: np.ndarray = field(repr=False)
    #: Whether every situation that can follow was listed. A situation past what was listed is worked out as
    #: neither, which is no answer; an ending not wholly worked out is not used (suggestions of 23 November 2026).
    complete: bool = False
    paged_values: Any = field(default=None, repr=False)
    page_digests: tuple[bytes, ...] = field(default=(), repr=False)
    verified_body_sha256: str | None = None
    verified_dense_scope: str | None = None
    #: The order its placements are named by, where that is not the order of ``pieces``: worked out under an account
    #: that calls its kinds otherwise (core/agency/endings_under_other_names.py).
    named_by: tuple[Piece, ...] = ()
    #: The account of the game's rules it was worked out under, as the compiled search reads one; "" where not kept.
    worked_under: str = field(default="", repr=False)
    #: The bytes it is kept as and what it held when it was packed so, once it has been read back or packed.
    _kept_as: tuple[bytes, np.ndarray, tuple[Any, ...]] | None = field(default=None, init=False, repr=False, compare=False)

    def _said_of_it(self) -> tuple[Any, ...]:
        """All it is kept with besides its values."""
        return self.pieces, self.rows, self.columns, self.rules, self.complete, self.worked_under

    def value_of(self, position: Any) -> int | None:
        """What a situation of this ending comes to for her; None where it is not of this ending."""
        if not self.complete or the_ending_of(position) != self.pieces:
            return None
        flat = _placed(position.cells, self.named_by or self.pieces, self.columns)
        if flat is None:
            return None
        address = _index_of(flat, position.turn, self.rows * self.columns)
        if (compact := self.compact_buffer()) is not None:
            return compact.value_at(address)
        return int(self.values[address])

    def compact_buffer(self) -> Any | None:
        """Return the native index and values that own this compact table."""
        if self.paged_values is not None:
            return self.paged_values
        base = self.values.base
        owner = base.obj if isinstance(base, memoryview) else base
        return owner if getattr(owner, "compact", False) is True else None

    def native_values(self, engine: Any) -> Any:
        """Pass a whole frozen native array by reference when the engine supports it."""
        if self.paged_values is not None:
            return self.paged_values
        base = self.values.base
        owner = base.obj if isinstance(base, memoryview) else base
        if isinstance(owner, getattr(engine, "EndingValueBuffer", ())):
            original = np.frombuffer(owner, dtype="<i2")
            if (original.shape == self.values.shape and original.strides == self.values.strides
                    and original.dtype == self.values.dtype and np.shares_memory(original, self.values)):
                return owner
        return np.ascontiguousarray(self.values, dtype="<i2").tobytes()

    def as_bytes(self) -> bytes:
        """Kept packed (lzma): the royal and the strongest piece against a lone royal, 1 MB as it stands, keeps in
        64 KB, and an ending of four pieces in a few MB where it stands at 67 (measured 3 December 2026).

        An ending worked out does not change, and is packed once. LIVE 20 December 2026 her game ended at 23:47:34 and
        she said so at 23:50:45: the 33 endings she keeps were packed again from the beginning, for the bytes they had
        been read from. MEASURED 21 December on a copy of them, 183 s."""
        if self.paged_values is not None:
            raise ValueError("an indexed file must be retained with its proof manifest")
        if self._kept_as is not None and self._kept_as[1] is self.values and self._kept_as[2] == self._said_of_it():
            return self._kept_as[0]
        values = np.ascontiguousarray(self.values, dtype="<i2")
        info = {"pieces": self.pieces, "rows": self.rows, "columns": self.columns,
                "rules": self.rules, "complete": self.complete, "packed": "lzma",
                "values_sha256": hashlib.sha256(memoryview(values)).hexdigest(), "worked_under": self.worked_under}
        if (compact := self.compact_buffer()) is not None:
            description = compact.compact_rules()
            schema = compact.compact_schema() if hasattr(compact, "compact_schema") else "geometry-blocks-v1"
            info.update(compact_rules=description, stored_bytes=values.nbytes, compact_schema=schema,
                        compact_scope_sha256=hashlib.sha256(description.encode()).hexdigest())
        head = json.dumps(info).encode()
        packed = len(head).to_bytes(4, "big") + head + lzma.compress(memoryview(values))
        if self.complete and not self.values.flags.writeable:
            self._kept_as = (packed, self.values, self._said_of_it())
        return packed

    @classmethod
    def from_indexed_file(
        cls, family: Any, pieces: tuple[Piece, ...], data: BinaryIO, *, schema: EndingLayout,
        body_sha256: str, rule_sha256: str, stored_bytes: int,
    ) -> Ending:
        """Open the body of an already verified proof scoped to this exact rule description."""
        from core.agency.searching_by_kind import _compiled, described

        engine = _compiled()
        if not hasattr(engine, "paged_ending") or schema not in {"geometry-blocks-v1", "distinct-geometry-v2", "dense-v1"}:
            raise ValueError("this build cannot open the retained ending layout")
        if type(stored_bytes) is not int or not 0 < stored_bytes <= 1 << 33:
            raise ValueError("the ending body is outside the retained size limit")
        if pieces != tuple(sorted(pieces)):
            raise ValueError("ending material must be in its declared index order")
        description = described(family)
        if hashlib.sha256(description.encode()).hexdigest() != rule_sha256:
            raise ValueError("the retained proof belongs to a different rule description")
        body = hashlib.sha256()
        hashes = []
        data.seek(0)
        remaining = stored_bytes
        while remaining:
            expected = min(engine.ENDING_PAGE_BYTES, remaining)
            block = data.read(expected)
            if len(block) != expected:
                raise ValueError("the retained ending body is truncated")
            body.update(block)
            hashes.append(hashlib.sha256(block).digest())
            remaining -= len(block)
        if data.read(1) or body.hexdigest() != body_sha256:
            raise ValueError("the retained ending body does not match the supplied digest")
        layout = None if schema == "dense-v1" else schema
        paged = engine.paged_ending(description, list(pieces), data.fileno(), hashes, compact_schema=layout)
        return cls(pieces, family.rows, family.columns, rules_of_the_ending(family, pieces),
                   np.empty(0, dtype=np.int16), complete=True, paged_values=paged, page_digests=tuple(hashes),
                   verified_body_sha256=body_sha256, verified_dense_scope=rule_sha256 if layout is None else None)

    @classmethod
    def from_bytes(cls, data: bytes | memoryview) -> Ending | None:
        try:
            size = int.from_bytes(data[:4], "big")
            if not 0 < size <= min(len(data) - 4, 1 << 20):
                return None
            head = json.loads(bytes(data[4:4 + size]))
            pieces = tuple((int(s), str(k)) for s, k in head["pieces"])
            rows, columns = int(head["rows"]), int(head["columns"])
            complete = head.get("complete", False)
            if (not 0 < len(pieces) <= 8 or rows <= 0 or columns <= 0 or type(complete) is not bool
                    or head.get("packed") not in (None, "lzma")):
                return None
            capacity = (rows * columns) ** len(pieces) * 4
            description = head.get("compact_rules")
            compact_schema = head.get("compact_schema")
            if description is not None:
                if (compact_schema not in {"geometry-blocks-v1", "distinct-geometry-v2"} or not complete
                        or not isinstance(description, str) or len(description) > 100_000
                        or hashlib.sha256(description.encode()).hexdigest() != head.get("compact_scope_sha256")):
                    return None
                observed = json.loads(description)
                if (observed.get("rows"), observed.get("columns")) != (rows, columns):
                    return None
                stored = head.get("stored_bytes")
                if type(stored) is not int or not 0 < stored <= capacity:
                    return None
                capacity = stored
            if capacity > 1 << 33:
                return None
            body = data[4 + size:]
            # Kept before it was packed, an ending's values stand as they are.
            if head.get("packed") == "lzma":
                packed = lzma.LZMADecompressor()
                body = packed.decompress(body, max_length=capacity + 1)
                if not packed.eof or packed.unused_data:
                    return None
            elif isinstance(body, memoryview):
                body = bytes(body)
            if len(body) != capacity and (complete or body):
                return None
            digest = head.get("values_sha256")
            if digest is not None and digest != hashlib.sha256(body).hexdigest():
                return None
            if description is not None:
                from core.agency.searching_by_kind import _compiled

                engine = _compiled()
                if digest is None or engine is None or not hasattr(engine, "restore_compact_ending"):
                    return None
                options = {"distinct": True} if compact_schema == "distinct-geometry-v2" else {}
                body = engine.restore_compact_ending(description, list(pieces), body, **options)
            read = cls(pieces=pieces, rows=rows, columns=columns, rules=str(head["rules"]),
                       values=np.frombuffer(body, dtype="<i2"), complete=complete,
                       worked_under=str(head.get("worked_under") or ""))
            if complete and digest is not None and head.get("packed") == "lzma" and not read.values.flags.writeable:
                read._kept_as = (bytes(data), read.values, read._said_of_it())
            return read
        # not a failure: nothing kept, or nothing readable, is an ending not worked out.
        except (ValueError, KeyError, TypeError, AttributeError, EOFError, OSError, lzma.LZMAError):
            return None


def what_it_leads_into(family: Any, pieces: tuple[Piece, ...]) -> list[tuple[Piece, ...]]:
    """The endings a move from ``pieces`` can lead into: one piece fewer where a piece is taken (a royal piece is never
    taken where a family has one, since no move may leave it attacked), a piece that becomes another, or both in the one
    move; and for a kind that takes again in the same move, as many fewer as it could take."""
    royal = {letter for letter, kind in family.kinds.items() if kind.royal}
    out: set[tuple[Piece, ...]] = set()
    for at, (side, letter) in enumerate(pieces):
        kind = family.kinds[letter]
        others = pieces[:at] + pieces[at + 1:]
        takeable = [i for i, (owner, other) in enumerate(others) if owner != side and other not in royal]
        for taken in range(min(len(takeable), len(takeable) if kind.takes_again else 1) + 1):
            for gone in itertools.combinations(takeable, taken):
                left = tuple(piece for i, piece in enumerate(others) if i not in gone)
                out.update(tuple(sorted((*left, (side, now)))) for now in (letter, *kind.becomes))
    out.discard(tuple(sorted(pieces)))
    return sorted(out, key=lambda e: (len(e), e))


def seen_from_the_other_side(ending: Ending) -> Ending:
    """The same ending with the two sides' pieces changed over, read from ``ending`` and not worked out again.

    Every way a piece goes is written as its own side faces, so turning the board round and changing the sides over
    changes no rule: a placement then comes to what its image comes to, with the sign turned. The values are the ones
    held, read from the far corner back, each piece from its image's place, with the other side to move."""
    pieces = tuple(sorted((1 - side, kind) for side, kind in ending.pieces))
    squares = ending.rows * ending.columns
    if not ending.complete:
        return Ending(pieces, ending.rows, ending.columns, ending.rules, np.empty(0, dtype=np.int16))
    from_place: list[int] = []
    for (side, kind), alike in itertools.groupby(pieces):
        # Pieces alike are named in rising order, and turned round the last of them is the first.
        places = [i for i, piece in enumerate(ending.pieces) if piece == (1 - side, kind)]
        from_place.extend(reversed(places[:len(list(alike))]))
    laid_out = ending.values.reshape((squares,) * len(pieces) + (2,))
    turned = np.flip(laid_out.transpose((*from_place, len(pieces))))
    return Ending(pieces=pieces, rows=ending.rows, columns=ending.columns, rules=ending.rules,
                  values=np.negative(turned).reshape(-1), complete=ending.complete, worked_under=ending.worked_under)


def _worked_out_compiled(engine: Any, family: Any, pieces: tuple[Piece, ...], seconds: float | None,
                         held: dict[tuple, Ending], *, workers: int = 1,
                         compact: bool = False, distinct: bool = False,
                         working_bytes: int | None = None, control: Any = None) -> Ending | None:
    """The ending worked out by the compiled working-out, after every ending it leads into; None where any of them
    could not be."""
    from core.agency.searching_by_kind import described

    rows, columns = family.rows, family.columns
    wide = distinct and working_bytes is not None and getattr(engine, "ENDGAME_WIDE_ADDRESS", False)
    if (rows * columns) ** len(pieces) * 2 > 1 << 31 and not wide:
        return None
    deadline = None if seconds is None else time.monotonic() + seconds

    # A recursive capture solve may retain several immutable arrays before
    # the original material can start. Charge the increase to this request.
    def retained_bytes() -> int:
        return sum(ending.values.nbytes for ending in held.values() if ending.complete)

    before = retained_bytes() if working_bytes is not None else 0

    def room() -> int | None:
        return None if working_bytes is None else max(0, working_bytes - (retained_bytes() - before))

    def remaining() -> float | None:
        return None if deadline is None else max(0.0, deadline - time.monotonic())

    def incomplete() -> Ending:
        return Ending(pieces, rows, columns, rules_of_the_ending(family, pieces),
                      np.empty(0, dtype=np.int16))

    leads_into = what_it_leads_into(family, pieces)
    for into in leads_into:
        available = remaining()
        work = room()
        if (available == 0 or work == 0 or getattr(control, "cancelled", False)
                or not an_ending_worked_out(family, into, seconds=available, held=held,
                                                      workers=workers, compact=compact, distinct=distinct,
                                                      working_bytes=work, control=control).complete):
            return incomplete()
    available = remaining()
    work = room()
    if available == 0 or work == 0:
        return incomplete()
    description = described(family)
    into = [held[e] for e in leads_into]
    key = ""
    release = getattr(engine, "release_endings", None)
    if into:
        key = hashlib.sha1(json.dumps([[list(map(list, e.pieces)), e.rules] for e in into]).encode()).hexdigest()
        if release is not None:
            key = f"retrograde:{next(_ENDING_SOLVES)}:{key}"
        engine.hold_endings(description, key, [([(int(side), str(kind)) for side, kind in e.named_by or e.pieces],
                                            e.rows, e.columns, e.native_values(engine)) for e in into])
    try:
        available = remaining()
        if available == 0:
            return incomplete()
        native_values = getattr(engine, "ENDGAME_NATIVE_VALUES", False)
        options: dict[str, Any] = {"copy_values": False} if native_values else {}
        if compact and getattr(engine, "restore_compact_ending", None) is not None:
            options["compact"] = True
            if distinct and hasattr(engine.EndingValueBuffer, "compact_schema"):
                options["distinct"] = True
        if work is not None and getattr(engine, "ENDGAME_WIDE_ADDRESS", False):
            options["working_bytes"] = work
        if control is not None and hasattr(engine, "EndingControl"):
            options["control"] = control
        if workers > 1 and getattr(engine, "ENDGAME_PARALLEL", False):
            options["workers"] = workers
        values, listed, passes, complete, missing = engine.work_out_ending(
            description, [(int(side), str(kind)) for side, kind in pieces], key,
            available if available is not None else 3600.0, **options)
    finally:
        if key and release is not None:
            release(key)
    if not complete or missing:
        logger.info("ending %s still open after %d listed positions and %d passes; %d missing transitions",
                    pieces, listed, passes, missing)
        return incomplete()
    solved = Ending(pieces=pieces, rows=rows, columns=columns, rules=rules_of_the_ending(family, pieces),
                    values=np.frombuffer(values if native_values else bytes(values), dtype="<i2"),
                    complete=True, worked_under=description)
    logger.info("worked out the ending %s back from its ends: %d situations listed in %d passes",
                pieces, listed, passes)
    return solved


def _stands(ending: Ending | None, family: Any) -> Ending | None:
    """``ending`` where it was worked out whole, on this board, under the rules ``family`` holds for its kinds."""
    if ending is None or not ending.complete or (ending.rows, ending.columns) != (family.rows, family.columns):
        return None
    if (compact := ending.compact_buffer()) is not None:
        from core.agency.searching_by_kind import described

        description = described(family)
        if ending.verified_dense_scope is not None:
            if ending.verified_dense_scope != hashlib.sha256(description.encode()).hexdigest():
                return None
        elif compact.compact_rules() != description:
            return None
    return ending if ending.rules == rules_of_the_ending(family, ending.pieces) else None


def an_ending_worked_out(family: Any, pieces: tuple[Piece, ...], *, seconds: float | None = None,
                         held: dict[tuple, Ending] | None = None, workers: int = 1,
                         compact: bool = False, distinct: bool = False,
                         working_bytes: int | None = None, control: Any = None) -> Ending:
    """Every placement of ``pieces`` (side, kind) under ``family``, with every ending a move from them leads into,
    worked out back from the ends.

    Where the compiled search is built, by its working-out (``work_out_ending``): each situation named by its number
    alone, a placement no game reaches never listed, no move between situations kept, and each pass settling the
    situations one ply further from an end than the passes before it settled. Measured 3 December 2026 on the royal and
    the strongest piece against a lone royal: 4.1 s and 46 MB for the whole process, against 54 s and 446 MB by listing
    every situation by name with every move between them, and the same value in all 524,288 situations. Each ending it
    leads into is worked out first and added to ``held``, the smallest first; one already there, worked out whole under
    the rules ``family`` holds for it now, is read and not worked out again, and so is the same ending with the sides
    changed over."""
    from core.agency.searching_by_kind import _compiled

    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("an ending may use between one and eight workers")
    if working_bytes is not None and (type(working_bytes) is not int or working_bytes < 1):
        raise ValueError("an ending needs a positive working-storage budget")
    pieces = tuple(sorted(pieces))
    held = {} if held is None else held
    if (here := _stands(held.get(pieces), family)) is not None:
        return here
    if getattr(control, "cancelled", False):
        return Ending(pieces, family.rows, family.columns, rules_of_the_ending(family, pieces),
                      np.empty(0, dtype=np.int16))
    engine = _compiled()
    if hasattr(engine, "paged_ending") and (seconds is None or seconds > 0):
        from core.agency.retained_ending_proofs import retained_endings

        checking_started = time.monotonic()
        if (retained := _stands(retained_endings(family, pieces=pieces).get(pieces), family)) is not None:
            held[pieces] = retained
            return retained
        if seconds is not None:
            seconds = max(0.0, seconds - (time.monotonic() - checking_started))
    other_pieces = tuple(sorted((1 - side, kind) for side, kind in pieces))
    homes = _ending_home_rows(family, pieces)
    if (theirs := _stands(held.get(other_pieces), family)) is not None:
        their_homes = _ending_home_rows(family, other_pieces)
        mirrored = {(1 - side, kind): family.rows - 1 - row for (side, kind), row in their_homes.items()}
        if (mirrored == homes and theirs.compact_buffer() is None
                and (working_bytes is None or theirs.values.nbytes <= working_bytes)):
            held[pieces] = seen_from_the_other_side(theirs)
            return held[pieces]
    if engine is not None:
        try:
            TopologicalSorter(_reachable_kinds(family, pieces)).prepare()
        except CycleError:
            # A cycle between material classes needs a joint transition
            # graph. No member can be treated as a solved dependency.
            engine = None
    if (engine is not None and not _needs_passing_state(family, pieces) and hasattr(engine, "work_out_ending")
            and (not homes or getattr(engine, "ENDGAME_DIRECTIONAL_ORIGINS", False))):
        solved = _worked_out_compiled(engine, family, pieces, seconds, held, workers=workers,
                                      compact=compact or distinct, distinct=distinct,
                                      working_bytes=working_bytes, control=control)
        if solved is not None:
            held[pieces] = solved
            return solved
    solved = _an_ending_worked_out_by_listing(family, pieces, seconds=seconds,
                                             working_bytes=working_bytes, control=control)
    held[pieces] = solved
    return solved


def _needs_passing_state(family: Any, pieces: tuple[Piece, ...]) -> bool:
    """Test whether a move can supply a transient capture right to the opponent."""
    crossings = {side for side, kind in pieces if any(step.leaves_passable for step in family.kind(kind).steps)}
    return any(1 - side in crossings and any(step.takes_in_passing for step in family.kind(kind).steps)
               for side, kind in pieces)


def _ending_home_rows(family: Any, pieces: tuple[Piece, ...]) -> dict[Piece, int]:
    from core.agency.pieces_by_their_kind import infer_unmoved_home_rows

    ranks = infer_unmoved_home_rows(family)
    return {piece: ranks[piece] for piece in pieces if piece in ranks}


def _an_ending_worked_out_by_listing(family: Any, pieces: tuple[Piece, ...], *, seconds: float | None = None,
                                    working_bytes: int | None = None, control: Any = None) -> Ending:
    """Every placement of ``pieces`` (side, kind) under ``family``, with every ending a move from them leads into,
    worked out back from the ends by listing every situation by name with every move between them."""
    from core.agency.pieces_by_their_kind import (
        FIRST,
        Position,
        after,
        in_check,
        moves,
        outcome,
        with_turn,
    )
    from core.cognition.distinct_placements import distinct_placements
    from core.cognition.what_a_small_world_comes_to import AGAINST, HERS, worked_out

    rows, columns = family.rows, family.columns
    squares = rows * columns
    pieces = tuple(sorted(pieces))
    room = squares ** len(pieces) * 2
    rules = rules_of_the_ending(family, pieces)
    if room * 2 > (working_bytes if working_bytes is not None else 128 * 1024**2):
        return Ending(pieces, rows, columns, rules, np.empty(0, dtype=np.int16))
    started = time.monotonic()
    timed_out = False
    every = [(r, c) for r in range(rows) for c in range(columns)]
    groups = tuple(len(list(alike)) for _piece, alike in itertools.groupby(pieces))
    legal_of: dict[int, list] = {}
    homes = _ending_home_rows(family, pieces)
    placement_rules = replace(family, count_to_draw=0, repeats_to_draw=0)

    def starts() -> Iterator[Position]:
        nonlocal timed_out
        for index, placed in enumerate(distinct_placements(tuple(range(squares)), groups)):
            if index % 1024 == 0 and (getattr(control, "cancelled", False)
                                      or (seconds is not None and time.monotonic() - started >= seconds)):
                timed_out = True
                return
            cells = {every[at]: piece for at, piece in zip(placed, pieces, strict=True)}
            if any((row < homes[piece] if piece[0] == FIRST else row > homes[piece])
                   for (row, _), piece in cells.items() if piece in homes):
                continue
            if len({side for (row, _), (side, kind) in cells.items()
                    if family.kinds[kind].wins_arriving and row == (rows - 1 if side == FIRST else 0)}) == 2:
                continue  # both sides have won by arriving: the game was over at the first, and no game reaches it
            for turn in (0, 1):
                unmoved = frozenset(square for square, piece in cells.items() if homes.get(piece) == square[0])
                position = Position(cells=cells, turn=turn, unmoved=unmoved)
                # A side whose royal piece stands attacked on the other side's turn: no game reaches it.
                if not in_check(family, with_turn(position, 1 - turn)):
                    yield position

    # Each situation named by one number: which ending, then where in it. No ending a move leads into has more
    # pieces than this one, so each fits in the room this one takes.
    endings: dict[tuple, int] = {pieces: 0}

    def name_of(position: Any) -> tuple[int, frozenset, tuple | None]:
        ending = the_ending_of(position)
        which = endings.setdefault(ending, len(endings))
        address = which * room + _index_of(_placed(position.cells, ending, columns), position.turn, squares)
        return address, position.unmoved, position.passable

    def end_of(position: Any) -> float | None:
        legal = moves(family, position)
        ended = outcome(placement_rules, position, legal)
        if ended.startswith("won:"):
            return 1.0 if int(ended.split(":")[1]) == FIRST else -1.0
        if ended:
            return 0.0
        legal_of[id(position)] = legal
        return None

    def next_of(position: Any) -> list[tuple[Any, Position]]:
        legal = legal_of.pop(id(position), None) or moves(family, position)
        return [(move, replace(after(family, position, move), count=0, seen=())) for move in legal]

    worked = worked_out(starts(), next_of, end_of, lambda p: HERS if p.turn == FIRST else AGAINST,
                        name_of=name_of, most=min(room * 4, 1_000_000), seconds=seconds, keep=False)
    if timed_out or not worked.complete or getattr(control, "cancelled", False):
        logger.info("ending %s still open after listing %d positions", pieces, len(worked))
        return Ending(pieces, rows, columns, rules, np.empty(0, dtype=np.int16))
    values = np.zeros(room, dtype=np.int16)
    for (name, _unmoved, passable), index in worked.names.items():
        if name < room and passable is None:
            forced = int(worked.forced[index])
            values[name] = forced * (int(worked.turns[index]) + 1) if forced else 0
    solved = Ending(pieces=pieces, rows=rows, columns=columns, rules=rules,
                    values=values, complete=True)
    logger.info("worked out the ending %s to the end: %d situations listed", pieces, len(worked))
    return solved


def endings_as_bytes(endings: dict[tuple, Ending]) -> bytes:
    """Every ending worked out, one after another, each led by its length."""
    records = []
    for ending in endings.values():
        if not ending.complete or ending.paged_values is not None:
            continue
        held = ending.as_bytes()
        records.extend((len(held).to_bytes(8, "big"), held))
    return b"".join(records)


def endings_from_bytes(data: bytes | None) -> dict[tuple, Ending]:
    endings: dict[tuple, Ending] = {}
    if not data:
        return endings
    packed = memoryview(data)
    each: list[memoryview] = []
    at = 0
    while at + 8 <= len(packed):
        size = int.from_bytes(packed[at:at + 8], "big")
        at += 8
        if not 0 < size <= len(packed) - at:
            break
        each.append(packed[at:at + size])
        at += size
    # Side by side: they are read back as she sits down to a game, and unpacking holds no lock.
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1, thread_name_prefix="endings-read") as pool:
        for ending in pool.map(Ending.from_bytes, each):
            if ending is not None:
                endings[ending.pieces] = ending
    return endings


ENDING_PRACTICE_MAX_PIECES = 8
_ENDING_CANDIDATES_PER_TIER = 512


def _material_subsets(inventory: Counter[Piece], size: int) -> Iterator[tuple[Piece, ...]]:
    """Choose from a multiset without visiting permutations of identical pieces."""
    if size == 0:
        yield ()
        return
    if size > inventory.total():
        return
    piece, count = next(iter(inventory.items()))
    rest = inventory.copy()
    del rest[piece]
    for used in range(min(size, count), max(0, size - rest.total()) - 1, -1):
        for tail in _material_subsets(rest, size - used):
            yield (piece,) * used + tail


def endings_worth_working_out(
    rules: Any, *, through: int = 3, demand: Counter[tuple[Piece, ...]] | None = None,
) -> list[tuple[Piece, ...]]:
    """Build bounded material tiers from the board's declared kinds and actual observations."""
    from core.agency.searching_by_kind import _reached_on_empty

    demand = demand or Counter()
    family = rules.family(unseen_go_every_way=True)
    began = Counter(rules.start.values())
    required = Counter({piece: count for piece, count in began.items() if rules.royal(piece[1])})
    if not required and family.no_move_unattacked == "draw" and not any(kind.wins_arriving for kind in family.kinds.values()):
        return []
    extras = began - required
    merit = {kind: _reached_on_empty(family, kind) for _, kind in began}
    ordered = Counter(dict(sorted(extras.items(), key=lambda item: (-merit[item[0][1]], item[0]))))
    fixed = tuple(required.elements())
    through = min(through, ENDING_PRACTICE_MAX_PIECES, family.rows * family.columns)
    tiers = []
    for size in range(max(2, len(fixed) + 1), through + 1):
        tier = {
            tuple(sorted((*fixed, *pieces)))
            for pieces in itertools.islice(_material_subsets(ordered, size - len(fixed)), _ENDING_CANDIDATES_PER_TIER)
        }
        for pieces in demand:
            if (len(pieces) == size and all(side in (0, 1) and kind in family.kinds for side, kind in pieces)
                    and required <= Counter(pieces)):
                tier.add(pieces)
        tiers.extend(sorted(tier, key=lambda pieces: (
            -demand[pieces], -sum(merit.get(kind, 0) for _, kind in pieces), pieces,
        )))
    return tiers


def ending_dependency_utility(
    family: Any, candidates: list[tuple[Piece, ...]], downstream: list[tuple[Piece, ...]],
) -> dict[tuple[Piece, ...], Fraction]:
    """Rank potential boundary coverage per placement using the declared move rules."""
    eligible = set(candidates)
    uses = Counter(
        material for target in set(downstream) for material in what_it_leads_into(family, target)
        if material in eligible
    )
    squares = family.rows * family.columns
    utility = {}
    for candidate in candidates:
        permutations = math.perm(squares, len(candidate))
        repeats = math.prod(math.factorial(count) for count in Counter(candidate).values())
        # This is the exact unconstrained placement count. It is a cost proxy before legality checks.
        placements = 2 * (permutations // repeats)
        utility[candidate] = Fraction(uses[candidate], placements) if placements else Fraction(0)
    return utility


def has_speculative_movements(family: Any, material: tuple[Piece, ...]) -> bool:
    """Inspect the move rules of every kind that can enter this material class."""
    return any(not step.sure for kind in _reachable_kinds(family, material) for step in family.kind(kind).steps)


def ending_for_checked_play(ending: Ending | None, family: Any) -> Ending | None:
    """Admit a placement proof only when its reachable move rules are settled."""
    if ending is not None and ending.verified_dense_scope is not None:
        return None  # An absent dense placement and a draw can share the same zero value.
    ending = _stands(ending, family)
    return ending if ending is not None and not has_speculative_movements(family, ending.pieces) else None


def _as_it_was_worked_out(family: Any, position: Any) -> bool:
    """Check that cleared move rights in the table also hold in this position."""
    if position.passable:
        return False
    homes = _ending_home_rows(family, the_ending_of(position))
    for square, piece in position.cells.items():
        if (row := homes.get(piece)) is not None:
            if (square[0] < row if piece[0] == 0 else square[0] > row):
                return False
            if square[0] == row and square not in position.unmoved:
                return False
    for square in position.unmoved:
        held = position.cells.get(square)
        if held is None:
            continue
        kind = family.kind(held[1])
        if homes.get(held) != square[0] and any(step.only_unmoved for step in kind.steps):
            return False
        partner = kind.crosses_with
        if partner and any(position.cells.get(other) == (held[0], partner) for other in position.unmoved):
            return False
    return True


def actions_preserving_a_draw(endings: dict[tuple, Ending], family: Any, position: Any, legal: list) -> list:
    """Choose only checked successors when the current table proves a non-loss invariant."""
    from core.agency.pieces_by_their_kind import after

    ending = ending_for_checked_play(endings.get(the_ending_of(position)), family)
    if ending is None or not _as_it_was_worked_out(family, position) or ending.value_of(position) != 0:
        return []
    safe = []
    for move in legal:
        child = after(family, position, move)
        supported = ending_for_checked_play(endings.get(the_ending_of(child)), family)
        # An added draw clock or repetition rule can end this strategy with a draw.
        # It cannot turn a non-loss in the placement game into a loss.
        if (supported is not None and _as_it_was_worked_out(family, child)
                and supported.value_of(child) == 0):
            safe.append(move)
    return safe


def checked_decisive_value(ending: Ending | None, family: Any, position: Any) -> int | None:
    """Read a decisive placement result after checking rights and draw conditions."""
    if ending is not None and ending.verified_dense_scope is not None:
        if _stands(ending, family) is None or has_speculative_movements(family, ending.pieces):
            return None
    else:
        ending = ending_for_checked_play(ending, family)
    if ending is None or not _as_it_was_worked_out(family, position):
        return None
    worth = ending.value_of(position)
    if not worth:
        return None
    # A win or loss that takes more turns than the count toward a draw has left is a draw: each situation before the
    # last of its ``abs(worth) - 1`` turns is one the count may draw, and the last is decided before the count is read.
    if family.count_to_draw and position.count + abs(worth) - 2 >= family.count_to_draw:
        return None
    # Certified decisive lines decrease distance and cannot repeat a
    # position within the line. Existing occurrences can still draw it.
    limit = family.repeats_to_draw
    if limit and len(position.seen) >= limit - 1:
        previous = Counter(position.seen)
        if (previous[position.key()] >= limit - 1
                or (abs(worth) > 2 and any(count >= limit - 1 for count in previous.values()))):
            return None
    return worth


def worked_to_the_end(endings: dict[tuple, Ending] | None, family: Any, position: Any, legal: list) -> Any:
    """Her move in a situation of an ending she has worked out under the rules she plays by, where it is won or lost:
    the quickest win, else the longest a loss can be put off. None where it is neither, or not worked out."""
    if not endings:
        return None
    worth = checked_decisive_value(endings.get(the_ending_of(position)), family, position)
    if worth is None or abs(worth) <= 1:
        return None
    from core.agency.pieces_by_their_kind import after

    expected = worth - (1 if worth > 0 else -1)
    for move in legal:
        nxt = after(family, position, move)
        there = ending_for_checked_play(endings.get(the_ending_of(nxt)), family)
        if (there is not None
                and _as_it_was_worked_out(family, nxt) and there.value_of(nxt) == expected):
            return move
    return None
