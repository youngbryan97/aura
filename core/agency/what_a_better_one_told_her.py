"""What better ones told her of positions at one board, and how it is kept.

Each position is kept as the side to move sees it, with her first look at it and what every judge said of it, each in
its own units. The latest are kept open and the earlier ones packed into sheets, which go into files of their own when
her record is saved, the oldest let go once they hold more than she keeps. What she learns from them, and how that is
tested, is core/agency/learning_from_a_better_one_at_a_board.py.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.agency.what_a_kind_is_worth import HER_LONGER_LOOK, LookedAtLonger, side_by_side
from core.cognition.learning_from_a_better_one import LearningFromABetterOne
from core.utils.compressed_arrays import arrays_as_bytes

logger = logging.getLogger("Aura.WhatABetterOneToldHer")

__all__ = ["A_SHEET", "ABetterOne", "ALesson", "GAMES_NUMBERED_A_ROUND", "SETTLED_AT", "Sheet",
           "TAUGHT_HELD_AT_MOST_BYTES", "Taught", "held_within", "kept_from", "kept_together"]

#: The positions a better one judged, kept at most, by size once packed: at some ten bytes a position (12 December
#: 2026) about fifty million. What is learned from them goes on improving as far as it has been measured, 32 Elo each
#: time they doubled from half a million to 4.6 million in matches at 30,000 positions a move. Told as many as five
#: million an hour of practice, she would have filled the 160 MB this was in an evening. A fit on them all takes some
#: hundred bytes a position in a process of its own, about 5 GB, and well under its two hours (FIT_WORKER_BUDGET_S).
TAUGHT_HELD_AT_MOST_BYTES = 480 * 2 ** 20
#: Positions packed into a sheet together. Kept open, a position takes some three hundred bytes of Python's, and half a
#: million of them were as much as a sheet of them all takes packed at six million.
A_SHEET = 50_000
#: A judge's score where its own far-out fence would leave it, above which a position is not taught: what her store of
#: longer looks leaves out (|score| of 3000 or more).
SETTLED_AT = 3000.0
#: How a round numbers the games it keeps positions of: a round's games are numbered from its own count times this,
#: and a round's lessons stop before their games would run into the next round's numbers.
GAMES_NUMBERED_A_ROUND = 10_000


@dataclass
class Taught:
    """Positions taught, as arrays: each one's pieces as the side to move sees them (a row each, padded with -1), her
    first look, what each judge said of it for the side to move, nothing where it said nothing, the game it came from,
    and the round it was kept in. The kinds its pieces are numbered by are the store's (``ABetterOne.taught``), which
    only adds to them."""

    pieces: np.ndarray
    glance: np.ndarray
    said: dict[str, np.ndarray]
    game: np.ndarray
    labelled: np.ndarray

    def as_bytes(self) -> bytes:
        names = sorted(self.said)
        return arrays_as_bytes(once=True, pieces=self.pieces.astype(np.int16), glance=self.glance.astype(np.float32),
                               said_by=np.array(json.dumps(names)),
                               said=np.array([self.said[name] for name in names], dtype=np.float32).reshape(
                                   len(names), len(self.pieces)),
                               game=self.game.astype(np.int64), labelled=self.labelled.astype(np.int32))

    @classmethod
    def from_bytes(cls, data: bytes) -> Taught:
        held = np.load(io.BytesIO(data), allow_pickle=False)
        return cls(pieces=held["pieces"], glance=held["glance"], game=held["game"], labelled=held["labelled"],
                   said=dict(zip(json.loads(str(held["said_by"])), held["said"], strict=True)))


@dataclass
class ALesson:
    """One batch of a lesson: the quiet positions of some games one judge was asked about and answered, each a row of
    ``pieces`` as the side to move sees them (padded with -1), numbered by the kinds in ``order``, with her first look,
    what the judge said for the side to move, and which of the batch's games it came from."""

    batch: int
    order: list[str]
    pieces: np.ndarray
    glance: np.ndarray
    said: np.ndarray
    games: np.ndarray


@dataclass
class Sheet:
    """Positions taught earlier, packed (``Taught.as_bytes``), with how many they are and from how many rounds. Kept in
    a file of its own, a sheet lets its bytes go and reads them back when asked (``kept_apart``): a sheet never changes,
    and is named by what it holds."""

    held: bytes | None
    positions: int
    rounds: int
    size: int = 0
    name: str = ""
    read: Callable[[str], bytes | None] | None = None

    def __post_init__(self) -> None:
        if self.held is not None:
            self.size = len(self.held)
            self.name = self.name or hashlib.sha256(self.held).hexdigest()[:24]

    def packed(self) -> bytes | None:
        """The sheet as it was packed; None where the file it was kept in is gone or holds something else."""
        if self.held is not None or self.read is None:
            return self.held
        found = self.read(self.name)
        if found is None or hashlib.sha256(found).hexdigest()[:24] != self.name:
            return None
        return found

    def kept_apart(self, read: Callable[[str], bytes | None]) -> None:
        self.held, self.read = None, read


@dataclass
class ABetterOne:
    """Her learning from better ones at one board: her record and its test, the positions taught with what each judge
    said of them, and how many of her games the record holds. ``taught.slow`` holds what her longer look said, and
    ``said`` what each judge outside her said, row for row; nothing where a judge said nothing or was not yet asked.
    Those are the latest positions; the earlier ones are in ``sheets``, oldest first (``every_position``)."""

    learning: LearningFromABetterOne = field(default_factory=LearningFromABetterOne)
    taught: LookedAtLonger = field(default_factory=LookedAtLonger)
    said: dict[str, list[float]] = field(default_factory=dict)
    games: int = 0
    rounds: int = 0
    #: Her games with the judgement she keeps in tests by games, as (the examiner's setting, her points), the latest
    #: of as many openings as a whole test plays: where her results against it vary is read off them.
    against: list[tuple[float, float]] = field(default_factory=list)
    #: How many positions she looked at for a move in those games; None before any was played, and nought where it was
    #: as many as half a second afforded, as in every test until 13 December 2026.
    looked: int | None = None
    sheets: list[Sheet] = field(default_factory=list)

    def _latest(self, at_most: int | None = None) -> Taught:
        """The positions kept open, the oldest ``at_most`` of them where given."""
        store = self.taught
        said = {HER_LONGER_LOOK: store.slow, **self.said}
        return Taught(pieces=side_by_side(store.parts[:at_most]), glance=np.array(store.glance[:at_most], np.float32),
                      said={judge: np.array(labels[:at_most], np.float32) for judge, labels in said.items()},
                      game=np.array(store.game[:at_most], np.int64),
                      labelled=np.array(store.rounds_labelled()[:at_most], np.int32))

    def every_position(self) -> Iterator[Taught]:
        """Every position taught, oldest first, a sheet of them at a time."""
        for sheet in self.sheets:
            packed = sheet.packed()
            if packed is None:
                logger.warning("a sheet of %d positions she was taught (%s) could not be read back", sheet.positions,
                               sheet.name)
                continue
            yield Taught.from_bytes(packed)
        if self.taught.parts:
            yield self._latest()

    def positions(self) -> int:
        return sum(sheet.positions for sheet in self.sheets) + len(self.taught.parts)

    def packed_away(self) -> None:
        """The positions kept open put into sheets, as many as fill one, oldest first."""
        store = self.taught
        while len(store.parts) >= A_SHEET:
            oldest = self._latest(A_SHEET)
            self.sheets.append(Sheet(oldest.as_bytes(), A_SHEET, _rounds_of(oldest.game)))
            del store.parts[:A_SHEET], store.glance[:A_SHEET], store.slow[:A_SHEET], store.game[:A_SHEET]
            del store.labelled[:A_SHEET]
            for labels in self.said.values():
                del labels[:A_SHEET]

    def told_by(self, judge: str, units: float) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """The positions ``judge`` said something of, those it counts settled left out, a sheet of them at a time: their
        pieces, her first look, what it said in ``units`` of hers, and the game each came from. MEASURED 12 December
        2026 on 4.6 million: unpacked all at once for a fit they took 1,137 MB of her process, and a sheet at a time
        27."""
        for some in self.every_position():
            if judge not in some.said:
                continue
            slow = some.said[judge].astype(np.float64) * units
            spoke = np.isfinite(slow) & (np.abs(np.nan_to_num(slow)) < SETTLED_AT)
            if spoke.any():
                yield some.pieces[spoke], some.glance[spoke], slow[spoke], some.game[spoke]

    def what_does_not_hold(self) -> list[str]:
        """What is wrong with the positions taught as they are kept: a judge's judgements, first looks or games not as
        many as the positions, or a piece of no kind she keeps or off the board."""
        wrong, span = [], 2 * len(self.taught.kinds) * self.taught.squares
        store = self.taught
        if not (len(store.parts) == len(store.glance) == len(store.slow) == len(store.game)
                and all(len(labels) == len(store.parts) for labels in self.said.values())):
            return ["the positions a better one judged, their first looks, what each judge said and their games are not "
                    "as many as each other"]
        unread = sum(1 for sheet in self.sheets if sheet.packed() is None)
        if unread:
            wrong.append(f"{unread} sheets of the positions taught could not be read back")
        for some in self.every_position():
            if not all(len(column) == len(some.pieces) for column in (some.glance, some.game, *some.said.values())):
                wrong.append("a sheet of the positions taught holds more or fewer judgements than positions")
            if len(some.pieces) and (int(some.pieces.max()) >= span or int(some.pieces.min()) < -1):
                wrong.append("a position a better one judged names a part outside its kinds and squares")
        return wrong

    def kept_with(self, keep: Callable[[str, bytes], bool], read: Callable[[str], bytes | None]) -> bytes:
        """These as bytes, each sheet put by ``keep`` in a file of its own and named here, and read back by ``read`` when
        it is asked for. A sheet that could not be kept apart is kept within. MEASURED 12 December 2026, 4.5 million
        positions were 48 MB written again after every round of some four minutes."""
        for sheet in self.sheets:
            if sheet.held is not None and keep(sheet.name, sheet.held):
                sheet.kept_apart(read)
        return self.as_bytes()

    def as_bytes(self) -> bytes:
        names, within = sorted(self.said), [sheet for sheet in self.sheets if sheet.held is not None]
        return arrays_as_bytes(learning=np.array(json.dumps(self.learning.as_dict())),
                               taught=np.frombuffer(self.taught.as_bytes(), dtype=np.uint8),
                               said_by=np.array(json.dumps(names)),
                               said=np.array([self.said[name] for name in names], dtype=np.float32).reshape(
                                   len(names), len(self.taught.parts)),
                               games=np.array(self.games), rounds=np.array(self.rounds),
                               against=np.array(self.against, dtype=np.float64).reshape(-1, 2),
                               looked=np.array(-1 if self.looked is None else self.looked),
                               sheets_within=np.frombuffer(b"".join(sheet.held or b"" for sheet in within),
                                                           dtype=np.uint8),
                               # Each sheet, and its name where it is kept in a file of its own.
                               every_sheet=np.array(json.dumps([
                                   {"size": sheet.size, "positions": sheet.positions, "rounds": sheet.rounds,
                                    "apart": "" if sheet.held is not None else sheet.name} for sheet in self.sheets])),
                               scales=np.array(self.taught.scales, dtype=np.float32), packed_already=("sheets_within",))

    @classmethod
    def from_bytes(cls, data: bytes | None, read: Callable[[str], bytes | None] | None = None) -> ABetterOne:
        """As ``as_bytes`` wrote them; ``read`` reads back a sheet kept in a file of its own by its name."""
        if not data:
            return cls()
        held = np.load(io.BytesIO(data), allow_pickle=False)
        raw = held["taught"].tobytes()
        taught = LookedAtLonger.from_bytes(raw) if raw else LookedAtLonger()
        said: dict[str, list[float]] = {}
        if "said_by" in held.files:
            said = {name: [float(x) for x in row]
                    for name, row in zip(json.loads(str(held["said_by"])), held["said"], strict=True)}
        else:
            # Kept when one teacher taught at a time: ``slow`` held that teacher's judgements; with no name for it,
            # the positions cannot be read and are let go.
            taught_by = str(held["taught_by"]) if "taught_by" in held.files else ""
            if taught_by and taught_by != HER_LONGER_LOOK:
                said = {taught_by: list(taught.slow)}
                taught.slow = [math.nan] * len(taught.parts)
            elif not taught_by:
                taught = LookedAtLonger()
        against = [(float(s), float(p)) for s, p in held["against"]] if "against" in held.files else []
        looked = int(held["looked"]) if "looked" in held.files else 0 if against else -1
        sheets, at = [], 0
        many: list[dict[str, Any]] | None = None
        if "every_sheet" in held.files:
            packed, many = held["sheets_within"].tobytes(), json.loads(str(held["every_sheet"]))
        elif "sheets" in held.files:
            # As they were kept until 12 December 2026, every sheet within.
            packed = held["sheets"].tobytes()
            many = [{"size": size, "positions": positions, "rounds": rounds}
                    for size, positions, rounds in held["sheets_hold"].tolist()]
        if many is not None:
            for one in many:
                if one.get("apart"):
                    sheets.append(Sheet(None, one["positions"], one["rounds"], size=one["size"], name=one["apart"],
                                        read=read))
                    continue
                sheets.append(Sheet(packed[at:at + one["size"]], one["positions"], one["rounds"]))
                at += one["size"]
            # ``taught`` read by itself keeps the scales of its own positions' rounds alone.
            taught.scales = [float(x) for x in held["scales"]]
        return cls(learning=LearningFromABetterOne.from_dict(json.loads(str(held["learning"]))), taught=taught,
                   said=said, games=int(held["games"]), rounds=int(held["rounds"]), against=against, sheets=sheets,
                   looked=None if looked < 0 else looked)


def _rounds_of(games: Any) -> int:
    """From how many rounds the positions of these games came."""
    return len(np.unique(np.asarray(games, dtype=np.int64) // GAMES_NUMBERED_A_ROUND))


def kept_from(better: ABetterOne, played: dict, index: int, said: Mapping[str, float | None], game: int,
               round_: int, squares: int, columns: int) -> None:
    """One position sampled kept with what each judge said of it, for the side to move: her longer look as the store's
    own judgement, each judge outside her beside it."""
    store = better.taught
    order = played["kind_order"]
    for letter in order:
        if letter not in store.kinds:
            store.kinds.append(letter)
    store.squares, store.columns = squares, columns
    slot = np.array([store.kinds.index(letter) for letter in order], dtype=np.int64)
    kind, rest = np.divmod(np.asarray(played["sample_cells"][index], dtype=np.int64), 2 * squares)
    for judge in said:
        if judge != HER_LONGER_LOOK and judge not in better.said:
            # A judge first asked now said nothing of the positions kept before.
            better.said[judge] = [math.nan] * len(store.parts)
    store.parts.append(((slot[kind] * 2 * squares) + rest).astype(np.int16))
    store.glance.append(float(played["sample_static"][index]))
    longer = said.get(HER_LONGER_LOOK)
    store.slow.append(math.nan if longer is None else float(longer))
    for judge, labels in better.said.items():
        value = said.get(judge)
        labels.append(math.nan if value is None else float(value))
    store.game.append(int(game))
    store.labelled.append(int(round_))


def kept_together(better: ABetterOne, lesson: ALesson, judge: str, games: np.ndarray, round_: int,
                   squares: int, columns: int) -> None:
    """Every position of ``lesson`` kept with what ``judge`` said of it, as ``kept_from`` keeps one that judge alone
    spoke of, its game numbered by ``games``."""
    store, many = better.taught, len(lesson.said)
    if not many:
        return
    for letter in lesson.order:
        if letter not in store.kinds:
            store.kinds.append(letter)
    store.squares, store.columns = squares, columns
    slot = np.array([store.kinds.index(letter) for letter in lesson.order], dtype=np.int64)
    rows = np.asarray(lesson.pieces, dtype=np.int64)
    there = rows >= 0
    kind, rest = np.divmod(np.where(there, rows, 0), 2 * squares)
    numbered = ((slot[kind] * 2 * squares) + rest).astype(np.int16)
    if judge not in better.said:
        better.said[judge] = [math.nan] * len(store.parts)
    store.parts.extend(row[held] for row, held in zip(numbered, there, strict=True))
    store.glance.extend(np.asarray(lesson.glance, dtype=np.float64).tolist())
    store.slow.extend([math.nan] * many)
    for name, labels in better.said.items():
        labels.extend(np.asarray(lesson.said, dtype=np.float64).tolist() if name == judge else [math.nan] * many)
    store.game.extend(np.asarray(games, dtype=np.int64).tolist())
    store.labelled.extend([int(round_)] * many)


def held_within(better: ABetterOne) -> None:
    """The positions taught packed into sheets as they fill one, the oldest sheets let go where they hold more than
    TAUGHT_HELD_AT_MOST_BYTES, and the scales of no more rounds than positions are kept of."""
    better.packed_away()
    while better.sheets and sum(sheet.size for sheet in better.sheets) > TAUGHT_HELD_AT_MOST_BYTES:
        del better.sheets[0]
    rounds = _rounds_of(better.taught.game) + sum(sheet.rounds for sheet in better.sheets)
    del better.taught.scales[:-max(1, rounds)]
