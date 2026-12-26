"""One part of a picture that is to be made like another, by presses that put a piece down, take it up or change its colour.

Two parts of a picture that are cut alike, side by side, the one answering to presses and the other not, ask to be made the same,
or the same as in a glass. A press changes what is at the place, bare ground too, to the next of a round of looks. Where the two
parts differ she presses as often as the round takes to come to what the other shows. Once they are the same and nothing has come
of it, the other is taken turned over, and the way that ended a stage is the first she tries in the next.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.agency.what_is_shown_at_another_size import board_about, shown_elsewhere
from core.agency.what_is_to_look_alike import ByTheirLooks
from core.agency.what_presses_turn import Turning
from core.perception.a_picture_that_waits import Patch, patches, the_place
from core.perception.what_is_only_trim import without_small_marks

__all__ = ["TURNS", "Box", "Copying", "parts_cut_alike"]

#: The least share of a picture that a part to be copied covers, and the most.
LEAST, MOST = 0.03, 0.5
#: How much of a row of one figure is as that figure is, where something small may lie on it.
NEARLY = 0.9
#: How often she sets out on the same copy, and the most cells of a part that stamps are worked out for.
OFTEN, MOST_PIECES = 3, 144

Box = tuple[int, int, int, int]

#: The ways one part may show how the other is to be: as it is, as in a glass beside it or under it, turned half round, a quarter round to either side,
#: and that in a glass. By the last four a part that is wider than it is high comes to be higher than it is wide.
TURNS: tuple[Callable[[np.ndarray], np.ndarray], ...] = (
    np.asarray, np.fliplr, np.flipud, lambda part: part[::-1, ::-1], np.rot90, lambda part: np.rot90(part, 3), np.transpose, lambda part: part[::-1, ::-1].T)


def parts_cut_alike(picture: np.ndarray) -> list[list[Box]]:
    """Parts of the picture walled in by one colour and cut alike, in groups of the same size. The small marks a wall is drawn with do not
    part it."""
    from scipy import ndimage

    alike: dict[tuple[int, int, int], list[Box]] = {}
    drawn, picture = picture, without_small_marks(picture)
    top, left, low, right = the_place(picture)
    halved = [_halves(picture, drawn, (top, left, low, right))]
    whole, picture = picture, picture[top:low, left:right]
    for wall in np.unique(picture):
        numbered, _many = ndimage.label(picture != wall)
        for number, where in enumerate(ndimage.find_objects(numbered), start=1):
            inside = numbered[where] == number
            rows, columns = inside.shape
            if LEAST * picture.size > rows * columns or inside.mean() <= 0.95:
                continue
            box = top + where[0].start, left + where[1].start, top + where[0].stop, left + where[1].stop
            if rows * columns <= MOST * picture.size:
                alike.setdefault((int(wall), rows, columns), []).append(box)
            halved.append(_halves(whole, drawn, box))
    found: list[list[Box]] = []
    for boxes in (*alike.values(), *halved):
        if len(boxes) > 1 and boxes not in found:
            found.append(boxes)
    return found


def _halves(picture: np.ndarray, drawn: np.ndarray, box: Box) -> list[Box]:
    """The two halves of a part with a line of one colour down its middle or across it, from side to side, or a row of one figure. ``drawn`` is the
    picture with its small marks."""
    part, as_drawn = (one[box[0]:box[2], box[1]:box[3]] for one in (picture, drawn))
    ground = int(np.bincount(part.ravel()).argmax())
    for down in (False, True):
        lines = part if down else part.T
        half = len(lines) // 2
        colour = int(lines[half, 0])
        shows = (lines == colour).mean(axis=1)
        if colour == ground or shows[half] < NEARLY:
            first = _row_of_a_figure(as_drawn if down else as_drawn.T, ground)
        else:
            thick = 0
            while thick < half and shows[half - thick] >= NEARLY:
                thick += 1
            first = half - thick + 1
            if 2 * first >= len(lines) or shows[first:len(lines) - first].min() < NEARLY or colour in lines[:first] or colour in lines[len(lines) - first:]:
                continue
        if first <= 0:
            continue
        if down:
            return [(box[0], box[1], box[0] + first, box[3]), (box[2] - first, box[1], box[2], box[3])]
        return [(box[0], box[1], box[2], box[1] + first), (box[0], box[3] - first, box[2], box[3])]
    return []


def _row_of_a_figure(lines: np.ndarray, ground: int) -> int:
    """How far from either side a row begins, in the very middle, of one figure over and over, in colours that nothing beside it has. 0 where there is none."""
    many, long = lines.shape
    for first in range((many - 1) // 2, 0, -1):
        tall = many - 2 * first
        if long // tall < 2:
            break
        row = lines[first:many - first]
        if tall < 3 or long % tall or (row[:, tall:] == row[:, :-tall]).mean() < NEARLY:
            continue
        colours = set(np.unique(row).tolist()) - {ground}
        if colours and not colours & set(np.unique(lines[:first]).tolist() + np.unique(lines[many - first:]).tolist()):
            return first
    return 0


@dataclass
class Stamp:
    """What a press changes about it, where that is more than one place: which places, counted in cells from the pressed one, and what
    each look goes on to. Places past the edge of the part are left out."""

    onward: dict[int, int] = field(default_factory=dict)
    #: The presses of this stage, each with the squares it changed.
    done: list[tuple[Place, np.ndarray]] = field(default_factory=list)
    #: What is changed about the pressed cell, as far as earlier stages tell, and how large a cell is.
    about: frozenset[Place] = frozenset()
    cell: int = 0
    holds: bool = True
    #: What a press left as it was, where one had answered before.
    stays: set[int] = field(default_factory=set)

    def begin(self) -> None:
        self.done.clear()

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, differ: np.ndarray) -> None:
        for was, now in {(int(one), int(two)) for one, two in zip(before[differ], after[differ], strict=True)}:
            if self.onward.setdefault(was, now) != now:
                self.holds = False
        self.done.append((at, differ))

    def _read(self, own: Box) -> tuple[int, frozenset[Place]] | None:
        """The largest cell that everything changed in the part is made up of, and what a press changes about its own, if all agree."""
        tall, wide = own[2] - own[0], own[3] - own[1]
        for cell in range(min(tall, wide) // 2, 0, -1):
            if tall % cell or wide % cell or (tall // cell) * (wide // cell) > MOST_PIECES:
                continue
            went: list[tuple[Place, set[Place]]] = []
            for at, differ in self.done:
                part = differ[own[0]:own[2], own[1]:own[3]]
                filled = part.reshape(tall // cell, cell, wide // cell, cell).sum(axis=(1, 3))
                if part.sum() != differ.sum() or not _in(own, at) or not np.isin(filled, (0, cell * cell)).all():
                    break
                went.append((((at[0] - own[0]) // cell, (at[1] - own[1]) // cell), {(int(down), int(across)) for down, across in np.argwhere(filled)}))
            else:
                about = (self.about if cell == self.cell else frozenset()) | {(to[0] - on[0], to[1] - on[1]) for on, changed in went for to in changed}
                if all(changed == {to for by in about if 0 <= (to := (on[0] + by[0], on[1] + by[1]))[0] < tall // cell and 0 <= to[1] < wide // cell}
                       for on, changed in went):
                    return cell, frozenset(about)
        return None

    def presses(self, theirs: np.ndarray, mine: np.ndarray, own: Box) -> list[Place] | None:
        """Where to press for the part to be as the other shows, or None where no presses bring that about."""
        if theirs.shape != mine.shape or (read := self._read(own)) is None:
            return None
        self.cell, self.about = cell, about = read
        order = self._round()
        if not set(np.unique(theirs).tolist()) | set(np.unique(mine).tolist()) <= set(order):
            return None
        now, wanted = ({(int(down), int(across)): int(colour) for (down, across), colour in np.ndenumerate(part[::cell, ::cell])} for part in (mine, theirs))
        if any((np.kron(part[::cell, ::cell], np.ones((cell, cell), int)) != part).any() for part in (mine, theirs)):
            return None
        turns = {at: frozenset(to for by in about if (to := (at[0] + by[0], at[1] + by[1])) in now) for at in now}
        found = Turning.fewest(now, wanted, turns, order)
        if found is not None and order[-1] in self.stays:
            # Then there is no way round to the first, and none may be pressed on past the last.
            times = Counter(to for at in found for to in turns[at])
            if any(order.index(now[at]) + often >= len(order) for at, often in times.items()):
                return None
        return None if found is None else [(own[0] + down * cell + cell // 2, own[1] + across * cell + cell // 2) for down, across in found]

    def _round(self) -> list[int]:
        """The looks in the order they come. What the last goes on to is taken to be the first, as long as it has not been seen."""
        first = next((one for one in self.onward if one not in self.onward.values()), next(iter(self.onward)))
        order = [first]
        while (then := self.onward.get(order[-1])) is not None and then not in order:
            order.append(then)
        return order


@dataclass
class Copying:
    """What she knows of what presses put down and take up in one world."""

    onward: dict[int, int] = field(default_factory=dict)
    #: The looks that a press has changed in this stage.
    seen_here: set[int] = field(default_factory=set)
    #: Where presses have changed something, where they have changed nothing, and how a piece is cut.
    answered: list[Place] = field(default_factory=list)
    silent: list[Place] = field(default_factory=list)
    #: What a press brought and another left as it was: that goes on to nothing.
    stays: set[int] = field(default_factory=set)
    cut: tuple[Any, ...] | None = None
    holds: bool = True
    tries: dict[bytes, int] = field(default_factory=dict)
    #: The ways the other part has been taken, the one that ended a stage first, and the one she is at.
    turns: list[int] = field(default_factory=lambda: list(range(len(TURNS))))
    at: int | None = None
    #: What has been made as it was shown, and nothing came of it.
    made: set[bytes] = field(default_factory=set)
    stamp: Stamp = field(default_factory=Stamp)
    looks: ByTheirLooks = field(default_factory=ByTheirLooks)

    def ended(self) -> None:
        """A stage has ended: by the way she was at, if she was at one."""
        if self.at is not None:
            self.turns.sort(key=lambda turn: turn != self.at)

    def begin(self) -> None:
        self.at = None
        self.made.clear()
        self.seen_here.clear()
        self.stamp.begin()
        self.looks.begin()
        self.answered.clear()
        self.silent.clear()
        self.tries.clear()

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, counts: np.ndarray) -> None:
        differ = (before != after) & ~counts
        if not differ.any():
            self.silent.append(at)
            if any(at == there for there, _differ in self.stamp.done):
                self.stamp.stays.add(int(before[at]))
            # Only where one has answered: the part that shows how it is to be does nothing either.
            if at in self.looks.answered:
                self.looks.stayed(at, before)
            if at in self.answered and (colour := int(before[at])) in self.onward.values():
                self.stays.add(colour)
            return
        self.stamp.pressed(at, before, after, differ)
        self.looks.pressed(at, before, after, differ)
        was, now = np.unique(before[differ]), np.unique(after[differ])
        if len(was) != 1 or len(now) != 1:
            self.holds = False
            return
        changed = [patch for patch in patches(np.where(differ, 1, 0)) if patch.colour == 1]
        if len(changed) != 1 or (self.cut is not None and changed[0].shape != self.cut) or not self._goes_on(int(was[0]), int(now[0])):
            self.holds = False
            return
        rows, columns = changed[0].mask.shape
        if not (changed[0].top - rows <= at[0] < changed[0].top + 2 * rows and changed[0].left - columns <= at[1] < changed[0].left + 2 * columns):
            self.holds = False
            return
        self.cut = changed[0].shape
        self.answered.append(at)

    def _goes_on(self, was: int, now: int) -> bool:
        """Whether one look goes on to the other, as far as this stage has shown. A round that was shorter in the stages before is forgotten."""
        if self.onward.get(was, now) != now and was not in self.seen_here:
            self.onward = {one: then for one, then in self.onward.items() if one in self.seen_here}
        self.seen_here.add(was)
        return self.onward.setdefault(was, now) == now

    def next(self, picture: np.ndarray, on: Place | None = None) -> tuple[list[Place], str] | None:
        """The presses that make the part that answers like the one that does not. ``on`` is where she is, if it is by a key there
        that she presses: that answers, whatever stage it is, once she knows what the key does."""
        answers = self.answered if on is None or not self.onward else [*self.answered, on]
        if self.holds and answers and (found := self._piece_by_piece(picture, answers)) is not None:
            return found
        return self._look_by_look(picture) or self._by_stamps(picture) or self._at_another_size(picture, answers)

    def _look_by_look(self, picture: np.ndarray) -> tuple[list[Place], str] | None:
        """The same where what a press puts down or changes is a figure of several colours."""
        if not self.looks.holds or not self.looks.answered:
            return None
        pairs = list(self.pairs(picture, self.looks.answered))
        for turn in self.turns:
            for shown, own in pairs:
                theirs = picture[shown[0]:shown[2], shown[1]:shown[3]]
                tried = theirs.tobytes() + bytes(repr((own, turn, "looks")), "ascii")
                presses = self.looks.presses(picture, shown, own, turn)
                if presses == []:
                    self.made.add(tried)
                if not presses or tried in self.made or self.tries.get(tried, 0) >= OFTEN:
                    continue
                self.tries[tried] = self.tries.get(tried, 0) + 1
                self.at = turn
                return presses, f"{len(presses)} presses to make one part look like another"
        return None

    def _by_stamps(self, picture: np.ndarray) -> tuple[list[Place], str] | None:
        """The same where a press changes more than the one piece: how often to press where is worked out for all of them at once."""
        if not self.stamp.holds or not self.stamp.done:
            return None
        pairs = list(self.pairs(picture, [at for at, _differ in self.stamp.done]))
        for turn in self.turns:
            for shown, own in pairs:
                theirs, mine = TURNS[turn](picture[shown[0]:shown[2], shown[1]:shown[3]]), picture[own[0]:own[2], own[1]:own[3]]
                tried = theirs.tobytes() + bytes(repr((own, turn, "stamps")), "ascii")
                if self.tries.get(tried, 0) >= OFTEN or not (presses := self.stamp.presses(theirs, mine, own)):
                    continue
                self.tries[tried] = self.tries.get(tried, 0) + 1
                self.at = turn
                return presses, f"{len(presses)} stamps to make one part like another"
        return None

    def _piece_by_piece(self, picture: np.ndarray, answers: list[Place]) -> tuple[list[Place], str] | None:
        pairs = list(self.pairs(picture, answers))
        for turn in self.turns:
            for shown, own in pairs:
                theirs, mine = TURNS[turn](picture[shown[0]:shown[2], shown[1]:shown[3]]), picture[own[0]:own[2], own[1]:own[3]]
                tried = theirs.tobytes() + bytes(repr((own, turn)), "ascii")
                presses = self._presses(theirs, mine) if theirs.shape == mine.shape else None
                if presses == []:
                    self.made.add(tried)
                if not presses or tried in self.made or self.tries.get(tried, 0) >= OFTEN:
                    continue
                self.tries[tried] = self.tries.get(tried, 0) + 1
                self.at = turn
                return [(own[0] + down, own[1] + across) for down, across in presses], f"{len(presses)} presses to make one part like another"
        return None

    def _at_another_size(self, picture: np.ndarray, answers: list[Place]) -> tuple[list[Place], str] | None:
        """The same where what shows how the pieces are to be is drawn smaller or larger than they are."""
        if not self.holds or self.cut is None or not answers:
            return None
        looks = set(self.onward) | set(self.onward.values())
        if (board := board_about(picture, answers[-1], (self.cut[0], self.cut[1]), looks)) is None:
            return None
        for turn in self.turns:
            for shown in shown_elsewhere(picture, board, looks):
                if (wanted := TURNS[turn](shown)).shape != board.colours.shape:
                    continue
                tried = wanted.tobytes() + bytes(repr((board.box, turn, "size")), "ascii")
                often = [(at, self._times(int(now), int(wanted[at]))) for at, now in np.ndenumerate(board.colours)]
                if any(times is None for _at, times in often):
                    continue
                presses = [board.place(*at) for at, times in often for _time in range(times or 0)]
                if not presses:
                    self.made.add(tried)
                if not presses or tried in self.made or self.tries.get(tried, 0) >= OFTEN:
                    continue
                self.tries[tried] = self.tries.get(tried, 0) + 1
                self.at = turn
                return presses, f"{len(presses)} presses to make the pieces as they are shown at another size"
        return None

    @staticmethod
    def pairs(picture: np.ndarray, answers: list[Place]) -> Iterator[tuple[Box, Box]]:
        """Each part of the picture that shows something with one cut like it that has one of the places in it."""
        for boxes in parts_cut_alike(picture):
            for own in boxes:
                if any(_in(own, at) for at in answers):
                    yield from ((shown, own) for shown in boxes if shown != own and not any(_in(shown, at) for at in answers))

    def _times(self, was: int, wanted: int) -> int | None:
        """How many presses take one look to the other. What the last look goes on to has not been seen: the first again, as likely as anything."""
        first = next((one for one in self.onward if one not in self.onward.values()), None)
        times, colour = 0, was
        while colour != wanted:
            then = self.onward.get(colour, first if colour in self.onward.values() and colour not in self.stays else None)
            if then is None or times > len(self.onward):
                return None
            colour, times = then, times + 1
        return times

    def _presses(self, theirs: np.ndarray, mine: np.ndarray) -> list[Place] | None:
        """How often to press where, for each piece that is otherwise there. None where a look is not one that presses bring."""
        presses: list[Place] = []
        differ = theirs != mine
        for was in np.unique(mine[differ]).tolist():
            for wanted in np.unique(theirs[differ & (mine == was)]).tolist():
                if (times := self._times(was, wanted)) is None:
                    return None
                for patch in patches(np.where(differ & (mine == was) & (theirs == wanted), 1, 0)):
                    if patch.colour != 1:
                        continue
                    pieces = self._pieces(patch)
                    if pieces is None:
                        return None
                    presses += [piece for piece in pieces for _time in range(times)]
        return presses

    def _pieces(self, patch: Patch) -> list[Place] | None:
        """A square of each piece in what is to be changed, where that is nothing but pieces side by side."""
        if self.cut is None:
            return None
        rows, columns, packed = self.cut
        cut: np.ndarray = np.unpackbits(np.frombuffer(packed, np.uint8), count=rows * columns).reshape(rows, columns).astype(bool)
        first = int(np.argmax(cut[0]))
        left, found = np.pad(patch.mask, ((0, rows), (0, columns))), []
        while left.any():
            down, across = (int(one[0]) for one in np.nonzero(left))
            across -= first
            if across < 0 or not left[down:down + rows, across:across + columns][cut].all():
                return None
            left[down:down + rows, across:across + columns][cut] = False
            squares = np.argwhere(cut)
            middle = squares[np.abs(squares - (np.array(cut.shape) - 1) / 2).sum(axis=1).argmin()]
            found.append((patch.top + down + int(middle[0]), patch.left + across + int(middle[1])))
        return found


def _in(box: Box, at: Place) -> bool:
    return box[0] <= at[0] < box[2] and box[1] <= at[1] < box[3]
