"""A place larger than what shows of it at once, put together from what has been seen.

A view that goes along with her shows other ground at every step, and a light that she carries leaves in the dark what she has
passed. In both the picture changes everywhere though nothing in the place has. Here each picture is laid where it belongs, by how
far the view went, and what does not show now is kept as it was last seen. What has never been seen is a look of its own, that
nothing is known of.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

__all__ = ["UNSEEN", "Seen", "the_dark", "view_went"]

#: The look of what has not been seen.
UNSEEN = -5
#: How much of two pictures has to be the same, the one laid over the other a step on, for the view to have gone that step.
THE_SAME = 0.85
#: How much more of them has to be the same than where they are laid straight on each other.
BETTER = 0.05
#: The least of the picture that a light shows, and that is left in the dark.
LIT, DARK = 0.03, 0.2

Step = tuple[int, int]


def _laid(before: np.ndarray, after: np.ndarray, step: Step) -> tuple[np.ndarray, np.ndarray]:
    """What both pictures show of the same places, where the view went the step between them."""
    (rows, columns), (down, across) = before.shape, step
    return (before[max(down, 0):rows - max(-down, 0), max(across, 0):columns - max(-across, 0)],
            after[max(-down, 0):rows - max(down, 0), max(-across, 0):columns - max(across, 0)])


def view_went(before: np.ndarray, after: np.ndarray, steps: Iterable[Step]) -> Step | None:
    """The step the view has gone from the one picture to the other, of those that are likely, or None where it has stayed."""
    straight = float((before == after).mean())
    if straight == 1.0:
        return None
    best = None
    for step in steps:
        was, now = _laid(before, after, step)
        same = float((now == was).mean()) if was.size else 0.0
        if same >= THE_SAME and same > straight + BETTER and (best is None or same > best[0]):
            best = same, step
    return None if best is None else best[1]


def the_dark(before: np.ndarray, after: np.ndarray, steps: Iterable[Step], own: np.ndarray | None = None) -> int | None:
    """The colour of the dark, where a lit part of the picture went a step and shows other things than it did, or None. ``own`` is where her
    own figure was: that is no light, however it may have come to look."""
    from scipy import ndimage

    for colour in np.unique(after).tolist():
        lit, now = before != colour, after != colour
        if (~now).mean() < DARK or lit.mean() < LIT or np.array_equal(lit, now):
            continue
        numbered, _many = ndimage.label(lit)
        largest = numbered == np.bincount(numbered.ravel())[1:].argmax() + 1
        if np.array_equal(before[largest], after[largest]):
            # A light that has gone on has left some of what it fell on.
            continue
        if own is not None and own[largest].all():
            continue
        parts, _many = ndimage.label(now)
        still_lit = np.bincount(parts[largest & now], minlength=1)
        lies = parts == still_lit.argmax() if still_lit.sum() else np.zeros(now.shape, bool)
        for down, across in steps:
            # A light that goes on is what a view that went back would show of it.
            was, then = _laid(np.where(largest, 1, 0), np.where(now, 1, 0), (-down, -across))
            looked, looks = _laid(before, after, (-down, -across))
            on = was == 1
            if lies.any() and (lies != largest).sum() <= (_laid(largest, lies, (-down, -across))[1] != (was == 1)).sum():
                # It lies more as it lay than a step on. What changed in it is no light that went.
                continue
            if on.sum() < LIT * before.size or not (then[on] == 1).all():
                continue
            beyond = now.sum() - (then[on] == 1).sum()
            if beyond <= lit.sum() - largest.sum() + max(before.shape) * (abs(down) + abs(across)) and (looked[on] != looks[on]).mean() > BETTER:
                return int(colour)
    return None


@dataclass
class Seen:
    """The place as far as she has seen it, and where in it the view is."""

    place: np.ndarray
    room: tuple[int, int]
    at: Step
    dark: int | None = None
    #: The place as each part of it looked when it was first seen, and where the view was then.
    first: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.int16))
    began: Step = (0, 0)
    #: What stays where it is on the picture while the view goes: a frame, a count.
    frame: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))

    @classmethod
    def begin(cls, picture: np.ndarray, dark: int | None, around: int) -> Seen:
        """The first picture of a place, with room for ``around`` more of its size on every side."""
        rows, columns = picture.shape
        at = around * rows, around * columns
        place = np.full(((2 * around + 1) * rows, (2 * around + 1) * columns), UNSEEN, picture.dtype)
        seen = cls(place, (rows, columns), at, dark, place.copy(), at, np.zeros(picture.shape, bool))
        seen.look(picture)
        return seen

    def begin_again(self, picture: np.ndarray) -> np.ndarray:
        """The place as it was first seen, begun again from where it was begun."""
        self.place, self.at = self.first.copy(), self.began
        return self.look(picture)

    def look(self, picture: np.ndarray, went: Step = (0, 0)) -> np.ndarray:
        """The whole place with the picture laid where the view is now."""
        self.at = self.at[0] + went[0], self.at[1] + went[1]
        here = np.s_[self.at[0]:self.at[0] + self.room[0], self.at[1]:self.at[1] + self.room[1]]
        shows = ~self.frame if self.dark is None else ~self.frame & (picture != self.dark)
        self.place[here][shows] = picture[shows]
        fresh = shows & (self.first[here] == UNSEEN)
        self.first[here][fresh] = picture[fresh]
        return self.place.copy()

    def leaves(self, went: Step) -> bool:
        """Whether the view goes out of the room there is for it."""
        return any(at + step < 0 or at + step + room > whole
                   for at, step, room, whole in zip(self.at, went, self.room, self.place.shape, strict=True))

    def stays_put(self, before: np.ndarray, after: np.ndarray, went: Step) -> None:
        """Take for the frame what lies against the edge of the picture and stayed as it was though the view went."""
        from scipy import ndimage

        stuck = np.zeros(before.shape, bool)
        was, now = _laid(before, after, went)
        rows, columns = now.shape
        top, left = max(-went[0], 0), max(-went[1], 0)
        stuck[top:top + rows, left:left + columns] = now != was
        stuck &= before == after
        numbered, _many = ndimage.label(stuck)
        edge = np.unique(np.concatenate([numbered[0], numbered[-1], numbered[:, 0], numbered[:, -1]]))
        self.frame |= np.isin(numbered, edge[edge > 0])

    def on_the_picture(self, at: Step) -> Step | None:
        """Where a place in the whole shows in the picture now."""
        down, across = at[0] - self.at[0], at[1] - self.at[1]
        return (down, across) if 0 <= down < self.room[0] and 0 <= across < self.room[1] else None

    def in_the_place(self, at: Step) -> Step:
        return at[0] + self.at[0], at[1] + self.at[1]
