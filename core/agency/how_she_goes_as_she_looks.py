"""Where a key takes her when that hangs on how she looks just then.

A block that rolls over its edges goes one square or two, and lies or stands afterwards. What is steered goes the way it is turned, and
the other keys only turn it. In both the same key does different things from different looks, and it always does the same from the same
look. So her whole figure is followed through the pictures, look by look, and for each look and key it is kept by how much she went and
how she looked then.

What has not been tried yet can often be told from what has: turned a quarter round, the same thing happens. Either the key turns with
her, as it does for what is steered, or the way it is named for does, as for what rolls. Which of the two it is shows in what is known.

A sign elsewhere in the picture may be what her ways hang on. It counts as a part of how she looks then: the same figure under another
sign is another look.

Nothing here knows a game.
"""
from __future__ import annotations

import logging
from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.agency.the_rules_of_a_waiting_world import Place, Shape

logger = logging.getLogger(__name__)

__all__ = ["GoesAsSheLooks"]

#: So large a share of the times the same thing has to come of a key in one look.
MOSTLY = 0.75
#: So large a share of her looks she may have had only once.
ONLY_ONCE = 1 / 3
#: So many of the last acts are looked at for whether she can still be followed.
LATELY = 12
#: So many looks one thing has at the most.
MOST_LOOKS = 24
#: So many times as large as she was, or as small, one key makes her at the most.
GROWS = 2
#: So large a part of the picture she takes up at the most.
LARGEST = 0.2
#: A quarter round, of the ways the keys are named for.
NEXT_ROUND = {"up": "right", "right": "down", "down": "left", "left": "up"}

Outcome = tuple[tuple[int, int], int]


def _turned(squares: dict[Place, int]) -> dict[Place, int]:
    """The squares a quarter further round."""
    return {(across, -down): colour for (down, across), colour in squares.items()}


@lru_cache(maxsize=16384)
def _a_step_turned(look: Shape, to: Shape, by: Place, quarters: int) -> tuple[Shape, Shape, Place]:
    """A step from one look to another, so many quarters further round: both looks then, and by how much it goes."""
    old, new = look.squares((0, 0)), to.squares(by)
    for _quarter in range(quarters):
        old, new = _turned(old), _turned(new)
    (was, at), (is_now, lies) = look.of(old), look.of(new)
    return was, is_now, (lies[0] - at[0], lies[1] - at[1])


@lru_cache(maxsize=4096)
def _is_it_with_something_beside(look: Shape, less: Shape) -> bool:
    """Whether the one look is the other, whole, with something of other colours beside it."""
    whole = look.squares((0, 0))
    for down in range(look.tall - less.tall + 1):
        for across in range(look.wide - less.wide + 1):
            hers = less.squares((down, across))
            if hers.items() <= whole.items() and less.colours.isdisjoint(whole[place] for place in whole.keys() - hers.keys()):
                return True
    return False


@dataclass
class GoesAsSheLooks:
    """What each key has done from each of her looks."""

    looks: list[Shape] = field(default_factory=list)
    #: What the sign showed with each of them, and where that sign is, if her ways hang on one.
    signs: list[bytes] = field(default_factory=list)
    sign_at: tuple[int, int, int, int] | None = None
    went: dict[tuple[int, str], Counter[Outcome]] = field(default_factory=lambda: defaultdict(Counter))
    #: How she looks and where she is.
    now: tuple[int, Place] | None = None
    #: How she looked as a stage ended.
    ended_as: set[int] = field(default_factory=set)
    #: Whether her ways are taken to go by her look.
    holds: bool = False
    #: The colour last seen at a place while she was not on it.
    under: dict[Place, int] = field(default_factory=dict)
    followed: deque[bool] = field(default_factory=lambda: deque(maxlen=LATELY))
    _told: dict[tuple[int, str], Outcome | None] = field(default_factory=dict)
    _votes: dict[bool, int] = field(default_factory=dict)

    # -- following her --------------------------------------------------------------------------------------------------------------

    def _number(self, look: Shape, sign: bytes) -> int | None:
        known = list(zip(self.looks, self.signs, strict=True))
        if (look, sign) not in known:
            if len(self.looks) >= MOST_LOOKS:
                return None
            self.looks.append(look)
            self.signs.append(sign)
            return len(known)
        return known.index((look, sign))

    def _sign(self, picture: np.ndarray) -> bytes:
        if self.sign_at is None:
            return b""
        top, left, low, past = self.sign_at
        return picture[top:low, left:past].tobytes()

    def begin(self, picture: np.ndarray) -> None:
        """A stage begins: she is where one of her looks shows, if it is only one."""
        self.under.clear()
        self.now = self._shows_once(picture)

    def _shows_once(self, picture: np.ndarray) -> tuple[int, Place] | None:
        """Where one of her looks shows, if that is only one place."""
        shows = [(number, at) for number, look in enumerate(self.looks) if self.looks.index(look) == number for at in look.found(picture)]
        if not shows:
            return None
        # What shows within another is a part of it. One alone is left if all the rest lie within the largest.
        look, at = largest = max(shows, key=lambda one: len(self.looks[one[0]].drawn))
        hers = self.looks[look].squares(at).keys()
        if not all(one == largest or self.looks[one[0]].squares(one[1]).keys() < hers for one in shows):
            return None
        number = self._number(self.looks[look], self._sign(picture))
        return None if number is None else (number, at)

    def saw(self, key: str, before: np.ndarray, after: np.ndarray, counts: np.ndarray | None, ground: int, things: Iterable[tuple[Shape, Place]] | None,
            things_after: Iterable[tuple[Shape, Place]] | None, others: Iterable[Shape] = ()) -> bool:
        """What the key has done to her, if her figure alone tells all that changed. The things are those of the two pictures, and are
        only needed while it is not known where she is. ``others`` are kinds known to go before her or with her: they are no part of her."""
        if before.shape != after.shape:
            return False
        differs = before != after
        if counts is not None and counts.shape == differs.shape:
            differs = differs & ~counts
        if self.sign_at is not None:
            top, left, low, past = self.sign_at
            differs[top:low, left:past] = False
        changed = {(int(down), int(across)) for down, across in np.argwhere(differs)}
        if not changed:
            self._only_the_sign_changed(key, after)
            return True
        if len(changed) > 2 * LARGEST * before.size:
            self.followed.append(False)
            return False
        was = self.now
        if was is None and things is not None and things_after is not None:
            was, came = self._found_at_first(changed, list(things), list(things_after), before.size, self._sign(before), self._sign(after))
        elif was is not None:
            came = self._as_a_known_look(was, changed, after) or self._in_a_new_look(was, changed, before, after, ground, others)
        else:
            came = None
        self.followed.append(came is not None)
        if was is None or came is None:
            if self.now is None or self.looks[self.now[0]].shows(after, self.now[1]) < 1.0:
                self.now = self._shows_once(after)
            return False
        old, new = self.looks[was[0]].squares(was[1]).keys(), self.looks[came[0]].squares(came[1]).keys()
        self.under.update({place: int(before[place]) for place in new - old})
        self.under.update({place: int(after[place]) for place in old - new})
        self.went[was[0], key][(came[1][0] - was[1][0], came[1][1] - was[1][1]), came[0]] += 1
        self._forget_what_it_told()
        self.now = came
        return True

    def _only_the_sign_changed(self, key: str, after: np.ndarray) -> None:
        if self.now is None or self.signs[self.now[0]] == (sign := self._sign(after)):
            return
        look, at = self.now
        if (now := self._number(self.looks[look], sign)) is not None:
            self.went[look, key][(0, 0), now] += 1
            self._forget_what_it_told()
            self.now = now, at

    def _found_at_first(self, changed: set[Place], things: list[tuple[Shape, Place]], after: list[tuple[Shape, Place]],
                        size: int, sign: bytes, sign_after: bytes) -> tuple[tuple[int, Place] | None, tuple[int, Place] | None]:
        """The one thing that was there and the one that is there now, if between them they are all that changed."""
        gone = [(kind, at) for kind, at in things if (kind, at) not in after and not changed.isdisjoint(kind.squares(at))]
        came = [(kind, at) for kind, at in after if (kind, at) not in things and not changed.isdisjoint(kind.squares(at))]
        if len(gone) != 1 or len(came) != 1 or not changed <= gone[0][0].squares(gone[0][1]).keys() | came[0][0].squares(came[0][1]).keys():
            return None, None
        if max(len(gone[0][0].drawn), len(came[0][0].drawn)) > LARGEST * size:
            return None, None
        one, two = self._number(gone[0][0], sign), self._number(came[0][0], sign_after)
        return (None, None) if one is None or two is None else ((one, gone[0][1]), (two, came[0][1]))

    def _as_a_known_look(self, was: tuple[int, Place], changed: set[Place], after: np.ndarray) -> tuple[int, Place] | None:
        """Where she is in a look she has had, if that and where she was are all that changed."""
        old = self.looks[was[0]].squares(was[1]).keys()
        # What changed where she was not, and what is not again as it was before she came there, has to be she now.
        hers = (changed - old) | {place for place in old if place in self.under and int(after[place]) != self.under[place]}
        first = min(hers, default=None)
        fits = []
        for number, look in enumerate(self.looks):
            if self.signs[number] != self._sign(after) or len(look.drawn) < len(hers):
                continue
            own = look.squares((0, 0))
            fits += [(len(own), number, at) for at in look.found(after) if (number, at) != was and (
                first is None or ((first[0] - at[0], first[1] - at[1]) in own and all((down - at[0], across - at[1]) in own for down, across in hers)))]
        if not fits:
            return None
        most = max(fits)
        return (most[1], most[2]) if sum(one[0] == most[0] for one in fits) == 1 else None

    def _in_a_new_look(self, was: tuple[int, Place], changed: set[Place], before: np.ndarray, after: np.ndarray, ground: int,
                       others: Iterable[Shape] = ()) -> tuple[int, Place] | None:
        """Where she is in a look she has not had: what covers bare ground, and what is still there of her in her own colours."""
        old, colours = self.looks[was[0]].squares(was[1]).keys(), {colour for look in self.looks for colour in look.colours} - {ground}
        if any(int(before[place]) not in (ground, *self.under.values()) and int(after[place]) not in colours for place in changed - old):
            # Something else lay there. Whether that has changed or she is on it now shows only where it has her colours.
            return None
        hers = (changed - old) | {place for place in old if int(after[place]) != self.under.get(place, ground) and int(after[place]) in colours}
        # What she has shoved or taken along lies against her, and is not she.
        hers -= {place for other in others for at in other.found(after) for place in other.squares(at)}
        if not hers or not 1 / GROWS <= len(hers) / len(old) <= GROWS:
            return None
        look, at = self.looks[was[0]].of({place: int(after[place]) for place in hers})
        number = self._number(look, self._sign(after))
        return None if number is None else (number, at)

    # -- whether it is so -----------------------------------------------------------------------------------------------------------

    def settle(self, nothing_else_does: bool, something_does: bool) -> bool:
        """Whether her ways go by her look: one key takes her otherwise from one look than from another, each time the same, by more than
        her figure being cut otherwise makes. Where no thing has been found that goes the same way always, less will do. Where the floor
        carries her on, or something bears her along, that is why."""
        if self._has_something_beside_her():
            # Followed with that it was not she alone. What was read so is no reading of her.
            self.looks.clear()
            self.signs.clear()
            self.went.clear()
            self.followed.clear()
            self._forget_what_it_told()
            self.now, self.holds = None, False
        elif self.followed and sum(self.followed) < len(self.followed) / 2:
            self.holds = False
        elif not self.holds and not something_does:
            self.holds = self.sign_at is not None or self._differs() or (nothing_else_does and self._goes_somewhere())
            if self.holds:
                logger.info("where a key takes her hangs on how she looks: %d looks, %d ways known", len(self.looks), len(self.went))
        return self.holds

    def _has_something_beside_her(self) -> bool:
        """Whether one of her looks is another of them with something of other colours beside it: that is she and a thing that touches her."""
        return any(_is_it_with_something_beside(one, two) for one in self.looks for two in self.looks if len(one.drawn) > len(two.drawn) and two.colours < one.colours)

    def lies_about(self, picture: np.ndarray) -> bool:
        """Whether a colour that she has in one look and not in another shows where she is not: then it is the floor that looks otherwise."""
        if self.now is None or not self.looks:
            return False
        some = frozenset().union(*(look.colours for look in self.looks)) - frozenset.intersection(*(look.colours for look in self.looks))
        there = np.isin(picture, list(some))
        for place in self.looks[self.now[0]].squares(self.now[1]):
            there[place] = False
        return bool(there.any())

    def _known(self) -> dict[tuple[int, str], tuple[Outcome, int]]:
        """What mostly comes of each key from each look that she has had more than once, and how often it did."""
        had = Counter(look for (look, _key), many in self.went.items() for look in [look] * sum(many.values()))
        had.update(to for many in self.went.values() for (_by, to), often in many.items() for to in [to] * often)
        if sum(often == 1 for often in had.values()) > ONLY_ONCE * len(had):
            # A figure with a few looks comes back to them. What looks otherwise each time is no one thing.
            return {}
        return {how: many.most_common(1)[0] for how, many in self.went.items() if had[how[0]] > 1 and had[many.most_common(1)[0][0][1]] > 1
                and many.most_common(1)[0][1] >= MOSTLY * sum(many.values())}

    def _goes_somewhere(self) -> bool:
        """Whether she has gone somewhere, and one key does another thing than another: what goes by itself does the same at each."""
        known = self._known()
        return len(self.looks) > 1 and sum(sum(many.values()) for many in self.went.values()) > 2 and any(
            by != (0, 0) for many in self.went.values() for by, _look in many) and any(
            one[0] == two[0] and came[0] != other[0] for one, came in known.items() for two, other in known.items())

    def _differs(self) -> bool:
        """Whether a key has taken her one way from one look and another way, or another distance, from another. Where it took her nowhere,
        something may have kept her out, and what went down and across at once is two things read as one."""
        known = {how: came for how, came in self._known().items() if (came[0][0][0] == 0) != (came[0][0][1] == 0) and not self._only_turns(how[0], came[0])}
        steps = [max(map(abs, by)) for (by, _look), _often in known.values()]
        apart = [(key, min(often, other)) for (look, key), ((by, _to), often) in known.items() for (second, key_two), ((by_two, _to_two), other) in known.items()
                 if key == key_two and look < second and max(abs(by[0] - by_two[0]), abs(by[1] - by_two[1])) >= min(steps)]
        # Where every key has done one thing only from each look, or nothing, one such difference is enough.
        tells = all(len([one for one in many if one != ((0, 0), look)]) < 2 for (look, _key), many in self.went.items())
        return len({key for key, _often in apart}) > 1 or any(often > 1 or tells for _key, often in apart)

    def _only_turns(self, look: int, came: Outcome) -> bool:
        """Whether she is turned about where she is: on some of the squares she was on, off others, and cut otherwise."""
        by, to = came
        was, is_now = self.looks[look].squares((0, 0)).keys(), self.looks[to].squares(by).keys()
        return look != to and not was.isdisjoint(is_now) and not was <= is_now and not is_now <= was

    # -- what comes of a key --------------------------------------------------------------------------------------------------------

    def comes_to(self, look: int, key: str) -> Outcome | None:
        """By how much she goes by the key from a look, and how she looks then: as seen, or as told by what is a quarter round from it."""
        if (look, key) not in self._told:
            many = self.went.get((look, key))
            self._told[look, key] = many.most_common(1)[0][0] if many else self._told_by_turning(look, key)
        return self._told[look, key]

    def step(self, key: str) -> tuple[int, int] | None:
        """By how much the key takes her as she looks now, or from another of her looks, if it takes her anywhere."""
        if self.now is not None and (known := self.comes_to(self.now[0], key)) is not None and known[0] != (0, 0):
            return known[0]
        return next((by for (_look, one), many in self.went.items() if one == key for by, _to in many if by != (0, 0)), None)

    def _forget_what_it_told(self) -> None:
        self._told.clear()
        self._votes.clear()

    def seen(self, look: int, key: str) -> bool:
        return (look, key) in self.went

    def _told_by_turning(self, look: int, key: str) -> Outcome | None:
        """What is known of another look or key, turned round until it is this one."""
        if not self._votes:
            self._votes = {named: self._agrees(named) for named in (False, True)}
        votes = self._votes
        for named in sorted(votes, key=lambda one: -votes[one]):
            if votes[named] >= 0 and (found := self._by_turning(look, key, named)) is not None:
                return found
        return None

    def _agrees(self, named: bool) -> int:
        """How often what is known agrees with what else is known, turned round; less than nothing where it does not."""
        agrees = 0
        for look, key in list(self.went):
            told = self._by_turning(look, key, named)
            if told is not None:
                if told != self.went[look, key].most_common(1)[0][0]:
                    return -1
                agrees += 1
        return agrees

    def _by_turning(self, look: int, key: str, named: bool) -> Outcome | None:
        for (other, pressed), many in self.went.items():
            if (other, pressed) == (look, key) or self.signs[other] != self.signs[look]:
                continue
            (by, to), _often = many.most_common(1)[0]
            turned = pressed
            for quarters in range(1, 4):
                if named:
                    if turned not in NEXT_ROUND:
                        break
                    turned = NEXT_ROUND[turned]
                if turned != key:
                    continue
                was, is_now, step = _a_step_turned(self.looks[other], self.looks[to], by, quarters)
                if was == self.looks[look] and (number := self._number(is_now, self.signs[to])) is not None:
                    return step, number
        return None

    def keys(self) -> list[str]:
        """The keys that have done something to her."""
        return sorted({key for _look, key in self.went}, key=lambda key: (key not in NEXT_ROUND, key))
