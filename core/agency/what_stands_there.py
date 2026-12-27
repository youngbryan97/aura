"""What stands in a world that waits for her, and how it stands: her own thing, what she holds, the other things and the ground.

The picture (core/perception/a_picture_that_waits.py) is taken apart once, as a stage begins, and followed from there on. A thing
is known again by how it is drawn, and what lies under it by what showed there before it came or after it had gone.

Nothing here knows a game.
"""
from __future__ import annotations

import logging
from collections import Counter, defaultdict, deque
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.agency.the_rules_of_a_waiting_world import EDGE, Place, Shape, Standing
from core.agency.what_is_there import A_THING, LARGEST, Act, SeesWhatIsThere
from core.agency.what_lies_there_then import Held
from core.perception.a_picture_that_waits import NEARLY_ALL, Change, Patch, patches

logger = logging.getLogger("Aura.AWorldThatWaits")

__all__ = ["StandsThere", "NamesWhatIsDone"]

#: The most of her own size that a speck of the floor is, and the fewest of them there are.
SPECK = 0.125
SPECKS = 3
#: How likely a step is that she knows will take her nowhere: less than anything else, however often nothing has come of that.
KNOWN = 1_000_000
#: How likely a press is on a place that nothing speaks for.
ANYWHERE = 4
#: Marks a square of the floor that something she has taken away since was on.
A_THING_LAY_THERE = -1


def _not_toward(sent: tuple[tuple[Any, ...], Shape, Place, Place, Place]) -> bool:
    """Whether a thing went another way than to where the press was."""
    _kind, shape, was, at, by = sent
    to = at[0] - was[0] - (shape.tall - 1) / 2, at[1] - was[1] - (shape.wide - 1) / 2
    along = to[0] * by[0] + to[1] * by[1]
    return along <= 0 or along ** 2 < (to[0] ** 2 + to[1] ** 2) * (by[0] ** 2 + by[1] ** 2) / 2


@dataclass
class NamesWhatIsDone(SeesWhatIsThere):
    """What her acts are called and remembered by, and what lies before her when she does one."""

    def _floor_there(self, at: Place) -> int | None:
        """The one colour of the floor at a place she can stand on, as it was before anything was done here."""
        there = self.still_first[at[0]:at[0] + self.hers.tall, at[1]:at[1] + self.hers.wide].copy()
        for kind, lay in self.things_first:
            for down, across in kind.squares(lay) if kind in self.rules.taken else ():
                if 0 <= down - at[0] < there.shape[0] and 0 <= across - at[1] < there.shape[1]:
                    there[down - at[0], across - at[1]] = A_THING_LAY_THERE
        known = np.unique(there[there != A_THING_LAY_THERE])
        return int(known[0]) if len(known) == 1 else None

    def has_done(self, act: Act) -> None:
        """An act of hers that she goes through again in her head."""
        self._acts_done.append(act)

    def cannot(self, act: Act) -> None:
        """What cannot be done as things stand: it is as if it had changed nothing."""
        here = self.state(self.picture)
        self.tried[here][act] = here
        self.plan.clear()

    def _known_by_what_is_pressed(self) -> None:
        """What is open and what was tried in every state she knows, now that presses she took for several are one."""
        for state in list(self.open):
            shown = self._picture_of(state)
            wholes = self.as_one.those(shown, self.ground)
            if wholes and self.open[state]:
                self.tried[state] = {self.as_kept(act, shown): to for act, to in self.tried.get(state, {}).items()}
                self.open[state] = self._what_can_be_done(shown)

    def _these_only_count(self, squares: np.ndarray) -> None:
        """What has turned out only to count tells no two states apart, and that it changed was never news."""
        if not squares.any():
            return
        self.counts |= squares
        self._known_without_what_counts()
        self.changed_elsewhere.only_counts(self.counts)

    def _known_without_what_counts(self) -> None:
        """The states she knows, told apart by nothing that has turned out only to count."""
        def as_now(state: bytes) -> bytes:
            shown = self._picture_of(state)
            return bytes(np.where(self.counts, EDGE, shown).astype(self.picture.dtype).tobytes())

        tried: dict[bytes, dict[Act, bytes]] = defaultdict(dict)
        for state, acts in self.tried.items():
            tried[as_now(state)].update({act: as_now(to) for act, to in acts.items()})
        self.tried = tried
        self.under_one_look.forget()
        self.open = {as_now(state): list(acts) for state, acts in self.open.items()}
        self.this_time = {(as_now(state), act) for state, act in self.this_time}
        self.lost = Counter({(as_now(state), act): often for (state, act), often in self.lost.items()})
        self.stood_in = {as_now(state): at for state, at in self.stood_in.items()}
        self.began = as_now(self.began)

    def movable(self) -> list[int]:
        return [number for number, (kind, _at) in enumerate(self.things) if kind in self.rules.pushed or kind in self.rules.carried]

    def _lies_under(self, shape: Shape, at: Place) -> set[int]:
        """The colours of no thing on the squares it lies on there."""
        rows, columns = self.still.shape
        others = {place for kind, where in self.things for place in kind.squares(where)}
        return {int(self.still[place]) if 0 <= place[0] < rows and 0 <= place[1] < columns else EDGE for place in shape.squares(at).keys() - others}

    def _into(self, shape: Shape, at: Place, step: Place) -> set[int]:
        """The colours of the squares it would come into that are of no thing."""
        rows, columns = self.still.shape
        own = shape.squares(at).keys() | {place for kind, where in self.things for place in kind.squares(where)}
        return {int(self.still[to]) if 0 <= to[0] < rows and 0 <= to[1] < columns else EDGE
                for down, across in shape.squares(at) if (to := (down + step[0], across + step[1])) not in own}

    def _has_room_behind(self, kind: Shape, at: Place, step: Place, but_for: Collection[Shape] = ()) -> bool:
        """Whether nothing is known to stand where a thing would go that went that way, ``but_for`` what may have gone from there by then."""
        return all(self.rules.opens(colour, self.ground) for colour in self._into(kind, at, step)) and all(
            self.things[other] == (kind, at) or self.things[other][0] in but_for for other in self._on_the_way(kind, at, step))

    def faced(self) -> frozenset[Any]:
        """What she faces, as it was drawn when the stage began: the things, and the colours that are of no thing."""
        step = self.rules.step(self.facing) if self.facing else None
        if step is None or self.body is None:
            return frozenset()
        return frozenset(self._into(self.body, self.at, step) - {self.ground} | {self.things[number][0] for number in self._on_the_way(self.body, self.at, step)})

    def _on_the_way(self, shape: Shape, at: Place, step: Place) -> list[int]:
        to = set(shape.squares((at[0] + step[0], at[1] + step[1])))
        if step != (0, 0):
            to -= shape.squares(at).keys()
        return [number for number, (kind, where) in enumerate(self.things) if to & kind.squares(where).keys()]

    def goes_onto_something(self, shape: Shape, at: Place, step: Place) -> bool:
        """Whether a figure standing there comes onto a thing by the step."""
        return bool(self._on_the_way(shape, at, step))

    def _thing_faced(self) -> int | None:
        step = self.rules.step(self.facing) if self.facing and self.body is not None else None
        met = self._on_the_way(self.hers, self.at, step) if step else []
        if len(met) < 2:
            return met[0] if met else None
        for number in met:
            if (kind := self.things[number][0]) in self.rules.carried and all(
                    self.things[other][0].colours <= self.rules.seen_on.get(kind, set()) for other in met if other != number):
                # What she can take hold of, on what such things lie on.
                return number
        # What lies on one of them is no other thing she faces.
        largest = max(met, key=lambda number: len(self.things[number][0].drawn))
        kind, at = self.things[largest]
        own = kind.squares(at).keys()
        return largest if all(self.things[number][0].squares(self.things[number][1]).keys() <= own for number in met) else None

    @property
    def _last_keys(self) -> list[Act]:
        return self._acts_done[-3:]

    @staticmethod
    def _pressed_on(picture: np.ndarray, at: Place) -> Patch:
        return next(patch for patch in patches(picture, [int(picture[at])]) if any(at == place for place in zip(*patch.places, strict=True)))

    def as_kept(self, act: Act, picture: np.ndarray) -> Act:
        """The act by the name it is remembered by: a press anywhere on a key that is drawn is that key, and one anywhere on what
        answers as one is a press on that."""
        act = self.by_name(act, picture)
        whole = None if act.at is None else self.as_one.whole(picture, act.at, self.ground)
        return act if whole is None else Act(act.key, whole.middle)

    def by_name(self, act: Act, picture: np.ndarray) -> Act:
        """The key that is drawn where she presses, if one is."""
        if act.at is None or not self.where_pressed:
            return act
        on = self._pressed_on(picture, act.at).kind
        return next((Act(name) for name in self.where_pressed if self.buttons[name] == on), act)

    def _is_a_button(self, patch: Patch, at: Place, after: np.ndarray, change: Change) -> None:
        """A press on something that stays as it is, and sends another thing a step that is not its way to the press: what was
        pressed is a key drawn on the page. All that send the same thing as far are. Where something else of that colour has come to lie over
        it, it has not stayed as it is."""
        if len(change.went) != 1 or not (after[patch.places] == patch.colour).all() or patch.size > A_THING * after.size or self._pressed_on(after, at).kind != patch.kind:
            return
        thing = change.went[0]
        if len(thing.drawn) > LARGEST * after.size or at in thing.drawn:
            return
        shape, was = Shape.of(thing.drawn)
        self.sent.append((patch.kind, shape, was, at, thing.by))
        far = abs(thing.by[0]) + abs(thing.by[1])
        alike = [one for one in self.sent if one[1] == shape and abs(one[4][0]) + abs(one[4][1]) == far]
        if not any(_not_toward(one) for one in alike) or len({one[4] for one in alike}) < 2:
            return
        for kind, _shape, _was, _at, by in alike:
            name = next((name for name, known in self.buttons.items() if known == kind), f"button {len(self.buttons) + 1}")
            if name not in self.buttons:
                logger.info("a press on a thing of colour %s sends hers %s", kind[0], by)
                self.buttons[name] = kind
            self.rules.steps[name][by] = 1
        cut = {kind[1] for kind in self.buttons.values()}
        for patch in patches(after):
            # What is cut like them and did nothing may be another of them, that had nowhere to send it.
            did = self.pressed.get(patch.kind)
            if patch.shape in cut and patch.kind not in self.buttons.values() and did and set(did) == {"nothing"}:
                name = f"button {len(self.buttons) + 1}"
                self.buttons[name] = patch.kind
                self.tried_at[name].add(was)
        if self.body is None:
            self.body, self.at, self.first, self.first_look = shape, (was[0] + thing.by[0], was[1] + thing.by[1]), was, shape
            self._what_she_stood_on(was, after)
            self._without_her_own(was)
        self._which_buttons(after)

    def _looks_ahead(self, at: Place, key: str, in_hand: Held, picture: np.ndarray) -> bytes:
        """How what she, and what she holds, would come onto by the key looks."""
        step = self.rules.step(key) or (0, 0)
        rows, columns = picture.shape
        own = set(self.hers.squares(at))
        if in_hand is not None:
            own |= in_hand[0].squares((at[0] + in_hand[1][0], at[1] + in_hand[1][1])).keys()
        to = {(down + step[0], across + step[1]) for down, across in own} - own
        looks: np.ndarray = np.array([picture[place] if 0 <= place[0] < rows and 0 <= place[1] < columns else EDGE for place in sorted(to)], np.int32)
        return looks.tobytes()

    @property
    def stood(self) -> set[Place]:
        """Every square her thing has covered since the stage began."""
        return {place for at in self.been for place in self.hers.squares(at)}

    def _what_was_under_her(self, after: np.ndarray) -> None:
        """What she came out at when something sent her on lay under her, and seemed to have gone from there to where she had been."""
        others = [(kind, at) for kind, at in self.things if kind != self.body]
        taken = {place for kind, at in others for place in kind.squares(at)}
        for kind in {kind for kind, _at in others}:
            self.things += [(kind, at) for at in kind.told_apart(after) if taken.isdisjoint(kind.squares(at))]

    def _leave_there_what_stayed(self, after: np.ndarray) -> None:
        """What was read as one with her where she began, and has stayed there, is a thing of its own. A pile that is moved by presses
        is known by the whole of it."""
        if self.body is None or self.first is None or self.presses:
            return
        hers = self.body.squares(self.first)
        for number, (whole, where) in enumerate(self.things):
            lay = whole.squares(where)
            rest = {place: colour for place, colour in lay.items() if place not in hers}
            if rest and hers.items() <= lay.items() and all(
                    place[0] < after.shape[0] and place[1] < after.shape[1] and after[place] == colour for place, colour in rest.items()):
                self.things[number:number + 1] = [(self.body, self.first), *map(Shape.of, self._pieces_of(rest, whole.colours, after.shape))]
                return

    def _leave_there_what_it_lay_against(self, number: int, went: Place, after: np.ndarray) -> None:
        """A thing went, and what was read as one with it shows where it was still, and not where it would have gone with it: that is a thing
        of its own. What lies under another as the stage begins is read as one with it until then."""
        kind, at = self.things[number]
        rows, columns = after.shape

        def shows(place: Place, colour: int) -> bool:
            return 0 <= place[0] < rows and 0 <= place[1] < columns and after[place] == colour

        lay = kind.squares(at)
        rest = {place: colour for place, colour in lay.items() if shows(place, colour) and not shows((place[0] + went[0], place[1] + went[1]), colour)}
        gone = {place: colour for place, colour in lay.items() if place not in rest}
        if not rest or not gone or not all(shows((down + went[0], across + went[1]), colour) for (down, across), colour in gone.items()):
            return
        left, parts = Shape.of(gone), [Shape.of(piece) for piece in self._pieces_of(rest, kind.colours, after.shape)]
        self.things[number] = left
        self.things += [part for part in parts if part not in self.things]
        self.things_first = [one for thing in self.things_first for one in ([left, *parts] if thing == (kind, at) else [thing])]

    def _what_she_stood_on(self, at: Place, after: np.ndarray) -> None:
        """What shows where she was is the ground she goes about on, whatever most of the picture is. Where she leaves something
        else behind her than she goes into, what she goes into is. Where she was sent on before she knew herself, it is where she began."""
        was, now = self.hers.squares(at if self.first is None else self.first).keys(), self.hers.squares(self.at).keys()
        left = Counter(int(after[place]) for place in was - now)
        into = Counter(int(self.picture[place]) for place in now - was if place[0] < after.shape[0] and place[1] < after.shape[1])
        if len(left) == 1 and len(into) == 1 and left.keys() != into.keys() and next(iter(into)) not in self.rules.let_in:
            self.rules.leaves, left = next(iter(left)), into
        colour, many = left.most_common(1)[0] if left else (self.ground, 0)
        if left and many >= NEARLY_ALL * sum(left.values()):
            # A floor may have specks in it, and there may be two of them.
            if colour != self.ground and not self.rules.let_in[self.ground]:
                self.floor = self.ground = colour
                # Where something had gone from, the other colour was taken to lie.
                self.still = self.picture.copy()
                self.things = self._things_in(self.picture)
                if self.first not in (None, at):
                    self._what_was_under_her(after)
            self.walks_on = colour
        self._leave_there_what_stayed(after)
        self.things_first = [(kind, where) for kind, where in self.things if where != at or self._came_out_from_under_her(kind, where, after)]

    def _goes_from_place_to_place(self) -> bool:
        """Whether every step takes her clear of where she was, so that the floor is made of places side by side."""
        steps = [step for key in self.keys if (step := self.rules.step(key))]
        return bool(steps) and all((down == 0 or abs(down) >= self.hers.tall) and (across == 0 or abs(across) >= self.hers.wide) for down, across in steps)

    def _is_foretold_of_the_part(self, place: Place) -> bool:
        return self._goes_by_a_part() and self.made_of_a_part.is_foretold(("press", place), self.picture, self.counts, self.near.parts_shown())

    def _goes_by_a_part(self) -> bool:
        """Whether a part of the picture is to be made as it is shown, by what she does from outside it."""
        return (self.body is None or not self._goes_from_place_to_place()) and self.made_of_a_part.is_asked_for(self.picture, self.counts, self.near.parts_shown())

    def _her_size(self) -> tuple[int, int]:
        return self.hers.tall, self.hers.wide

    def _where_things_stand(self, things: Iterable[tuple[Shape, Place]] | None = None) -> np.ndarray:
        """The squares that anything stands on which is neither she nor the wall."""
        self.does_beside.steps = tuple(sorted({step for key in self.keys if (step := self.rules.step(key)) is not None}))
        there: np.ndarray = np.zeros(self.picture.shape, bool)
        for kind, at in self.things if things is None else things:
            for down, across in kind.squares(at):
                there[down, across] = True
        return there


@dataclass
class StandsThere(NamesWhatIsDone):
    """One such world as it stands before her, with all that she has found out of it."""

    def _unless_in_a_ring(self, act: Act) -> Act | None:
        """The act, unless she has done it with things standing the same since the stage began."""
        return None if (self.state(self.picture), act) in self.this_time or self._does_nothing(act) else act

    @staticmethod
    def _within(kind: Shape, at: Place, there: list[tuple[Shape, Place]]) -> bool:
        return any(place[0] <= at[0] and place[1] <= at[1] and at[0] + kind.tall <= place[0] + to.tall
                   and at[1] + kind.wide <= place[1] + to.wide for to, place in there)

    def _left_to_do(self, state: bytes) -> tuple[int, Act] | None:
        """The likeliest act that has not been tried in a state, and how likely: the lower the likelier. What has been tried goes off
        the list. A step into what looks as what has always kept her out looked comes after all else, and so do one to where she has been and a
        press where one has lost the stage."""
        acts, tried = self.open[state], self.tried.get(state, {})
        while acts and acts[0][1] in tried:
            acts.pop(0)
        best: tuple[int, Act] | None = None
        for rank, act in acts:
            if act in tried or (rank == 0 and (self._keeps_her_out(state, act.key) or self._comes_to_what_she_knows(state, act.key)
                                               or self._is_the_end_of_her(state, act.key))):
                continue
            likely = self._as_it_has_answered(state, rank, act)
            if best is None or likely < best[0]:
                best = likely, act
            if rank == 0 or likely <= 1:
                break
        return best if best is not None and best[0] < KNOWN else (KNOWN, acts[0][1]) if acts else None

    def _as_it_has_answered(self, state: bytes, rank: int, act: Act) -> int:
        """How likely an act is, the lower the likelier: a press where one has done something is, however things stood then, and one is the
        less so the more often nothing came of it, or it has lost the stage. One place of the open ground is as good as another: where nothing
        came of a press on one, the next is the less likely too. And a thing that has been pressed is likely to do the same wherever on it one
        presses."""
        if act.at is None:
            return rank
        if act.at in self.lost_at and (lost := self._has_lost(self._picture_of(state), act.at)):
            return min(1 + lost, KNOWN)
        if act.at in self.answered_at:
            return min(rank, 1)
        # One of a kind that has answered elsewhere may only want something she has not got yet. The more it has been pressed in vain, however
        # things stood, the less likely that is.
        if rank <= 1:
            return min(rank, 1) + self.silent_at[act.at]
        if rank < ANYWHERE:
            return rank + self.silent_at[act.at]
        bare = self._picture_of(state)[act.at] == self.ground
        return rank + (self.in_vain[not bare] if bare or act.at in self.pressed_once else self.silent_at[act.at])

    def _has_lost(self, picture: np.ndarray, at: Place) -> int:
        """How often a press there has lost the stage with that place looking as it does in the picture."""
        return self.lost_at[at][self._pressed_on(picture, at).kind] if at in self.lost_at else 0

    def _is_the_end_of_her(self, state: bytes, key: str) -> bool:
        """Whether the key is a step onto what the stage has been lost on, and that stays where it is."""
        if self.body is None or state not in self.stood_in or not (step := self.rules.step(key)):
            return False
        at, looked = self.stood_in[state]
        picture, to = self._picture_of(state), (at[0] + step[0], at[1] + step[1])
        stays = self.rules.deadly - self.rules.alive
        return any(kind in stays and kind.shows(picture, where) >= 1.0 and looked.meets(to, kind, where) for kind, where in self.things)

    def _keeps_her_out(self, state: bytes, key: str) -> bool:
        if self.body is None or state not in self.stood_in or not self.rules.step(key) or key in self.rules.slides:
            return False
        at, looked = self.stood_in[state]
        ahead = looked, self._looks_ahead(at, key, None, self._picture_of(state))
        return ahead in self.kept_by and ahead not in self.let_by

    def _borne_to(self, at: Place, step: Place) -> Place:
        """Where a key that takes her by the step leaves her, with what bears her after it."""
        if (way := self.rules.bears.way) is None:
            return at[0] + step[0], at[1] + step[1]
        return way.goes(at, step, lambda to: self._lets(self.hers, to))

    def _lets(self, kind: Shape, at: Place) -> bool:
        """Whether a thing that goes about by itself can come there, as far as is known of what keeps things out."""
        rows, columns = self.still.shape
        onto = self.rules.others_onto.get(kind, {})

        def shut(what: Shape | int) -> bool:
            seen = onto.get(what)
            return not seen if seen is not None else (self.rules.lets_onto(what) if isinstance(what, Shape) else self.rules.opens(what, self.ground)) is False

        return all(0 <= down < rows and 0 <= across < columns and not shut(int(self.still[down, across])) for down, across in kind.squares(at)) and not any(
            other != kind and other not in self.rules.alive and shut(other) and kind.meets(at, other, where) for other, where in self.things)

    def _under_her(self, at: Place) -> set[int]:
        """The colours that lie where she would be."""
        rows, columns = self.still.shape
        return {int(self.still[place]) for place in self.hers.squares(at) if 0 <= place[0] < rows and 0 <= place[1] < columns}

    def _comes_to_what_she_knows(self, state: bytes, key: str) -> bool:
        """Whether the key is a step into what has always let her in, and with her there things stand as they have stood before."""
        if self.body is None or state not in self.stood_in or key in self.rules.slides or not (step := self.rules.step(key)):
            return False
        at, looked = self.stood_in[state]
        picture = self._picture_of(state)
        ahead = looked, self._looks_ahead(at, key, None, picture)
        if ahead not in self.let_by or ahead in self.kept_by:
            return False
        return self._with_her_at(picture, looked, at, self._borne_to(at, step)) in self.open

    def _with_her_at(self, picture: np.ndarray, looked: Shape, at: Place, to: Place) -> bytes:
        """The state with her thing gone from the one place to the other and nothing else otherwise. Of nothing where it does not fit."""
        then = picture.copy()
        for place in looked.squares(at):
            then[place] = self.still[place]
        for place, colour in looked.squares(to).items():
            if not (0 <= place[0] < then.shape[0] and 0 <= place[1] < then.shape[1]):
                return b""
            then[place] = colour
        return self.state(then)

    def _has_stood_so(self, now: Standing, then: Standing) -> bool:
        """Whether she has been there on this stage, before it was last begun, with all else as it is now."""
        return then.shows == now.shows and then.things == now.things and self._with_her_at(self.picture, self.hers, now.at, then.at) in self.open

    def _way_to(self, wanted: set[bytes], start: bytes) -> tuple[bytes, tuple[Act, ...]] | None:
        queue: deque[bytes] = deque([start])
        came: dict[bytes, tuple[bytes, Act] | None] = {start: None}
        while queue:
            at = queue.popleft()
            if at in wanted:
                acts, before = [], came[at]
                while before is not None:
                    acts.append(before[1])
                    before = came[before[0]]
                return at, tuple(reversed(acts))
            for act, to in self.tried.get(at, {}).items():
                if to not in came:
                    came[to] = at, act
                    queue.append(to)
        return None

    def _what_is_only_a_speck(self, was: Place, lay: np.ndarray, after: np.ndarray) -> None:
        """What is small beside her, lies about in many places, and shows where she was as it did before she came is part of the
        floor's own drawing, and nothing that stands on it."""
        left = self.hers.squares(was).keys() - self.hers.squares(self.at).keys()
        specks = {kind for kind, many in Counter(kind for kind, _at in self.things).items() if many >= SPECKS and len(kind.drawn) <= SPECK * len(self.hers.drawn)}
        for kind in specks - self.rules.specks - self.rules.pushed - self.rules.carried.keys() - self.rules.taken:
            if any(kind.squares(at).keys() <= left and kind.shows(lay, at) == 1.0 for at in kind.alone(after)):
                self.rules.specks.add(kind)
                self.rules.alive.discard(kind)
                self.things = [thing for thing in self.things if thing[0] != kind]
                self.things_first = [thing for thing in self.things_first if thing[0] != kind]
                self.missing.pop(kind, None)

    def _marks_show(self, picture: np.ndarray) -> bool:
        if self.taken is None:
            return False
        beside = max(self.taken.mask.shape) // 2 + 1
        top, left, past_down, past_across = self.taken.box
        return np.array_equal(self.marks, picture[top - min(top, beside):past_down + beside, left - min(left, beside):past_across + beside])

    def _does_nothing(self, act: Act) -> bool:
        """Whether she has seen it change nothing, things standing as they do."""
        here = self.state(self.picture)
        return self.tried.get(here, {}).get(act) == here
