"""She goes as she looks: what every key comes to is learned for each look of hers, and what is there is met by her whole figure.

Where that holds, her figure is followed by its looks and by nothing else, and what was read of her keys before is dropped: it was read
off a part of her, or off one of her looks.
"""
from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import numpy as np

from core.agency.how_she_goes_as_she_looks import LARGEST
from core.agency.the_rules_of_a_waiting_world import EDGE, Place, Shape, square_of
from core.agency.what_goes_on_there import GoesOnThere
from core.agency.what_is_there import Act

logger = logging.getLogger(__name__)

__all__ = ["GoesByHerLook"]

#: So often has a key to have done nothing in a look, each time somewhere else, to be left alone in it.
DOES_NOTHING = 3


class GoesByHerLook(GoesOnThere):
    """One such world, as far as her ways hang on how she looks."""

    def _goes_by_her_look(self, key: str, before: np.ndarray, after: np.ndarray) -> bool:
        """Learn from the key what it does from the look she had. Whether her ways are read so."""
        by_look = self.rules.by_look
        was, held = by_look.now, by_look.holds
        told = by_look.comes_to(was[0], key) if was is not None and held else None
        at_first = was is None and self.rules.bears.way is None
        by_look.saw(key, before, after, self.counts, self.ground, self._figures_in(before) if at_first else None,
                    self._figures_in(after) if at_first else None, self.rules.pushed | self.rules.carried.keys())
        if not by_look.settle(self.body is None and not self.rules.steps, bool(self.rules.slick) or self.rules.bears.way is not None or by_look.lies_about(after)) or by_look.now is None:
            if held and (self.body is None or len(self.body.found(after)) != 1):
                # Her ways do not hang on her look after all. She is still what she was taken for where that shows, and in one place alone.
                self.body = None
            return False
        look, at = by_look.now
        if was is None or not held or self.body not in by_look.looks:
            self._take_up_her_looks(after)
        elif (look, at) == was:
            self._was_kept_as_she_was(was, key, told)
        else:
            self._went_as_she_looks(was, key, after)
        if told is not None and told != ((at[0] - was[1][0], at[1] - was[1][1]) if was is not None else None, look):
            self.plan.clear()
        self.body, self.at, self.facing = by_look.looks[look], at, key
        return True

    def _figures_in(self, picture: np.ndarray) -> list[tuple[Shape, Place]]:
        return [(kind, at) for kind, at in self._things_in(picture, with_her=True) if len(kind.drawn) <= LARGEST * picture.size]

    def _take_up_her_looks(self, after: np.ndarray) -> None:
        """From now on she goes as she looks. What was read of her keys and of what lets her in without that no longer holds."""
        rules, (look, at) = self.rules, self.rules.by_look.now or (0, (0, 0))
        for read in (rules.steps, rules.slides, rules.gates, rules.by_way, rules.onto, rules.kept_out, rules.let_in, rules.solid, rules.entered, rules.carried_on, rules.rested,
                     rules.turns, self.stopped, self.came_onto, self.came_onto_as, self.leads_to, self.given_up, self.plan, self.been,
                     self.as_she_looked):
            read.clear()
        self.body, self.at, self.held = rules.by_look.looks[look], at, None
        if rules.by_look.under:
            # What shows where she was is the ground she goes about on, whatever most of the picture is.
            self.walks_on = self.floor = self.ground = Counter(rules.by_look.under.values()).most_common(1)[0][0]
        self.still = self._but_for_her_figure(after)
        self.things = self._things_in(after)
        self.first, self.first_look = self.first or at, self.first_look or self.body

    def _what_is_met(self, shape: Shape, at: Place) -> tuple[set[Shape], set[int]]:
        """The things and the colours that a figure standing there would lie over."""
        kinds = {self.things[number][0] for number in self._on_the_way(shape, at, (0, 0))}
        return kinds, self._lies_under(shape, at) - {self.ground}

    def _was_kept_as_she_was(self, was: tuple[int, Place], key: str, told: tuple[Place, int] | None) -> None:
        """The key did nothing. Where it is known what it does, something that lay there has kept her out."""
        by_look, (look, at) = self.rules.by_look, was
        if told is None or told == ((0, 0), look):
            self.nothing_came.add((look, key, at))
            return
        self.stopped[at, key, None] = self._looks_ahead(at, key, None, self.picture)
        kinds, colours = self._what_is_met(by_look.looks[told[1]], (at[0] + told[0][0], at[1] + told[0][1]))
        shut: list[Any] = [*(kind for kind in kinds if kind not in self.rules.entered), *(colour for colour in colours if not self.rules.let_in[colour])]
        for what in shut:
            if isinstance(what, Shape):
                if len(shut) == 1:
                    self.rules.solid.add(what)
            elif len(shut) == 1 or what == EDGE or not any(isinstance(one, Shape) for one in shut):
                self.rules.kept_out[what] += 1

    def _went_as_she_looks(self, was: tuple[int, Place], key: str, after: np.ndarray) -> None:
        """What she came onto lets her in, and what she left shows again."""
        by_look = self.rules.by_look
        look, at = by_look.now or was
        kinds, colours = self._what_is_met(by_look.looks[look], at)
        for kind in kinds:
            self.rules.entered.add(kind)
            self.rules.solid.discard(kind)
            self.rules.opening.let_her_in(kind, self.rules.taken_now)
            self.looked_on.add((kind, look))
        for colour in colours:
            self.rules.let_in[colour] += 1
            if self.rules.kept_out[colour]:
                self.rules.opening.let_her_in(square_of(colour), self.rules.taken_now)
        self.been.add(at)
        self.been |= {where for kind, where in self.things if kind in kinds and by_look.looks[look].meets(at, kind, where)}
        for place in by_look.looks[was[0]].squares(was[1]).keys() - by_look.looks[look].squares(at).keys():
            self.still[place] = after[place]

    # -- what to find out -----------------------------------------------------------------------------------------------------------

    def _not_tried_in(self, look: int, at: Place) -> str | None:
        """A key of which it is not known what it does from that look, and which has not been tried there."""
        by_look = self.rules.by_look
        return next((key for key in self.keys if by_look.comes_to(look, key) is None and (look, key, at) not in self.nothing_came
                     and sum(one[:2] == (look, key) for one in self.nothing_came) < DOES_NOTHING), None)

    def _try_a_key_in_this_look(self) -> Act | None:
        """A key that she has not tried as she looks now."""
        if not self.rules.by_look.holds or self.body is None or (key := self._not_tried_in(self._her_look(), self.at)) is None or self._goes_by_a_part():
            return None
        self.why = f"{key} has not been tried in this look"
        return Act(key)

    def _try_a_key_in_another_look(self) -> Act | None:
        """The nearest way to where she has a look, or stands, in which a key can be tried that has not been."""
        if not self.rules.by_look.holds or self.body is None or self._goes_by_a_part():
            return None
        world, now, _numbers = self._world()
        return self._take(world.way(now, self._keys_that_go(), lambda _was, then, _key, _sure: self._not_tried_in(then.look, then.at) is not None),
                          "to try a key in another look")

    def _be_on_it_in_each_look(self) -> Act | None:
        """Onto what lets her in, looking as she has not looked on it."""
        if not self.rules.by_look.holds or self.body is None:
            return None
        world, now, _numbers = self._world()
        lie = [(kind, at) for kind, at in self.things if kind in self.rules.entered and kind not in self.rules.taken]
        return self._take(world.way(now, self._keys_that_go(), lambda was, then, _key, _sure: (then.at, then.look) != (was.at, was.look) and any(
            (kind, then.look) not in self.looked_on and self.rules.by_look.looks[then.look].meets(then.at, kind, at) for kind, at in lie)),
            "on that as she has not looked on it")
