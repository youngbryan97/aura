"""Which way each key goes, where that is not the way it is named for, or where its name says nothing of it.

A thing of hers goes one way at each key and another at the next. What goes about by itself goes as it likes, whatever the key. So the
things that went are held against the keys that were pressed: one that has gone a way of its own at every key, and the same at the same
key, answers to them, and the way it went is what the key is for. The names stand where something has gone as they say at as many. A key
that has taken nothing anywhere yet is taken to go back the way its opposite went, and where that is not known either, a way that is left.
Where it did nothing with that way open before her, it goes another. What is seen later is held against it again.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

from core.agency.the_rules_of_a_waiting_world import WAYS, Place

__all__ = ["WhichWayAKeyGoes"]

NAMED = {way: name for name, way in WAYS.items()}
#: So many keys have to have taken a thing as many ways.
ENOUGH = 2


def _back(name: str) -> str:
    return NAMED[-WAYS[name][0], -WAYS[name][1]]


@dataclass
class WhichWayAKeyGoes:
    keys: tuple[str, ...]
    #: By its key: the way it goes, as the key for that way is named. Empty where the keys go as they are named.
    goes: dict[str, str] = field(default_factory=dict)
    #: By the kind of thing and the key: how often it went which way.
    went: dict[Hashable, dict[str, Counter[str]]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(Counter)))
    pressed: set[str] = field(default_factory=set)
    #: The keys whose way has been seen, and not only taken from the others'.
    sure: set[str] = field(default_factory=set)
    #: By the act, the key that did nothing and the ways that were open to her then.
    nothing: dict[int, tuple[str, frozenset[str]]] = field(default_factory=dict)

    @property
    def for_a_way(self) -> tuple[str, ...]:
        """The keys that may be for a way: those named for one, or all where none is."""
        return tuple(key for key in self.keys if key in WAYS) or self.keys

    def known(self, hers: bool) -> bool:
        """Whether there is nothing more to find out: ``hers`` is whether a thing answers to the keys as they are taken now."""
        return hers and self.pressed == set(self.for_a_way) and self.sure >= self.goes.keys()

    def named(self, key: str) -> str:
        """The key by the way it goes."""
        return self.goes.get(key, key)

    def key(self, named: str) -> str:
        """The key that goes the way."""
        return next((key for key, name in self.goes.items() if name == named), named)

    def by_themselves(self) -> set[Hashable]:
        """The kinds of thing that have gone otherwise than the keys say, where another has gone as they say at more of them. Of one that
        has gone two ways at the same key, one key is enough that has taken another as it says."""
        as_said = {kind: sum(set(seen) == {self.named(key)} for key, seen in at.items()) for kind, at in self.went.items()}
        most = max((many for kind, many in as_said.items() if many == len(self.went[kind])), default=0)
        as_it_likes = {kind for kind, at in self.went.items() if any(len(seen) > 1 for seen in at.values())}
        return {kind for kind, many in as_said.items() if many < min(most, len(self.went[kind])) and (most >= ENOUGH or kind in as_it_likes)}

    def saw(self, key: str, went: Iterable[tuple[Hashable, Place]]) -> bool:
        """Takes in what went where at a key. Whether the keys are for other ways now than they were taken to be for."""
        if key not in self.for_a_way:
            return False
        self.pressed.add(key)
        for kind, by in went:
            if (way := NAMED.get((int(np.sign(by[0])), int(np.sign(by[1]))))) is not None:
                self.went[kind][key][way] += 1
        if self.pressed != set(self.for_a_way):
            return False
        was, self.goes = self.goes, self._settled()
        return was != self.goes

    def _settled(self) -> dict[str, str]:
        best: tuple[tuple[int, int], dict[str, str]] = ((0, 0), {})
        as_named = 0
        for at in self.went.values():
            ways = {key: next(iter(seen)) for key, seen in at.items() if len(seen) == 1}
            if len(ways) < len(at) or len(set(ways.values())) < len(ways):
                continue
            if all(key == way for key, way in ways.items()):
                as_named = max(as_named, len(ways))
                continue
            often = len(ways), sum(seen.total() for seen in at.values())
            if len(ways) >= ENOUGH and often > best[0]:
                best = often, ways
        ways = best[1] if len(best[1]) > as_named else {}
        self.sure = set(ways)
        return self._with_the_rest(ways)

    def did_nothing(self, act: int, key: str, open_to_her: Iterable[str]) -> bool:
        """Takes in that a key has left her where she was. Whether the keys are for other ways now."""
        if key in self.sure or key not in self.goes:
            return False
        self.nothing[act] = key, frozenset(open_to_her)
        was, self.goes = self.goes, self._with_the_rest({one: way for one, way in self.goes.items() if one in self.sure})
        return was != self.goes

    def _with_the_rest(self, seen: dict[str, str]) -> dict[str, str]:
        """With the keys named for a way that have shown none: as goes least against what they have left undone, then each the way
        back of its opposite."""
        left = [way for way in WAYS if way not in seen.values()]
        unseen = [key for key in self.for_a_way if key not in seen and key in WAYS] if seen else []

        def against(ways: dict[str, str]) -> tuple[int, int]:
            return (sum(ways.get(key) in free for key, free in self.nothing.values()),
                    sum(_back(key) in ways and ways[key] != _back(ways[_back(key)]) for key in unseen))

        return min(({**seen, **dict(zip(unseen, rest, strict=False))} for rest in permutations(left, len(unseen))), key=against, default=seen)
