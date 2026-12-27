"""A collection of things that goes through changes, some of which nobody spells out: "my sister painted them her favorite color".

Every collection there can be is kept side by side. A change nobody spells out makes one for each value it may have been, and a thing told
afterwards, such as how many of each color there then were, drops those it does not fit. What is asked at the end has one answer where all
that are left agree on it.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

__all__ = ["ANOTHER", "Collections", "SOME", "Thing"]

#: A thing as what is known of it, by the name of each property: {"what": "ball", "size": "large"}.
Thing = tuple[tuple[str, str], ...]
Test = Callable[[Mapping[str, str]], bool]
#: Stands in a change for a value that is not told, one for the whole of the change.
SOME = "\0some"
#: A value that is none of those the text names.
ANOTHER = "\0another"
#: More than this many are not kept side by side.
MOST = 4096


def _thing(known: Mapping[str, str]) -> Thing:
    return tuple(sorted(known.items()))


@dataclass(slots=True)
class Collections:
    """``values`` holds, for each property, the values the text names."""

    values: Mapping[str, Sequence[str]]
    worlds: list[Counter[Thing]] = field(default_factory=list)
    first: Counter[Thing] = field(default_factory=Counter)

    @classmethod
    def begin(cls, things: Iterable[Mapping[str, str]], values: Mapping[str, Sequence[str]]) -> Collections:
        first = Counter(map(_thing, things))
        return cls(values, [first], first)

    def _each(self, change: Callable[[Counter[Thing]], Iterable[Counter[Thing]]]) -> None:
        after: dict[frozenset[tuple[Thing, int]], Counter[Thing]] = {}
        for world in self.worlds:
            for one in change(world):
                after.setdefault(frozenset(one.items()), one)
                if len(after) > MOST:
                    raise ValueError("more ways than can be kept side by side")
        if not after:
            raise ValueError("no collection there can be fits what is told")
        self.worlds = list(after.values())

    def _spelled(self, change: Mapping[str, str], not_among: Mapping[str, Sequence[str]]) -> Iterable[dict[str, str]]:
        """``change`` for every value a part of it that is not told may have had."""
        spelled: list[dict[str, str]] = [{}]
        for name, value in change.items():
            options = [one for one in (*self.values.get(name, ()), ANOTHER) if one not in not_among.get(name, ())] if value == SOME else [value]
            spelled = [{**one, name: option} for one in spelled for option in options]
        return spelled

    def put_in_place(self, test: Test, copies: Sequence[Mapping[str, str]], *, kept: bool, not_among: Mapping[str, Sequence[str]] | None = None) -> None:
        """For each thing that passes ``test`` come its ``copies``, each with some of its properties changed; the thing stays where ``kept``."""
        def after(world: Counter[Thing]) -> Iterable[Counter[Thing]]:
            ways: list[list[dict[str, str]]] = [[]]
            for copy in copies:
                ways = [[*way, one] for way in ways for one in self._spelled(copy, not_among or {})]
            for way in ways:
                now: Counter[Thing] = Counter()
                for thing, many in world.items():
                    if not test(dict(thing)):
                        now[thing] += many
                        continue
                    if kept:
                        now[thing] += many
                    for change in way:
                        now[_thing({**dict(thing), **change})] += many
                yield now
        self._each(after)

    def take_away(self, test: Test) -> None:
        self.put_in_place(test, (), kept=False)

    def take_away_all_of_some(self, name: str) -> None:
        """All of one value of a property, and nobody says which."""
        def after(world: Counter[Thing]) -> Iterable[Counter[Thing]]:
            for value in {dict(thing).get(name, "") for thing in world}:
                yield Counter({thing: many for thing, many in world.items() if dict(thing).get(name, "") != value})
        self._each(after)

    def lose(self, test: Test, many: int = 1) -> None:
        """So many of those that pass ``test``, and nobody says which."""
        def one_less(world: Counter[Thing]) -> Iterable[Counter[Thing]]:
            passing = [thing for thing in world if test(dict(thing))]
            if not passing:
                raise ValueError("there is none to lose")
            for thing in passing:
                yield +(world - Counter({thing: 1}))
        for _ in range(many):
            self._each(one_less)

    def take_away_by_number(self, name: str, test: Callable[[int], bool]) -> None:
        """All things alike in a property where the number of them passes ``test``."""
        def after(world: Counter[Thing]) -> Iterable[Counter[Thing]]:
            count: Counter[str] = Counter()
            for thing, many in world.items():
                count[dict(thing).get(name, "")] += many
            yield Counter({thing: many for thing, many in world.items() if not test(count[dict(thing).get(name, "")])})
        self._each(after)

    def double_the_new(self, names: Sequence[str]) -> None:
        """Another one of each thing that is unlike all the first ones in ``names`` taken together."""
        def alike(thing: Thing) -> tuple[str | None, ...]:
            return tuple(dict(thing).get(name) for name in names)
        before = set(map(alike, self.first))
        self._each(lambda world: [Counter({thing: many * (1 if alike(thing) in before else 2) for thing, many in world.items()})])

    def there_are(self, name: str, told: Mapping[str, int]) -> None:
        """Keep the collections in which there are so many of each value of a property, and none of any other. A value that is named here
        for the first time can be the one nobody had told."""
        fresh = [value for value in told if value not in self.values.get(name, ())]
        right = Counter({value: many for value, many in told.items() if many})

        def after(world: Counter[Thing]) -> Iterable[Counter[Thing]]:
            for value in fresh or [ANOTHER]:
                named: Counter[Thing] = Counter()
                count: Counter[str] = Counter()
                for thing, many in world.items():
                    known = dict(thing)
                    if known.get(name) == ANOTHER:
                        known[name] = value
                    named[_thing(known)] += many
                    count[known.get(name, "")] += many
                if +count == right:
                    yield named
        self._each(after)

    def how_many(self, test: Test) -> set[int]:
        """What the number of things that pass ``test`` can be."""
        return {sum(many for thing, many in world.items() if test(dict(thing))) for world in self.worlds}
