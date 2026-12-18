"""Whether things she knows by one set of names are the things she knows by another, read from what each is and does.

What she learned of a thing is kept under the name it had where she met it. Met again under another name, it is the
same thing where everything said of it is the same once the names are changed over, the names it speaks of included.
This finds which name goes with which, and says so only where all of it holds: a name's own spelling counts for
nothing, and a thing that differs in one respect is another thing.

Things are given by name, each with what is said of it: numbers, text, truths, tuples in their order, frozensets in
none, mappings, and ``Named`` wherever it speaks of another of the things. Nothing here knows what the things are.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["Named", "renamed", "renamings"]


@dataclass(frozen=True, order=True)
class Named:
    """Another of the things, spoken of by its name."""

    name: str


def renamed(said: Any, names: Mapping[str, str]) -> Any:
    """What is ``said``, with each thing it speaks of called by its name in ``names``."""
    if isinstance(said, Named):
        return Named(names[said.name])
    if isinstance(said, Mapping):
        return {renamed(key, names): renamed(value, names) for key, value in said.items()}
    if isinstance(said, (frozenset, set)):
        return frozenset(renamed(one, names) for one in said)
    if isinstance(said, (tuple, list)):
        return tuple(renamed(one, names) for one in said)
    return said


def _written(said: Any, marks: Mapping[str, str]) -> str:
    """What is ``said`` as text that is the same for the same thing said, whatever the order of what has none, with a
    thing spoken of written as its mark. Each value carries its type: one and true are equal, and are not the same."""
    if isinstance(said, Named):
        return f"named:{marks[said.name]}"
    if isinstance(said, Mapping):
        return "{" + ",".join(sorted(f"{_written(k, marks)}={_written(v, marks)}" for k, v in said.items())) + "}"
    if isinstance(said, (frozenset, set)):
        return "<" + ",".join(sorted(_written(one, marks) for one in said)) + ">"
    if isinstance(said, (tuple, list)):
        return "(" + ",".join(_written(one, marks) for one in said) + ")"
    return f"{type(said).__name__}:{said!r}"


def _marked(things: Mapping[str, Any], rounds: int) -> dict[str, str]:
    """A mark for each thing that any thing the same as it under other names has too: what is said of it, then what is
    said of the things it speaks of, and so on, ``rounds`` deep. It reads only what a thing speaks of, so it is the
    same whatever else is known beside it."""
    marks = dict.fromkeys(things, "")
    for _ in range(rounds):
        marks = {name: hashlib.sha256(_written(said, marks).encode()).hexdigest() for name, said in things.items()}
    return marks


def renamings(things: Mapping[str, Any], among: Mapping[str, Any]) -> Iterator[dict[str, str]]:
    """Every way ``things`` are things ``among`` others under other names, each thing a different one of them: from
    each name to the name it has there. A name both know comes first where it fits. Nothing where they are not among
    them, and nothing more once the search has tried as many pairs as there are, each against every other: things so
    alike that this does not settle them are not told apart here, and are not said to be the same."""
    if not things or len(things) > len(among):
        return
    rounds = len(things)
    here, there = _marked(things, rounds), _marked(among, rounds)
    alike: dict[str, list[str]] = {}
    for name, mark in there.items():
        alike.setdefault(mark, []).append(name)
    could = {name: sorted(alike.get(mark, ()), key=lambda other, name=name: (other != name, other))
             for name, mark in here.items()}
    if not all(could.values()):
        return
    order = sorted(things, key=lambda name: (len(could[name]), name))
    spoken_of = {name: _speaks_of(said) for name, said in things.items()}
    tries = (len(things) * len(among)) ** 2
    names: dict[str, str] = {}
    as_called = {name: name for name in among}

    def settled(name: str) -> bool:
        """Whether nothing said of the things named so far is against it: each is checked once all it speaks of is."""
        return all(_written(things[one], names) == _written(among[names[one]], as_called)
                   for one in names if (one == name or name in spoken_of[one]) and spoken_of[one] <= names.keys())

    def go(at: int) -> Iterator[dict[str, str]]:
        nonlocal tries
        if at == len(order):
            yield dict(names)
            return
        name = order[at]
        for other in could[name]:
            if other in names.values():
                continue
            if tries <= 0:
                return
            tries -= 1
            names[name] = other
            if settled(name):
                yield from go(at + 1)
            del names[name]

    yield from go(0)


def _speaks_of(said: Any) -> frozenset[str]:
    if isinstance(said, Named):
        return frozenset({said.name})
    if isinstance(said, Mapping):
        return frozenset().union(*(_speaks_of(k) | _speaks_of(v) for k, v in said.items()))
    if isinstance(said, (frozenset, set, tuple, list)):
        return frozenset().union(*map(_speaks_of, said))
    return frozenset()
