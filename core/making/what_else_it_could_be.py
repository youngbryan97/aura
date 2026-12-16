"""What else a thing she made could be: what it is made of, changed in one part at a time, each change whole as its kit takes it.

F26: her imagination tries an idea in the world, and what sticks is measured by whether its parts hold together and can be run
forward or tested, and by how new it is to her. A program made on a kit is made of a course, plain data the kit holds to a shape
(core/making/kits.py). What else it could be is read off that shape and off the other courses she has on the same kit; nothing
here knows a kit, a game or an app:

- a number moved to the next value its shape allows, either way;
- a choice turned to another its shape allows, and yes to no;
- one of a list left out, or one more taken in from where the same list is in another course;
- a part put in place of the part in the same place in another course.

Where the shape says nothing of a part (plain data, as the pieces of a game are), its numbers are moved by one and its parts
taken from other courses all the same. A change is kept only where the kit's shape takes the whole course. How far it is from
what she had, and from the nearest course she has, is counted in the plain values that differ. Which kinds of change she tries
follow what came of each before: each is drawn by how often it has held, from a beta count that begins even.

Whether one holds is not said here. It is tried as the thing itself is (maker.tried): the page and its checks, and for a game,
her own player.
"""
from __future__ import annotations

import random
import types
import typing
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

__all__ = ["KEPT_AS", "KINDS_OF_CHANGE", "Change", "Record", "far", "variants_of"]

Path = tuple[Any, ...]

#: The kinds of change, by name: which are tried follows what came of each before (Record).
KINDS_OF_CHANGE = ("a number moved", "a choice turned", "one left out", "one taken in", "a part put in its place")
#: What came of each kind of change is kept with what came of every other way she has of changing what she makes
#: (core/making/what_has_worked.py), each under this name.
KEPT_AS = "what else it could be: {}"


@dataclass(frozen=True)
class Change:
    """A course changed in one part: the whole course as changed, where, what kind of change, what it was and is, and where what
    was put in came from (the index of the other course), or None."""

    course: dict[str, Any]
    at: Path
    kind: str
    was: Any
    now: Any
    taken_from: int | None = None
    #: The plain values that differ from what she had, and from the nearest other course she has.
    far_from_hers: int = 0
    far_from_any: int = 0

    def said(self) -> str:
        where = " ".join(str(p) for p in self.at) or "the whole"
        return f"{self.kind} at {where}: {_short(self.was)} to {_short(self.now)}"


@dataclass
class Record:
    """What came of each kind of change: how many tried and how many held. It begins even, and changes nothing until something
    is tried."""

    tried: dict[str, int] = field(default_factory=dict)
    held: dict[str, int] = field(default_factory=dict)

    @classmethod
    def as_counted(cls, counted: Callable[[str], tuple[int, int]]) -> Record:
        """What came of each kind of change as it is kept: ``counted`` gives how many of a sort were tried and kept."""
        record = cls()
        for kind in KINDS_OF_CHANGE:
            record.tried[kind], record.held[kind] = counted(KEPT_AS.format(kind))
        return record

    def came_of(self, kind: str, held: bool) -> None:
        self.tried[kind] = self.tried.get(kind, 0) + 1
        self.held[kind] = self.held.get(kind, 0) + int(held)

    def drawn(self, kinds: Sequence[str], chance: random.Random) -> list[str]:
        """The kinds in the order she tries them: each drawn from its beta count of held and not."""
        drawn = {k: chance.betavariate(1 + self.held.get(k, 0), 1 + self.tried.get(k, 0) - self.held.get(k, 0)) for k in kinds}
        return sorted(kinds, key=lambda k: -drawn[k])


def _short(value: Any, most: int = 60) -> str:
    text = repr(value)
    return text if len(text) <= most else text[: most - 3] + "..."


# ── what the shape says of each part ──────────────────────────────────────────────────────────


def _bounds(meta: Sequence[Any]) -> tuple[float | None, float | None, int | None, int | None]:
    low = high = least = most = None
    for m in meta:
        name = type(m).__name__
        if name in {"Ge", "Gt"}:
            low = getattr(m, "ge", None) if name == "Ge" else getattr(m, "gt", None)
        elif name in {"Le", "Lt"}:
            high = getattr(m, "le", None) if name == "Le" else getattr(m, "lt", None)
        elif name == "MinLen":
            least = m.min_length
        elif name == "MaxLen":
            most = m.max_length
        elif name == "Interval":
            low = m.ge if m.ge is not None else m.gt
            high = m.le if m.le is not None else m.lt
    return low, high, least, most


def _plain(annotation: Any) -> Any:
    """The type a part holds, with None set aside: ``int | None`` holds an int, or nothing."""
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        held = [a for a in typing.get_args(annotation) if a is not type(None)]
        return held[0] if len(held) == 1 else Any
    return annotation


@dataclass(frozen=True)
class _Slot:
    """What the shape says a part holds: its type and any bounds on it."""

    type: Any
    low: float | None = None
    high: float | None = None
    least: int | None = None
    most: int | None = None


def _fields(shape: type[BaseModel]) -> dict[str, _Slot]:
    return {name: _Slot(_plain(f.annotation), *_bounds(f.metadata)) for name, f in shape.model_fields.items()}


def _item(slot: _Slot) -> _Slot:
    args = typing.get_args(slot.type)
    return _Slot(_plain(args[0]) if args else Any)


def _value(slot: _Slot) -> _Slot:
    args = typing.get_args(slot.type)
    return _Slot(_plain(args[1]) if len(args) == 2 else Any)


def _is_list(t: Any) -> bool:
    return t is list or typing.get_origin(t) is list


def _is_map(t: Any) -> bool:
    return t is dict or typing.get_origin(t) is dict


def _is_shape(t: Any) -> bool:
    return isinstance(t, type) and issubclass(t, BaseModel)


# ── every part of a course, with what its shape says of it ────────────────────────────────────


def _parts(value: Any, slot: _Slot, at: Path = ()) -> Iterator[tuple[Path, Any, _Slot]]:
    yield at, value, slot
    t = slot.type
    if _is_shape(t) and isinstance(value, Mapping):
        fields = _fields(t)
        for name, v in value.items():
            yield from _parts(v, fields.get(name, _Slot(Any)), (*at, name))
    elif isinstance(value, Mapping):
        inner = _value(slot) if _is_map(t) else _Slot(Any)
        for name, v in value.items():
            yield from _parts(v, inner, (*at, name))
    elif isinstance(value, list):
        inner = _item(slot) if _is_list(t) else _Slot(Any)
        for i, v in enumerate(value):
            yield from _parts(v, inner, (*at, i))


def _place(at: Path) -> Path:
    """Where a part is, any one of a list standing for every one: the same place in another course."""
    return tuple("#" if isinstance(p, int) else p for p in at)


def _put(course: Any, at: Path, value: Any) -> Any:
    if not at:
        return value
    head, rest = at[0], at[1:]
    if isinstance(course, list):
        out = list(course)
        out[head] = _put(course[head], rest, value)
        return out
    return {**course, head: _put(course[head], rest, value)}


def _leaves(value: Any, at: Path = ()) -> dict[Path, Any]:
    if isinstance(value, Mapping):
        return {k: v for name, inner in value.items() for k, v in _leaves(inner, (*at, name)).items()}
    if isinstance(value, list):
        return {(*at, "length"): len(value), **{k: v for i, inner in enumerate(value) for k, v in _leaves(inner, (*at, i)).items()}}
    return {at: value}


def far(one: Any, other: Any) -> int:
    """How many plain values differ between two courses, a list's length counted as one of them."""
    return _leaf_distance(_leaves(one), _leaves(other))


def _leaf_distance(left: Mapping[Path, Any], right: Mapping[Path, Any]) -> int:
    return sum(value != right.get(path, _NONE) for path, value in left.items()) + sum(
        path not in left for path in right
    )


_NONE = object()


# ── the changes ───────────────────────────────────────────────────────────────────────────────


def _numbers(value: Any, slot: _Slot) -> list[Any]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return []
    step = 1 if isinstance(value, int) else (abs(value) * 0.25 or 1.0)
    out = []
    for moved in (value - step, value + step):
        if (slot.low is None or moved >= slot.low) and (slot.high is None or moved <= slot.high):
            out.append(type(value)(moved))
    return out


def _choices(value: Any, slot: _Slot) -> list[Any]:
    if isinstance(value, bool):
        return [not value]
    if typing.get_origin(slot.type) is Literal:
        return [c for c in typing.get_args(slot.type) if c != value]
    return []


def _candidates(
    course: dict[str, Any], shape: type[BaseModel], donors: Sequence[dict[str, Any]], stop: Callable[[], bool],
) -> dict[str, list[tuple[Path, Any, Any, int | None]]]:
    top = _Slot(shape)
    found: dict[Path, list[tuple[int, Any]]] = {}
    for d, donor in enumerate(donors):
        for at, value, _slot in _parts(donor, top):
            if stop():
                return {}
            if at:
                found.setdefault(_place(at), []).append((d, value))
    out: dict[str, list[tuple[Path, Any, Any, int | None]]] = {k: [] for k in KINDS_OF_CHANGE}
    for at, value, slot in _parts(course, top):
        if stop():
            return {}
        if not at:
            continue
        out["a number moved"] += [(at, value, v, None) for v in _numbers(value, slot)]
        out["a choice turned"] += [(at, value, v, None) for v in _choices(value, slot)]
        if isinstance(value, list):
            if slot.least is None or len(value) - 1 >= slot.least:
                out["one left out"] += [(at, value, value[:i] + value[i + 1:], None) for i in range(len(value))]
            if slot.most is None or len(value) + 1 <= slot.most:
                inside = (*_place(at), "#")
                out["one taken in"] += [(at, value, [*value, v], d) for d, v in found.get(inside, []) if v not in value]
        out["a part put in its place"] += [(at, value, v, d) for d, v in found.get(_place(at), []) if v != value]
    return out


def variants_of(shape: type[BaseModel], course: dict[str, Any], donors: Sequence[dict[str, Any]] = (), *, most: int | None,
                chance: random.Random, record: Record | None = None,
                stop: Callable[[], bool] | None = None) -> list[Change]:
    """Up to ``most`` courses (every one there is, where None), each changed from ``course`` in one part, each taken whole by
    ``shape``: the kinds of change in the order her record draws them, a change of each kind in turn, each kind's changes in
    a random order."""
    record = record or Record()
    # Each as its shape has it, so that what a shape fills in by itself is not counted as a change.
    course = shape.model_validate(course).model_dump(exclude_none=True)
    stop = stop or (lambda: False)
    normalized_donors = []
    donor_values = []
    for donor in donors:
        if stop():
            return []
        normalized = shape.model_validate(donor).model_dump(exclude_none=True)
        normalized_donors.append(normalized)
        donor_values.append(_leaves(normalized))
    candidates = _candidates(course, shape, normalized_donors, stop)
    if not candidates:
        return []
    for choices in candidates.values():
        chance.shuffle(choices)
    kinds = [k for k in record.drawn(KINDS_OF_CHANGE, chance) if candidates[k]]
    original_values = _leaves(course)
    out: list[Change] = []
    seen = {repr(course)}
    while kinds and (most is None or len(out) < most):
        for kind in list(kinds):
            if stop():
                return out
            if not candidates[kind]:
                kinds.remove(kind)
                continue
            at, was, now, d = candidates[kind].pop()
            changed = _put(course, at, now)
            key = repr(changed)
            if key in seen:
                continue
            seen.add(key)
            try:
                whole = shape.model_validate(changed).model_dump(exclude_none=True)
            except ValidationError:
                continue
            values = _leaves(whole)
            from_original = _leaf_distance(values, original_values)
            nearest = None
            for donor in donor_values:
                if stop():
                    return out
                distance = _leaf_distance(values, donor)
                nearest = distance if nearest is None else min(nearest, distance)
                if nearest == 0:
                    break
            out.append(Change(whole, at, kind, was, now, d, from_original,
                              nearest if nearest is not None else from_original))
            if most is not None and len(out) >= most:
                break
    return out
