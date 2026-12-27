"""Who is whose child, put together from what is told a piece at a time, and who is reached by going from one to another.

Somebody is born into one family and may raise another. "Ann and Bo are siblings" says that they were born into one family and nothing of
whose it is; what is told later of either one's parents is then told of both. So families are kept, and two that turn out to be the same one
are laid together. What nothing was told of is never made up: the answer to who somebody's cousins are is those it can be shown of.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

__all__ = ["CannotBeError", "Family"]


class CannotBeError(Exception):
    """What is told does not fit together: somebody among their own forebears, or a child of one who has none."""


@dataclass(slots=True)
class Family:
    _same: list[int] = field(default_factory=list)
    _born: dict[str, int] = field(default_factory=dict)
    _raises: dict[str, int] = field(default_factory=dict)
    without: set[str] = field(default_factory=set)
    sex: dict[str, str] = field(default_factory=dict)
    _unnamed: int = 0

    # ---- what is told

    def _new(self) -> int:
        self._same.append(len(self._same))
        return len(self._same) - 1

    def _which(self, family: int) -> int:
        while self._same[family] != family:
            family = self._same[family]
        return family

    def _one(self, first: int, second: int) -> None:
        self._same[self._which(second)] = self._which(first)

    def _of(self, whose: dict[str, int], one: str) -> int:
        if one not in whose:
            whose[one] = self._new()
        return whose[one]

    def child(self, one: str, parent: str) -> None:
        self._one(self._of(self._raises, parent), self._of(self._born, one))

    def siblings(self, one: str, other: str) -> None:
        self._one(self._of(self._born, one), self._of(self._born, other))

    def couple(self, one: str, other: str) -> None:
        self._one(self._of(self._raises, one), self._of(self._raises, other))

    def somebody(self) -> str:
        """One who is known to be there and has no name: the parent through whom somebody is an uncle."""
        self._unnamed += 1
        return f"\0{self._unnamed}"

    def is_a(self, one: str, sex: str) -> None:
        if sex and self.sex.setdefault(one, sex) != sex:
            raise CannotBeError(one)

    # ---- who is whose

    def _in(self, whose: dict[str, int], family: int | None) -> set[str]:
        return set() if family is None else {one for one, at in whose.items() if self._which(at) == self._which(family)}

    def step(self, one: str, way: str) -> set[str]:
        """Those one step off: "parent", "child", "sibling" or "spouse"."""
        if way == "parent":
            return self._in(self._raises, self._born.get(one))
        if way == "child":
            return self._in(self._born, self._raises.get(one))
        return self._in(self._born if way == "sibling" else self._raises, (self._born if way == "sibling" else self._raises).get(one)) - {one}

    def reached(self, one: str, ways: Iterable[str]) -> set[str]:
        """Those reached from one by the steps in turn: a cousin by "parent", "sibling", "child"."""
        here = {one}
        for way in ways:
            here = set().union(*(self.step(each, way) for each in here)) if here else set()
        return here - {one}

    def everybody(self) -> Iterator[str]:
        return (one for one in dict.fromkeys((*self._born, *self._raises)) if not one.startswith("\0"))

    def check(self) -> None:
        """Raise where somebody is among their own forebears, or one who was said to have no children has one."""
        if any(self.step(one, "child") for one in self.without):
            raise CannotBeError("a child of one who has none")
        done: set[str] = set()
        for start in (*self._born, *self._raises):
            trail, stack = {start}, [(start, iter(self.step(start, "parent")))] if start not in done else []
            while stack:
                one, above = stack[-1]
                parent = next(above, None)
                if parent is None:
                    stack.pop()
                    trail.discard(one)
                    done.add(one)
                elif parent in trail:
                    raise CannotBeError("among their own forebears")
                elif parent not in done:
                    trail.add(parent)
                    stack.append((parent, iter(self.step(parent, "parent"))))
