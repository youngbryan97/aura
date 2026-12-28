"""Where a module of hers keeps something: under a name of its own, on one of its classes, or on one of its functions.

A saved moment carries what her modules keep, and it looked only at the names a module holds directly. Two other places
hold state just as long. A class can hold the one instance made of it (`cls._instance`), and a function can hold what
it saw last (`read.last`). Neither was saved, so neither was put back. On 28 December 2026 the exchange last read by her
learning phase was held on a function, and the first of sixteen replays of one moment read it again where the other
fifteen did not.

A key is `module:name`, or `module:owner.name` for what a class or a function of that module holds.
"""

from __future__ import annotations

import enum
import sys
import types
from collections.abc import Iterator
from typing import Any

__all__ = ["ABSENT", "held_at", "names_kept_by", "put_at"]

#: No module, owner or name by that key. None is a value, so it cannot mean this.
ABSENT: Any = object()


def _keeps_things(owner: Any, module_name: str) -> bool:
    """A class or a function this module defines. An enumeration's members are what it is, and nothing it came to hold."""
    return (
        isinstance(owner, (type, types.FunctionType))
        and getattr(owner, "__module__", None) == module_name
        and not (isinstance(owner, type) and issubclass(owner, enum.Enum))
    )


def names_kept_by(module_name: str, module: types.ModuleType) -> Iterator[tuple[str, str, Any]]:
    """(key, name, value) for every name the module holds, and every name its own classes and functions hold."""
    for name, value in list(vars(module).items()):
        if name.startswith("__"):
            continue
        yield f"{module_name}:{name}", name, value
        if _keeps_things(value, module_name) and value.__name__ == name:
            for inner, kept in list(vars(value).items()):
                if not inner.startswith("__"):
                    yield f"{module_name}:{name}.{inner}", inner, kept


def _owner_of(key: str) -> tuple[Any, str]:
    module_name, _, path = key.partition(":")
    owner: Any = sys.modules.get(module_name)
    *through, name = path.split(".")
    for step in through:
        owner = ABSENT if owner is None else vars(owner).get(step, ABSENT)
        if owner is ABSENT:
            break
    return (ABSENT if owner is None else owner), name


def held_at(key: str) -> Any:
    """What is kept there now, or ABSENT."""
    owner, name = _owner_of(key)
    return ABSENT if owner is ABSENT else vars(owner).get(name, ABSENT)


def put_at(key: str, value: Any) -> bool:
    """Keep `value` there. False where the module, or the class or function in it, is not there to hold it."""
    owner, name = _owner_of(key)
    if owner is ABSENT:
        return False
    setattr(owner, name, value)
    return True
