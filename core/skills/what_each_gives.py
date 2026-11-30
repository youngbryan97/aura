"""What each skill of hers gives, as its results have shown: the name and type of each thing in them, and none of what
they hold.

Of her 102 skills on 30 November 2026, 100 said nothing of what they give but what every skill does: whether it did what
it was asked, why not, and a line about it. So the map of what she can do (core/cognition/what_she_can_do.py) could not
say what any of them is for giving. Every result of hers passes one place (core/runtime/action_executor.py), and what
was in it is noted there.

- A name is kept only where it is written in the code of the skill's own module, and is one a field can have. A result
  can be keyed by what somebody said, by a file of theirs or by an address, and no such name is hers.
- Only a result that says it did what it was asked is learned from. What one that failed holds is about the failure.
- It is noted in memory, where a result is. It is kept only where there is something new, and never on her event loop.
"""
from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from types import CodeType, FunctionType
from typing import Any

from core.runtime.lockdep import checked_lock

__all__ = ["KEPT", "keep", "note", "type_of", "what_each_has_given"]

logger = logging.getLogger("Aura.Skills.WhatEachGives")

#: What it is kept as, and the most things kept of one skill.
KEPT, MOST = "what-each-skill-gives", 60
_LOCK = checked_lock("skills.what_each_gives")
#: What each has been seen to give since she was started, and the words written in each skill's module.
_SEEN: dict[str, dict[str, str]] = {}
_WORDS: dict[str, frozenset[str]] = {}


def type_of(value: Any) -> str | None:
    """How a value is written, as a schema says it; None where there is none."""
    if value is None:
        return None
    for kind, said in ((bool, "boolean"), (int, "integer"), (float, "number"), (str, "string"), (Mapping, "object")):
        if isinstance(value, kind):
            return said
    if isinstance(value, (list, tuple, set, frozenset)):
        kinds = {type_of(one) for one in value} - {None}
        return f"array of {kinds.pop()}" if len(kinds) == 1 else "array"
    return "any"


def _words_of(code: CodeType) -> set[str]:
    """Every word written in a piece of code and in what is inside it."""
    found, waiting = set(), list(code.co_consts)
    while waiting:
        one = waiting.pop()
        if isinstance(one, str):
            found.add(one)
        elif isinstance(one, (tuple, frozenset)):
            waiting.extend(one)
        elif isinstance(one, CodeType):
            waiting.extend(one.co_consts)
    return found


def _written_in(module: str) -> frozenset[str]:
    """Every word written in the functions of a module, read from what is loaded and not from its file."""
    held = getattr(sys.modules.get(module), "__dict__", None)
    if not isinstance(held, dict):
        return frozenset()
    found: set[str] = set()
    for one in list(held.values()):
        if getattr(one, "__module__", None) != module:
            continue
        for each in (one, *vars(one).values()) if isinstance(one, type) else (one,):
            each = getattr(each, "__func__", None) or getattr(each, "fget", None) or each
            if isinstance(each, FunctionType):
                found |= _words_of(each.__code__)
    return frozenset(found)


def note(skill: str, module: str, result: Any) -> bool:
    """Note what a result of ``skill``, which is in ``module``, holds. Whether any of it is new, and so is to be kept."""
    if not module or not isinstance(result, Mapping) or result.get("ok") is not True:
        return False
    with _LOCK:
        words = _WORDS.get(module)
    if words is None:
        words = _written_in(module)
        with _LOCK:
            _WORDS[module] = words
    given = {name: kind for name, value in result.items()
             if isinstance(name, str) and name.isidentifier() and name in words and (kind := type_of(value)) is not None}
    with _LOCK:
        seen = _SEEN.setdefault(str(skill), {})
        new = {name: _both(seen.get(name), kind) for name, kind in given.items() if _both(seen.get(name), kind) != seen.get(name)}
        for name, kind in new.items():
            if name in seen or len(seen) < MOST:
                seen[name] = kind
        return any(seen.get(name) == kind for name, kind in new.items())


def _both(had: str | None, kind: str) -> str:
    """One type that says both: an empty list is a list of whatever the others are lists of."""
    kinds = {*(had or kind).split(" or "), *kind.split(" or ")}
    if any(one.startswith("array of ") for one in kinds):
        kinds.discard("array")
    return " or ".join(sorted(kinds))


def keep(skill: str) -> None:
    """Keep what ``skill`` has been seen to give, with what was kept of it before. Not on her event loop."""
    from core.runtime.what_she_learned import change

    with _LOCK:
        seen = dict(_SEEN.get(str(skill)) or {})

    def kept(record: dict[str, Any]) -> dict[str, Any]:
        had = {str(name): str(kind) for name, kind in dict(record.get(skill) or {}).items()}
        for name, kind in seen.items():
            if name in had or len(had) < MOST:
                had[name] = _both(had.get(name), kind)
        record[skill] = had
        return record

    if seen:
        change(KEPT, kept)


def what_each_has_given() -> dict[str, dict[str, str]]:
    """What each skill has been seen to give, now and before, by its name."""
    from core.runtime.what_she_learned import recall

    found = {str(skill): {str(name): str(kind) for name, kind in given.items()}
             for skill, given in (recall(KEPT) or {}).items() if isinstance(given, Mapping)}
    with _LOCK:
        for skill, given in _SEEN.items():
            before = found.setdefault(skill, {})
            before.update({name: _both(before.get(name), kind) for name, kind in given.items()})
    return found
