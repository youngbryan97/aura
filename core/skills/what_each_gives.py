"""What each skill of hers gives, as its results have shown: the name and type of each thing in them, and none of what
they hold.

Of her 102 skills on 30 November 2026, 100 said nothing of what they give but what every skill does: whether it did what
it was asked, why not, and a line about it. So the map of what she can do (core/cognition/what_she_can_do.py) could not
say what any of them is for giving. Every result of hers passes one place, the end of a use of a skill in
core/capability_engine.py, and what was in it is noted there. Until 19 December 2026 it was noted in
core/runtime/action_executor.py, which hardly any use of a skill goes through: in nineteen days nothing had been kept of
any of them.

- A name is kept only where it is written in the code of the skill's own module, and is one a field can have. A result
  can be keyed by what somebody said, by a file of theirs or by an address, and no such name is hers.
- Only a result that says it did what it was asked is learned from. What one that failed holds is about the failure.
- It is noted in memory, where a result is. It is kept only where there is something new, and never on her event loop.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import logging
import sys
import textwrap
from collections.abc import Mapping
from functools import lru_cache
from types import CodeType, FunctionType
from typing import Any

from core.runtime.lockdep import checked_lock

__all__ = ["KEPT", "came_back", "keep", "named_in_its_code", "note", "type_of", "what_each_has_given"]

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
    if not module or not isinstance(result, Mapping) or result.get("ok", result.get("success")) is not True:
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


def came_back(skill: str, registration: Any, result: Any) -> None:
    """A skill of hers came back with ``result``: what it holds is noted, by name and type alone, with anything new kept
    off this loop; and it is held beside what the skill declares, where it declares something. It never raises and never
    changes the result: noting what a result holds must cost nobody the result."""
    try:
        if note(skill, str(getattr(registration, "module_path", "") or ""), result):
            _keep_off_the_loop(skill)
        not_as_declared(skill, registration, result)
    except Exception as exc:  # noqa: BLE001 - whatever a skill's module or its declaration holds, its result is given back
        logger.info("what %s gave back could not be noted: %s", skill, type(exc).__name__)


def not_as_declared(skill: str, registration: Any, result: Any) -> list[str]:
    """Where ``result`` is not what ``skill`` declares it gives back. A skill that declares nothing is held to nothing."""
    from core.skills.what_every_skill_gives_back import check_a_result

    declared = getattr(registration, "result_schema_def", None)
    if not declared or not getattr(registration, "declares_its_result", False):
        return []
    return check_a_result(skill, declared, result)


def _keep_off_the_loop(skill: str) -> None:
    try:
        asyncio.get_running_loop()
    # not a failure: on no loop, there is none to hold up.
    except RuntimeError:
        keep(skill)
        return
    from core.utils.task_tracker import get_task_tracker

    get_task_tracker().create_task(asyncio.to_thread(keep, skill), name=f"what_each_gives.{skill}")


@lru_cache(maxsize=512)
def named_in_its_code(skill_class: Any) -> frozenset[str]:
    """Every name ``skill_class`` gives something under in a mapping it writes, read from its source without running it. It
    can name what a use of it would not give, so whoever goes by it looks at the result before taking anything from it."""
    from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

    found: set[str] = set()
    for one in getattr(skill_class, "__mro__", ()):
        if str(one.__module__).split(".")[0] in sys.stdlib_module_names or one.__name__ == "BaseSkill":
            continue
        try:
            read = ast.parse(textwrap.dedent(inspect.getsource(one)))
        # not a failure: a class whose source is not there names nothing here, and what it gives is seen in its results.
        except (OSError, TypeError, SyntaxError):
            continue
        for node in ast.walk(read):
            keys = node.keys if isinstance(node, ast.Dict) else [
                target.slice for target in node.targets if isinstance(target, ast.Subscript)] if isinstance(node, ast.Assign) else []
            found |= {key.value for key in keys if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.isidentifier()}
    return frozenset(found - set(THE_SHARED_RESULT["properties"]))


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
