"""Who has what after a list of changes, worked through in the order they came.

What each one holds is plain data, and so is each change:

- ``["swap", a, b]``: whatever a has goes to b, and whatever b has to a.
- ``["give", a, b, thing]``: a's thing goes to b. "" for the thing means the only one a has.
- ``["again", n]``: the change at place n happens once more.
- ``["none"]``: something happened that moved nothing.

A change that cannot have happened as it is given (a gives what a does not have) was misread or is wrong, and nothing is answered.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["CannotBeError", "after_the_changes", "is_a_change", "who_and_what", "worked_out"]

#: Each change by its name, and what follows the name.
_FORMS = {"swap": (str, str), "give": (str, str, str), "again": (int,), "none": ()}


class CannotBeError(ValueError):
    """A change does not fit what was held when it came."""


def is_a_change(change: Sequence[Any]) -> bool:
    form = _FORMS.get(change[0]) if change and isinstance(change[0], str) else None
    return form is not None and len(change) == len(form) + 1 and all(
        type(one) is kind for one, kind in zip(change[1:], form, strict=True))


def after_the_changes(held: Sequence[Mapping[str, Any]], changes: Sequence[Sequence[Any]]) -> dict[str, list[str]]:
    """What each one holds once every change has been made."""
    has = {one["who"]: list(one["what"]) for one in held}
    if len(has) < len(held):
        raise CannotBeError("one holder is given twice")
    for at, change in enumerate(changes):
        # A change may repeat one that was itself a repeat. Each points further back, so this ends.
        while change[0] == "again":
            if not 0 <= change[1] < at:
                raise CannotBeError("a change repeats one that had not happened yet")
            at, change = change[1], changes[change[1]]
        if change[0] == "none":
            continue
        kind, one, other = change[0], change[1], change[2]
        if one == other or one not in has or other not in has:
            raise CannotBeError("a change is between two who hold something")
        if kind == "swap":
            has[one], has[other] = has[other], has[one]
        elif kind == "give":
            thing = change[3] or (has[one][0] if len(has[one]) == 1 else "")
            if thing not in has[one]:
                raise CannotBeError("what is given is not there to give")
            has[one].remove(thing)
            has[other].append(thing)
        else:
            raise CannotBeError(f"no change is called {kind!r}")
    return has


def who_and_what(given: Mapping[str, Any]) -> list[list[str]]:
    """The answer to each thing asked: what one holds, who holds a thing, or whether one holds it."""
    changes = given["changes"]
    snapshots = {0: after_the_changes(given["held"], []),
                 len(changes): after_the_changes(given["held"], changes)}
    answers = []
    for asked in given["asked"]:
        when = asked["when"]
        index = 0 if when == "start" else len(changes) if when == "end" else when
        if type(index) is not int or not 0 <= index <= len(changes):
            raise CannotBeError("the question refers to a point outside the given changes")
        if index not in snapshots:
            snapshots[index] = after_the_changes(given["held"], changes[:index])
        has = snapshots[index]
        who, what = asked["who"], asked["what"]
        if who and who not in has or what and not any(what in things for things in has.values()):
            raise CannotBeError("this asks after something the text does not have")
        if who and what:
            answers.append(["yes" if what in has[who] else "no"])
        else:
            answers.append(list(has[who]) if who else [one for one, things in has.items() if what in things])
    return answers


def worked_out(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """What was asked, what it comes to, how it was found, and the evidence, as every engine gives them."""
    def timing(when: int | str) -> str:
        if type(when) is int:
            return "at the start" if when == 0 else f"after change {when}"
        return f"at the {when}"

    asked = "; ".join(" ".join(part for part in (one["who"], one["what"], timing(one["when"])) if part)
                      for one in given["asked"])
    evidence = {"schema": "aura.what_changes_hands.v1", "holders": len(given["held"]), "changes": len(given["changes"])}
    try:
        came_to = who_and_what(given)
    except CannotBeError as why:
        return asked, "unresolved", f"The changes do not fit together: {why}.", {**evidence, "status": "unresolved"}
    said = "; ".join(", ".join(one) or "nothing" for one in came_to)
    return asked, said, f"All {len(given['changes'])} changes were followed in order.", {**evidence, "status": "proved", "answers": came_to}
