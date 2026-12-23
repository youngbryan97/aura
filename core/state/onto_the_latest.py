"""A save made from an older state than the newest, made again from the newest.

Several parts of her save her state: a turn of conversation, a tick between
turns, a shutdown. Each saves the whole of it. One that began before another
had saved would put back everything the other had changed, so the keeper of the
file refuses it (`StateRepository`). What the refused one had changed is then
put onto the newest and saved, and both writers' work is kept.

A value only one of them changed keeps that change. Where both changed a
number, both changes land, and the result stays between the values that were
seen. A mapping, a record and a list of records are joined part by part.
Anything else goes to the one that saves last.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Collection
from typing import Any

from core.state.state_repository import StateVersionConflictError

__all__ = ["put_onto", "save_onto_the_latest"]

#: What says which state it is, and is the new one's own.
_ITS_OWN = frozenset({
    "state_id", "version", "parent_state_id", "grown_from_id", "transition_cause", "transition_origin", "updated_at",
    "lineage_signature", "lineage_entity_id",
})
#: How often a save is made again before the conflict is the caller's: the thinking loop's own number.
_TRIES = 3


def _same(one: Any, other: Any) -> bool:
    try:
        return bool(one == other)
    except ValueError:  # not a failure: an array compares by element, and one that will not say is taken as changed.
        return False


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _joined(held: Any, after: Any, was: Any) -> Any:
    """`held` with what changed between `was` and `after`. None of the three is altered."""
    if _same(after, was):
        return held
    if _same(held, was):
        return after
    three = (held, after, was)
    if all(map(_number, three)):
        both = held + (after - was)
        return max(min(three), min(max(three), both))
    if dataclasses.is_dataclass(held) and type(held) is type(after) is type(was):
        return after if held.__dataclass_params__.frozen else put_onto(copy.copy(held), worked=after, before=was)
    if all(isinstance(one, dict) for one in three):
        kept = {key: value for key, value in held.items() if key in after or key not in was}
        for key, value in after.items():
            if key in was and key in held:
                kept[key] = _joined(held[key], value, was[key])
            elif key not in was or not _same(value, was[key]):
                kept[key] = value
        return kept
    if all(isinstance(one, list) and all(isinstance(item, (dict, str)) for item in one) for one in three):
        return [item for item in held if item in after or item not in was] + [
            item for item in after if item not in was and item not in held
        ]
    return after


def put_onto(newest: Any, *, worked: Any, before: Any, leave: Collection[str] = ()) -> Any:
    """Give `newest` what changed between `before` and `worked`, field by field except those in `leave`."""
    for field in dataclasses.fields(newest):
        if field.name in _ITS_OWN or field.name in leave:
            continue
        held, after, was = (getattr(one, field.name) for one in (newest, worked, before))
        setattr(newest, field.name, _joined(held, after, was))
    return newest


async def save_onto_the_latest(repository: Any, state: Any, *, before: Any, cause: str) -> Any:
    """Save `state`, which was made from `before`, and return what was saved.

    Where it is refused because another has saved since, it is made again from
    the newest. A refusal with no `before` to tell its changes by is raised.
    """
    for _ in range(_TRIES - 1):
        try:
            await repository.commit(state, cause)
            return state
        except StateVersionConflictError:
            newest = await repository.get_current()
            if newest is None or before is None:
                raise
            state = put_onto(newest.derive(cause, origin=state.transition_origin), worked=state, before=before)
            before = newest
    await repository.commit(state, cause)
    return state
