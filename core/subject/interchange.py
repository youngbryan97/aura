"""Put one part of Aura from another moment into this one, so that every holder of that part has it.

The closure test swaps a part by changing a saved moment and restoring it. A saved moment holds some parts more than
once: what a module keeps is saved under the module, and again inside a service that keeps the same object as a field.
A restore writes the services last, so a swap made under the module's name was written over, and the test counted it as
a swap that moved nothing. On seed 71 (28 December) that was so of 19 of the 189 swaps that had anything to swap.

So here a part has one name, a field that is a part under a name of its own is swapped under that name only, and the
swapped part is written again after the restore, into the object all its holders share. `part_now` reads the part
back, for the test to see that the swap took effect.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from core.subject.as_imported import imported_late
from core.subject.snapshot import (
    _CONTAINERS,
    _NESTED,
    _ORGAN_DEPTH,
    _built_services,
    _held,
    _holds_furniture,
    _is_published_value,
    _organ_state,
    _restore_module_state,
    _restore_organ,
    _restore_services,
)

__all__ = [
    "Swapped",
    "less_other_parts",
    "live_parts",
    "made_late",
    "one_name_each",
    "part_now",
    "parts_kept_by",
    "with_one_changed",
]

Path = tuple[str, ...]


def with_one_changed(saved: dict[str, Any], key: str, value: Any) -> dict[str, Any]:
    """A saved part with one field from elsewhere. A copy keeps the list of fields it had, which a restore goes by."""
    kept = copy.copy(saved)
    kept[key] = value
    return kept


def live_part(runtime: Any, name: str) -> Any:
    """The object that goes by this name in Aura now, or None."""
    if name.startswith("module:"):
        held = _held(name.split(":", 1)[1])
        return held if hasattr(held, "__dict__") or isinstance(held, _CONTAINERS) else None
    if name.startswith("organ:"):
        return getattr(runtime.organs, name.split(":", 1)[1], None)
    service = _built_services().get(name)
    if service is not None:
        return service
    return next((phase for phase in getattr(runtime.kernel, "_phases", []) or [] if type(phase).__name__ == name), None)


def live_parts(runtime: Any, snapshots: Iterable[Any]) -> dict[str, Any]:
    """Every part the saved moments carry, by name, as the object it is in Aura now."""
    names: dict[str, None] = {}
    for snapshot in snapshots:
        names.update(dict.fromkeys(f"organ:{field}" for field in snapshot.organs))
        names.update(dict.fromkeys((*snapshot.services, *snapshot.phases)))
        names.update(dict.fromkeys(f"module:{key}" for key in snapshot.module_state or {}))
    found = {name: live_part(runtime, name) for name in names}
    return {name: part for name, part in found.items() if part is not None}


def made_late(runtime: Any, name: str) -> bool:
    """Whether a module's part was made after the run was calibrated: on first use, or in a module imported since.

    Two processes on one seed need not both have made it, so it can't be left to the one its name falls to.
    """
    if not name.startswith("module:"):
        return False
    key = name.split(":", 1)[1]
    return key in (getattr(runtime, "empty_at_calibration", None) or ()) or imported_late(key)


def one_name_each(parts: Mapping[str, Any], held: Callable[[str], bool]) -> dict[str, str]:
    """The name each part goes by. An organ of the core and a name K* holds come first, then the order they are saved in."""
    names: dict[int, str] = {}
    for name in sorted(parts, key=lambda n: (not n.startswith("organ:"), not held(n))):
        names.setdefault(id(parts[name]), name)
    return {name: names[id(part)] for name, part in parts.items()}


def parts_kept_by(part: Any, others: frozenset[int], depth: int = 0) -> frozenset[Path]:
    """Where, among the fields a saved moment takes apart, this part keeps another part."""
    found: set[Path] = set()
    for name, value in list(vars(part).items()) if hasattr(part, "__dict__") else ():
        if value is not part and id(value) in others:
            found.add((name,))
        elif depth < _ORGAN_DEPTH and hasattr(value, "__dict__") and _holds_furniture(value):
            found |= {(name, *rest) for rest in parts_kept_by(value, others, depth + 1)}
    return frozenset(found)


def less_other_parts(given: Any, mine: Any, kept: Iterable[Path]) -> Any:
    """The donor's state of a part, with every other part it keeps left as the receiver has it."""
    for name, *rest in kept:
        if not (isinstance(given, dict) and isinstance(mine, dict) and name in given and name in mine):
            continue
        ours, theirs = mine[name], given[name]
        if rest:
            if not (_is_nested(ours) and _is_nested(theirs)):
                continue
            ours = (_NESTED, less_other_parts(theirs[1], ours[1], [tuple(rest)]))
        given = with_one_changed(given, name, ours)
    return given


def _is_nested(value: Any) -> bool:
    return isinstance(value, tuple) and len(value) == 2 and value[0] == _NESTED


def _without(saved: Any, kept: Iterable[Path]) -> Any:
    """What a part's own state is, for writing it again: the fields that are other parts are not in it."""
    if not isinstance(saved, dict):
        return saved
    out = copy.copy(saved)
    for name, *rest in kept:
        if not rest:
            out.pop(name, None)
        elif _is_nested(out.get(name)):
            out[name] = (_NESTED, _without(out[name][1], [tuple(rest)]))
    return out


def _saved(snapshot: Any, name: str) -> Any:
    if name.startswith("module:"):
        entry = (snapshot.module_state or {}).get(name.split(":", 1)[1])
        return entry[1] if isinstance(entry, tuple) and len(entry) == 2 else None
    if name.startswith("organ:"):
        return snapshot.organs.get(name.split(":", 1)[1])
    return snapshot.services.get(name) if name in snapshot.services else snapshot.phases.get(name)


@dataclass(frozen=True)
class Swapped:
    """A saved moment with some of its parts from another one, and how to put it into Aura."""

    snapshot: Any
    names: tuple[str, ...]
    kept: Mapping[str, frozenset[Path]]

    def restore(self, runtime: Any) -> None:
        runtime.restore(self.snapshot)
        for name in self.names:
            state = _saved(self.snapshot, name)
            if state is None:
                continue
            state = _without(state, self.kept.get(name, ()))
            if name.startswith("module:"):
                key = name.split(":", 1)[1]
                _restore_module_state({key: (self.snapshot.module_state[key][0], state)})
            elif name.startswith("organ:"):
                _restore_organ(getattr(runtime.organs, name.split(":", 1)[1], None), state)
            elif name in self.snapshot.services:
                # A value published anew each tick is replaced and not written into, and the restore has just pointed
                # everything that keeps it at the new one.
                if not _is_published_value(_built_services().get(name)):
                    _restore_services({name: state})
            else:
                runtime._restore_phases({name: state})


def part_now(runtime: Any, name: str, key: str | None = None, kept: Iterable[Path] = ()) -> Any:
    """A copy of what this part, or one field of it, holds now, less the other parts it keeps."""
    part = live_part(runtime, name)
    if not hasattr(part, "__dict__"):
        state = copy.deepcopy(part)
        return state if key is None else state.get(key) if isinstance(state, dict) else None
    state = _without(_organ_state(part, skip=frozenset(id(s) for s in _built_services().values()) - {id(part)}), kept)
    return state if key is None else state.get(key)
