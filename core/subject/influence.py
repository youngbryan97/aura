"""Which parts outside K* a swap reaches, so that one run can say what the next round of additions would find.

K* takes in a part when swapping it alone changes K, or changes a part already held, until a round adds nothing. Each
round used to be a run of its own over every seed, because a run read only the parts held when it began: once a part was
added, what moves that part had to be asked again from the start. Read every part after every swap and the later rounds
are already answered. `rounds` works them out from one run's record.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from core.subject.carrier_reads import WHOLE, held_attributes_of, held_whole, organs_of

#: What the name of a digest of words ends with (core/subject/whole_state.py).
TEXT = "#text"

__all__ = ["TEXT", "changed_parts", "outside_parts", "repeatable", "rounds", "tried_by_nobody"]


def outside_parts(kernel: Any, organs: Any = None) -> dict[str, str]:
    """`unit|attribute` -> digest of all it holds, for every service, phase and module holding, less what K* holds.

    Its words are under the same name with `TEXT` after it (core/subject/whole_state.py).
    """
    from core.subject.snapshot import _built_services, _module_holdings
    from core.subject.whole_state import state_digests

    services = {name: service for name, service in _built_services().items() if service is not None}
    phases = {type(phase).__name__: phase for phase in getattr(kernel, "_phases", []) or []}
    modules = {f"module:{key}": value for key, value in _module_holdings().items()}
    core = {id(organ) for organ in organs_of(organs).values()} if organs is not None else set()
    others = frozenset({id(v) for group in (services, phases, modules) for v in group.values()} | core | {id(kernel)})
    out: dict[str, str] = {}
    read: set[int] = set(core)
    # A part held under two names is one part, and is read under the first. A snapshot looks for it as a service before
    # it looks among the modules, and so must this, or a swap and what it reaches would call one part by two names.
    for unit, value in {**services, **phases, **modules}.items():
        if id(value) in read or held_whole(unit):
            continue
        read.add(id(value))
        fields = getattr(value, "__dict__", None)
        if not isinstance(fields, dict):
            whole = state_digests(value, others - {id(value)})
            out.update({f"{unit}|{WHOLE}{kind}": digest for kind, digest in whole.items()})
            continue
        held = held_attributes_of(unit)
        for name, field in list(fields.items()):
            if name in held:
                continue
            out.update({f"{unit}|{name}{kind}": digest for kind, digest in state_digests(field, others).items()})
    return out


def repeatable(one: Mapping[str, str], two: Mapping[str, str]) -> frozenset[str]:
    """The parts two untouched rolls of one moment read alike. Only these can show what a swap did."""
    return frozenset(part for part, digest in one.items() if two.get(part) == digest)


def changed_parts(control: Mapping[str, str], swapped: Mapping[str, str], among: Iterable[str], but: str) -> list[str]:
    """The parts among these that a swap of `but` changed, less that unit's own."""
    unit = but.split("|", 1)[0]
    return sorted(
        part for part in among if part.split("|", 1)[0] != unit and swapped.get(part) != control.get(part)
    )


def tried_by_nobody(parts: Iterable[Mapping[str, Any]]) -> list[str]:
    """The swaps some shard of a run listed and no shard tried. A run speaks for all it lists only when this is empty."""
    kept = list(parts)
    listed = {name for part in kept for name in part["enumerated_swaps"]}
    return sorted(listed - {name for part in kept for name in part["results"]})


def rounds(moved_core: Iterable[str], reached: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """What each round adds: first the swaps that move K*, then those that reach one already added.

    A swap is named `unit`, or `unit|attribute` where K* holds the rest of that unit. `reached` gives the parts each
    swap changed. A unit is added whole here. Which of its attributes carries the effect is asked afterwards, by
    swapping them one at a time.
    """
    into: dict[str, set[str]] = defaultdict(set)
    for swap, parts in reached.items():
        for named in parts:
            part = named.removesuffix(TEXT)
            into[part].add(swap)
            into[part.split("|", 1)[0]].add(swap)
    held: set[str] = set()
    out: list[list[str]] = []
    new = sorted(set(moved_core))
    while new:
        out.append(new)
        held |= set(new)
        new = sorted({source for swap in new for source in into.get(swap, ())} - held)
    return out
