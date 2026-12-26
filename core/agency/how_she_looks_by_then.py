"""How she comes to look on her way, and what that opens to her and shuts.

Some things make her look otherwise as she comes onto them, and what keeps her out and what lets her in hangs on how she looks. With
that in her picture of what is to come, a way may go by such a thing first and on through what it opens, and is known to be too long
before she sets out on it.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Iterable

    from core.agency.how_a_waiting_world_goes import World
    from core.agency.the_rules_of_a_waiting_world import Place, Rules, Shape

__all__ = ["OneLook", "makes_her_look", "read_as_she_looks", "the_looks_of_hers"]


class OneLook(NamedTuple):
    """How she looks, and what she knows of what keeps her out and lets her in as she looks so."""

    shape: Shape
    kept_out: Counter[Any]
    solid: set[Shape]
    let_in: Counter[Any]
    entered: set[Shape]
    came_onto: dict[tuple[Place, str], bytes]


def the_looks_of_hers(rules: Rules, hers: Shape, looked: dict[Shape, tuple[Counter[Any], set[Shape], Counter[Any], set[Shape]]],
                      came_onto: dict[tuple[Place, str], bytes], came_onto_as: dict[Shape, dict[tuple[Place, str], bytes]],
                      there: Iterable[Shape]) -> tuple[OneLook, ...]:
    """The look she has, first, and each that something there is known to give her. In one she has not had she goes by what lets her in now."""
    others = {look for kind in there if (look := rules.changes_her.get(kind)) is not None and look != hers}
    if not others:
        return ()
    found = [OneLook(hers, rules.kept_out, rules.solid, rules.let_in, rules.entered, came_onto)]
    for look in sorted(others, key=lambda one: one.drawn):
        known = looked.get(look) or (Counter(), set(), rules.let_in, rules.entered)
        found.append(OneLook(look, *known, came_onto_as.get(look, came_onto)))
    return tuple(found)


def makes_her_look(rules: Rules, looks: tuple[OneLook, ...], things: Iterable[tuple[Shape, Place]]) -> dict[Place, int]:
    """At which places she comes to look how, by the number of the look."""
    number = {look.shape: which for which, look in enumerate(looks)}
    found: dict[Place, int] = {}
    for kind, at in things:
        look = rules.changes_her.get(kind)
        if look is None or look not in number:
            continue
        for down in range(at[0] - look.tall + 1, at[0] + kind.tall):
            for across in range(at[1] - look.wide + 1, at[1] + kind.wide):
                if look.meets((down, across), kind, at):
                    found[down, across] = number[look]
    return found


def read_as_she_looks(world: World, worn: int) -> World:
    """The same with her looking so: what keeps her out and lets her in is that of the look."""
    look = world.wears[worn]
    rules = replace(world.rules, kept_out=look.kept_out, solid=look.solid, let_in=look.let_in, entered=look.entered,
                    taken_now=replace(world.rules.taken_now, looking=look.shape.colours))
    return replace(world, rules=rules, floor=replace(world.floor, shape=look.shape, rules=rules, _met={}, _answers=None), worn=worn, stopped=frozenset(),
                   came_onto=look.came_onto, has_gone={}, _root=None, _alone=None, _bare=None, _swung={}, _look={}, _fills={}, _floors={}, _steps={}, _worn={})
