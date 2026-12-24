"""Infer a single role mapping from paired readings in two vocabularies."""

from __future__ import annotations


class TiedRolesError(ValueError):
    def __init__(self, groups: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]) -> None:
        super().__init__("The paired observations do not identify a unique layout.")
        self.groups = groups


def match_roles[Value: (int, str)](
    roles: tuple[str, ...], slots: tuple[str, ...], pairs: list[tuple[tuple[Value, ...], tuple[Value, ...]]],
) -> tuple[tuple[str, str], ...]:
    """Align slots across paired events, leaving every indistinguishable role open."""
    if (len(pairs) < 2 or not roles or len(set(roles)) != len(roles)
            or len(roles) != len(slots) or len(set(slots)) != len(slots)
            or any(len(a) != len(roles) or len(b) != len(roles) for a, b in pairs)):
        raise ValueError("Two independent paired observations and one slot per role are required.")
    # Each column has a signature across events. Apart from shared names
    # (fixed points), equal signatures leave all permutations possible.
    fixed = set(roles).intersection(slots)
    groups: dict[tuple[str, ...], list[str]] = {}
    for index, slot in enumerate(slots):
        possible = tuple(role for column, role in enumerate(roles)
                         if (slot == role or (role not in fixed and slot not in fixed))
                         and all(long[column] == short[index] for long, short in pairs))
        groups.setdefault(possible, []).append(slot)
    # Candidate groups are equal or disjoint by construction. A mismatch
    # in multiplicity is a contradiction, never a request for more data.
    if any(len(names) != len(keys) for names, keys in groups.items()):
        raise ValueError("The paired observations disagree about the values.")
    tied = tuple((tuple(keys), names) for names, keys in groups.items() if len(keys) > 1)
    if tied:
        raise TiedRolesError(tied)
    return tuple((keys[0], names[0]) for names, keys in groups.items())
