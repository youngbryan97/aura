"""Rank finite placements of exchangeable groups without collisions."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterator
from itertools import combinations
from math import comb, prod
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.exact_position_address import FloorPositionAddress
from core.cognition.the_floor_she_stands_on import OutOfFuel, _Meter
from core.runtime.chat_delivery_journal import canonical_request_hash

_Slot = Annotated[int, Field(ge=0, lt=1 << 256)]
_Name = Annotated[str, Field(min_length=1, max_length=128)]
_BOARD_SLOTS = 256
_GROUP_ORDER = 256
_Cell = Annotated[int, Field(ge=0, lt=_BOARD_SLOTS)]
_Pair = Annotated[list[_Cell], Field(min_length=2, max_length=2)]


def distinct_placements(slots: tuple[int, ...], groups: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    """Visit each collision-free placement once in ordered groups of equal items."""
    if not groups:
        yield ()
        return
    for taken in combinations(slots, groups[0]):
        used = set(taken)
        remaining = tuple(slot for slot in slots if slot not in used)
        for tail in distinct_placements(remaining, groups[1:]):
            yield taken + tail


class PlacementPair(BaseModel):
    """An allowed ordered relation between two individually distinguished occupants."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    groups: list[_Name] = Field(min_length=2, max_length=2)
    allowed: list[_Pair] | None = Field(default=None, max_length=_BOARD_SLOTS**2)
    excluded: list[_Pair] | None = Field(default=None, max_length=_BOARD_SLOTS**2)


class DistinctPlacementInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    slots: int = Field(ge=1, lt=1 << 256)
    groups: dict[_Name, Annotated[int, Field(ge=1, le=128)]] = Field(min_length=1, max_length=128)
    placement: dict[_Name, list[_Slot]] | None = Field(default=None, max_length=128)
    ordinal: int | None = Field(default=None, ge=0, lt=1 << 4096)
    address: FloorPositionAddress | None = None
    symmetry_generators: list[Annotated[list[_Cell], Field(max_length=_BOARD_SLOTS)]] | None = Field(default=None, max_length=32)
    anchor_pair: PlacementPair | None = None


def _slot_group(generators: list[tuple[int, ...]], identity: tuple[int, ...], meter: _Meter) -> list[tuple[int, ...]]:
    """Close the finite slot permutation group by composition."""
    known = {identity}
    pending = [identity]
    for mapping in pending:
        for generator in generators:
            meter.step(len(identity))
            composed = tuple(generator[slot] for slot in mapping)
            if composed in known:
                continue
            if len(known) >= _GROUP_ORDER:
                raise OutOfFuel("the slot symmetry group exceeds the supported order")
            known.add(composed)
            pending.append(composed)
    return pending


def _cycle_inventory(mapping: tuple[int, ...], meter: _Meter) -> Counter[int]:
    meter.step(len(mapping))
    seen = set()
    cycles: Counter[int] = Counter()
    for slot in range(len(mapping)):
        if slot in seen:
            continue
        length = 0
        while slot not in seen:
            seen.add(slot)
            slot = mapping[slot]
            length += 1
        cycles[length] += 1
    return cycles


def _cycle_assignments(cycles: tuple[tuple[int, int], ...], groups: tuple[int, ...], meter: _Meter) -> int:
    """A fixed placement occupies whole slot cycles with one group each."""
    if all(length == 1 for length, _ in cycles):
        free = sum(count for _, count in cycles)
        fixed = 1
        for count in groups:
            meter.step(count)
            fixed *= comb(free, count)
            free -= count
        return fixed
    remaining = sum(length * count for length, count in cycles)
    states = {groups: 1}
    for length, count in reversed(cycles):
        for _ in range(count):
            remaining -= length
            following: Counter[tuple[int, ...]] = Counter()
            for needed, ways in states.items():
                meter.step(len(needed) + 1)
                total = sum(needed)
                if total <= remaining:
                    following[needed] += ways
                if total <= remaining + length:
                    for group, size in enumerate(needed):
                        if size >= length:
                            following[(*needed[:group], size - length, *needed[group + 1:])] += ways
            states = following
    return states.get((0,) * len(groups), 0)


def _count_placement_orbits(spec: DistinctPlacementInput, meter: _Meter) -> dict:
    if spec.slots > _BOARD_SLOTS or any(value is not None for value in (spec.placement, spec.ordinal, spec.address)):
        raise ValueError("placement symmetry counts a finite slot domain without an ordinal or position query")
    identity = tuple(range(spec.slots))
    slots = set(identity)
    generators = list(dict.fromkeys(tuple(order) for order in spec.symmetry_generators or ()))
    if any(len(order) != len(identity) or set(order) != slots for order in generators):
        raise ValueError("each slot generator must be a permutation")
    relation: set[tuple[int, ...]] = set()
    is_inclusion = None
    groups = dict(spec.groups)
    if spec.anchor_pair is not None:
        left, right = spec.anchor_pair.groups
        if left == right or groups.get(left) != 1 or groups.get(right) != 1:
            raise ValueError("the ordered relation needs two different singleton groups")
        del groups[left], groups[right]
        listed, excluded = spec.anchor_pair.allowed, spec.anchor_pair.excluded
        if (listed is None) == (excluded is None):
            raise ValueError("declare either the allowed or the excluded anchor pairs")
        relation = {tuple(pair) for pair in (listed if listed is not None else excluded)}
        if any(a == b or a not in slots or b not in slots for a, b in relation):
            raise ValueError("each anchor pair needs distinct in-range slots")
        for generator in generators:
            meter.step(len(relation))
            if any((generator[a], generator[b]) not in relation for a, b in relation):
                raise ValueError("a slot generator changes the allowed anchor relation")
        is_inclusion = listed is not None

    motions = _slot_group(generators, identity, meter)
    needed = tuple(sorted(groups.values()))
    fixed_counts = []
    anchor_counts = []
    reused: dict[tuple[tuple[int, int], ...], int] = {}
    for motion in motions:
        fixed_pairs = 1
        if is_inclusion is not None:
            meter.step(len(identity) + len(relation))
            fixed_slots = {slot for slot in identity if motion[slot] == slot}
            matched = sum(a in fixed_slots and b in fixed_slots for a, b in relation)
            fixed_pairs = matched if is_inclusion else len(fixed_slots) * (len(fixed_slots) - 1) - matched
            anchor_counts.append(fixed_pairs)
        if fixed_pairs:
            cycles = _cycle_inventory(motion, meter)
            if is_inclusion is not None:
                cycles[1] -= 2
            signature = tuple(sorted((length, count) for length, count in cycles.items() if count))
            if signature not in reused:
                reused[signature] = _cycle_assignments(signature, needed, meter)
            fixed_counts.append(fixed_pairs * reused[signature])
        else:
            fixed_counts.append(0)
    orbits, remainder = divmod(sum(fixed_counts), len(motions))
    if remainder:
        raise ArithmeticError("the fixed placement sum is inconsistent with the symmetry group")
    answer = {
        "status": "proved", "position_count": str(fixed_counts[0]), "orbits": str(orbits),
        "fixed_counts": [str(count) for count in fixed_counts], "group_order": len(motions),
        "counting_method": "slot_permutation_cycles",
    }
    if anchor_counts:
        anchor_orbits, remainder = divmod(sum(anchor_counts), len(motions))
        if remainder:
            raise ArithmeticError("the fixed anchor sum is inconsistent with the symmetry group")
        answer.update(anchor_orbits=anchor_orbits, fixed_anchor_counts=anchor_counts)
    return answer


def _rank_group(n: int, values: list[int], meter: _Meter) -> int:
    rank, first = 0, 0
    for unplaced, value in zip(range(len(values), 0, -1), values, strict=True):
        meter.step(2 * unplaced)
        rank += comb(n - first, unplaced) - comb(n - value, unplaced)
        first = value + 1
    return rank


def _unrank_group(n: int, size: int, rank: int, meter: _Meter) -> list[int]:
    values, first = [], 0
    for unplaced in range(size, 0, -1):
        meter.step(2 * unplaced)
        low, high = first, n - unplaced
        total = comb(n - first, unplaced)
        while low < high:
            meter.step(unplaced)
            pivot = (low + high + 1) // 2
            if total - comb(n - pivot, unplaced) <= rank:
                low = pivot
            else:
                high = pivot - 1
        values.append(low)
        rank -= total - comb(n - low, unplaced)
        first = low + 1
    return values


def _free_slot(compact: int, occupied: list[int]) -> int:
    slot = compact
    while (following := compact + bisect_right(occupied, slot)) != slot:
        slot = following
    return slot


def address_distinct_placement(spec: DistinctPlacementInput, *, meter: _Meter | None = None) -> dict:
    """Encode or recover exactly one representative of every group placement."""
    group_counts = sorted(spec.groups.items())
    if sum(spec.groups.values()) > min(128, spec.slots):
        raise ValueError("the groups require more slots than the placement index can hold")
    if sum(value is not None for value in (spec.placement, spec.ordinal, spec.address)) > 1:
        raise ValueError("supply one placement, ordinal or address")
    meter = meter if meter is not None else _Meter(5_000_000)
    if spec.symmetry_generators is not None or spec.anchor_pair is not None:
        return _count_placement_orbits(spec, meter)
    remaining = spec.slots
    radices, widths = [], []
    for _, count in group_counts:
        meter.step(count)
        widths.append(remaining)
        radices.append(comb(remaining, count))
        remaining -= count
    population = prod(radices)
    if population.bit_length() > 4096:
        raise ValueError("the exact population exceeds the address size supported by the Floor")
    scope = canonical_request_hash({"schema": "aura.distinct_placements.v1", "slots": spec.slots, "groups": spec.groups})

    ordinal = spec.ordinal or 0
    if spec.address is not None:
        denominator = spec.address.denominator
        numerator = spec.address.numerator
        if (spec.address.scope_sha256 != scope
                or int(denominator, 16 if denominator.startswith("0x") else 10) != population):
            raise ValueError("the address belongs to a different placement space")
        ordinal = int(numerator, 16 if numerator.startswith("0x") else 10)
    if not 0 <= ordinal < population:
        raise ValueError("the ordinal is outside the placement space")

    occupied: list[int] = []
    placement = {}
    group_ordinals: list[int] = []
    if spec.placement is None:
        remainder = ordinal
        for radix in reversed(radices):
            remainder, index = divmod(remainder, radix)
            group_ordinals.append(index)
    elif spec.placement.keys() != spec.groups.keys():
        raise ValueError("each group needs exactly its declared slots")
    for (name, count), n, radix in zip(group_counts, widths, radices, strict=True):
        if spec.placement is None:
            values = [_free_slot(index, occupied) for index in _unrank_group(n, count, group_ordinals.pop(), meter)]
        else:
            values = sorted(spec.placement[name])
            if (len(values) != count or len(set(values)) != count or values[-1] >= spec.slots
                    or set(values).intersection(occupied)):
                raise ValueError("placements must have distinct in-range slots in the declared group sizes")
            relative = [value - bisect_left(occupied, value) for value in values]
            ordinal = ordinal * radix + _rank_group(n, relative, meter)
        placement[name] = [str(value) for value in values]
        occupied = sorted((*occupied, *values))
    return {
        "status": "proved", "position_count": str(population), "placement": placement,
        "address": FloorPositionAddress(numerator=str(ordinal), denominator=str(population),
                                        scope_sha256=scope).model_dump(mode="json"),
    }
