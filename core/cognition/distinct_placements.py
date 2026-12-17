"""Rank finite placements of exchangeable groups without collisions."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from itertools import combinations
from math import comb, prod
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.exact_position_address import FloorPositionAddress
from core.cognition.the_floor_she_stands_on import _Meter
from core.runtime.chat_delivery_journal import canonical_request_hash

_Slot = Annotated[int, Field(ge=0, lt=1 << 256)]
_Name = Annotated[str, Field(min_length=1, max_length=128)]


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


class DistinctPlacementInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    slots: int = Field(ge=1, lt=1 << 256)
    groups: dict[_Name, Annotated[int, Field(ge=1, le=128)]] = Field(min_length=1, max_length=128)
    placement: dict[_Name, list[_Slot]] | None = Field(default=None, max_length=128)
    ordinal: int | None = Field(default=None, ge=0, lt=1 << 4096)
    address: FloorPositionAddress | None = None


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
