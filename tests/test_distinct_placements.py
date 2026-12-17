from __future__ import annotations

import json
import math

import pytest

from core.cognition.distinct_placements import (
    DistinctPlacementInput,
    address_distinct_placement,
    distinct_placements,
)
from core.cognition.native_problem import work_out_native_problem


def test_each_small_index_matches_explicit_collision_free_placements():
    domain = {"groups": {"a": 2, "b": 1, "c": 2}, "slots": 6}
    placements = list(distinct_placements(tuple(range(6)), (2, 1, 2)))
    assert len(placements) == len(set(placements)) == 180
    for index, (a, b, c, d, e) in enumerate(placements):
        entries = {"a": [a, b], "b": [c], "c": [d, e]}
        query = DistinctPlacementInput.model_validate({**domain, "placement": entries})
        encoded = address_distinct_placement(query)
        assert encoded["position_count"] == "180"
        assert encoded["address"]["numerator"] == str(index)
        assert address_distinct_placement(DistinctPlacementInput.model_validate({
            **domain, "address": encoded["address"],
        })) == encoded


def test_slot_orbits_match_explicit_rotation_with_ordered_anchors():
    slots = tuple(range(6))
    rotation = [(slot + 1) % len(slots) for slot in slots]
    allowed = {(a, (a + 2) % len(slots)) for a in slots}
    placements = [
        (a, b, group, other) for a, b, *tail in distinct_placements(slots, (1, 1, 2, 1))
        if (a, b) in allowed for group, other in [(tuple(tail[:2]), tail[2])]
    ]
    classes = {
        min(((a + shift) % 6, (b + shift) % 6, tuple(sorted((p + shift) % 6 for p in group)),
             (other + shift) % 6) for shift in slots)
        for a, b, group, other in placements
    }
    given = {"slots": 6, "groups": {"left": 1, "right": 1, "paired": 2, "marked": 1},
             "symmetry_generators": [rotation],
             "anchor_pair": {"groups": ["left", "right"], "allowed": [list(pair) for pair in allowed]}}
    result = address_distinct_placement(DistinctPlacementInput.model_validate(given))
    assert result["orbits"] == str(len(classes))
    assert result["position_count"] == str(len(placements))
    given["anchor_pair"]["allowed"].pop()
    with pytest.raises(ValueError, match="changes the allowed anchor relation"):
        address_distinct_placement(DistinctPlacementInput.model_validate(given))


@pytest.mark.asyncio
async def test_native_slot_symmetry_counts_geometric_orbits_of_ordered_anchors():
    size = 8
    cells = [(row, column) for row in range(size) for column in range(size)]
    rotation = [column * size + (size - 1 - row) for row, column in cells]
    reflection = [row * size + (size - 1 - column) for row, column in cells]
    excluded = [
        [a, b]
        for a, (ar, ac) in enumerate(cells)
        for b, (br, bc) in enumerate(cells)
        if a != b and max(abs(ar - br), abs(ac - bc)) <= 1
    ]
    inputs = {
        "slots": len(cells), "groups": {"anchor_a": 1, "anchor_b": 1, "same": 3, "single": 1},
        "symmetry_generators": [rotation, reflection],
        "anchor_pair": {"groups": ["anchor_a", "anchor_b"], "excluded": excluded},
    }
    result = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": "distinct placements", "inputs": inputs,
    }, separators=(",", ":")), within_s=4)
    assert result is not None and result.complete
    evidence = result.receipt["worker_evidence"]
    assert evidence["group_order"] == 8
    assert evidence["anchor_orbits"] == 462
    assert int(evidence["position_count"]) * 2 == 16_119_489_120
    assert int(evidence["orbits"]) * 2 == 2_014_955_040


def test_symmetry_can_fix_exchangeable_occupants_without_fixing_the_slot():
    result = address_distinct_placement(DistinctPlacementInput.model_validate({
        "slots": 5, "groups": {"pair_a": 2, "pair_b": 2}, "symmetry_generators": [[1, 0, 3, 2, 4]],
    }))
    assert result["fixed_counts"] == ["30", "2"]
    assert result["orbits"] == "16"


@pytest.mark.asyncio
async def test_native_address_uses_a_big_exact_binomial_without_enumerating_positions():
    slots = 10**44
    given = {"slots": slots, "groups": {"repeated": 3, "marked": 1},
             "placement": {"marked": [0], "repeated": [slots - 1, 2, slots // 2]}}

    async def solve(inputs):
        result = await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "distinct placements", "inputs": inputs,
        }), within_s=4)
        assert result is not None
        return result.complete, result.receipt["worker_evidence"]

    complete, evidence = await solve(given)
    assert complete and evidence["position_count"] == str(slots * math.comb(slots - 1, 3))
    domain = {key: given[key] for key in ("slots", "groups")}
    complete, from_address = await solve({**domain, "address": evidence["address"]})
    assert complete and from_address == evidence
    assert from_address["placement"]["repeated"] == ["2", str(slots // 2), str(slots - 1)]
    assert not (await solve({**domain, "slots": slots - 1, "address": evidence["address"]}))[0]
    assert not (await solve({**domain, "placement": {"marked": [0], "repeated": [0, 1, 2]}}))[0]
