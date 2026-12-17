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
