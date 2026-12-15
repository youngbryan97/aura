from random import Random

import pytest

from core.cognition.floor_problem import FloorProblemRequest, floor_proof_outcome, solve_floor_problem
from core.cognition.integer_affine_frame import AffineWork
from core.cognition.lattice_paths import lattice_reach
from core.cognition.native_problem import work_out_native_problem


def test_piece_translation_and_blocking_are_exact_at_large_scale():
    far = 10**60
    offsets = ((0, 2), (0, -3), (0, 0, 1))
    origin = (1, 2, 3)
    bounds = ((0, 4 * far), (-6 * far, 2), (0, 4 * far**2))
    wall = ((2*far + 1, 2*far + 9), (2 - 3*far, 2 - 3*far), (far**2, 4*far**2))
    result = lattice_reach(origin, offsets, bounds, (wall,), 2*far, work=AffineWork(10_000, 4096))
    assert result.stopped_at == far and result.reason == "blocker"
    assert result.at(far - 1) == (2*far - 1, 5 - 3*far, (far - 1)**2 + 3)
    assert result.proof_steps < 10_000
    shift = (-5, 10, 20)

    def move_box(box):
        return tuple((low + delta, high + delta) for (low, high), delta in zip(box, shift, strict=True))

    moved = lattice_reach(tuple(a + d for a, d in zip(origin, shift, strict=True)), offsets, move_box(bounds),
                          (move_box(wall),), 2*far, work=AffineWork(10_000, 4096))
    assert moved.last_step == result.last_step and moved.proof_steps <= 10_000
    assert moved.at(20) == tuple(a+d for a, d in zip(result.at(20), shift, strict=True))


def test_exact_prefix_matches_independent_enumeration_in_one_to_five_dimensions():
    rng = Random(951)
    for _ in range(275):
        size = rng.randint(1, 5)
        degree = rng.randint(1, 5)
        coefficients = tuple((0, *(rng.randint(-3, 3) for _ in range(degree))) for _ in range(size))
        horizon = rng.randint(0, 24)
        bounds = tuple((-rng.randint(0, 20), rng.randint(0, 20)) for _ in range(size))
        blockers = (tuple((1, 3) for _ in range(size)), tuple((-7, -2) for _ in range(size)))

        def contains(point, box):
            return all(left <= coord <= right for coord, (left, right) in zip(point, box, strict=True))

        first = None
        points = []
        for k in range(horizon + 1):
            point = tuple(sum(value * k**i for i, value in enumerate(axis)) for axis in coefficients)
            if not contains(point, bounds) or any(contains(point, box) for box in blockers):
                first = k
                break
            points.append(point)
        got = lattice_reach((0,)*size, coefficients, bounds, blockers, horizon, work=AffineWork(100_000, 4096))
        assert got.stopped_at == first
        assert [got.at(k) for k in range(got.last_step + 1)] == points


INPUTS = {"origin": [2, 7], "offsets": [[0, 1], [0, -1]], "bounds": [[0, 8], [0, 8]],
          "blockers": [[[4, 4], [5, 5]]], "horizon": 5}


def test_floor_seals_the_reachable_prefix_and_reports_budget_exhaustion():
    request = FloorProblemRequest.model_validate(
        {"schema": "aura.floor_problem.v1", "problem": {"kind": "lattice_path", **INPUTS}}
    )
    result = solve_floor_problem(request)
    assert floor_proof_outcome(request, result).complete
    assert result["last_position"] == (3, 6) and result["stopped_at"] == 2
    assert solve_floor_problem(request.model_copy(update={"fuel": 1}))["status"] == "unresolved"


@pytest.mark.asyncio
async def test_native_problem_uses_the_registered_path_solver():
    import json

    result = await work_out_native_problem(
        json.dumps({"schema": "aura.native_problem.v1", "backend": "lattice path", "inputs": INPUTS}),
        within_s=15.0,
    )
    assert result is not None and result.complete
    assert "Step 2 meets a blocked region" in result.text


def test_floor_transports_a_large_grid_by_sparse_tile_cycles():
    width = 10**40
    proof = FloorProblemRequest.model_validate({
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "lattice_tiles", "grid_shape": [2, 2, 10**20], "tile_shape": [width, 5, 6],
            "cycles": [[[0, 0, 0], [1, 1, 9], [1, 0, 5]]],
            "regions": [
                {"tile": [0, 0, 0], "bounds": [[3, 4], [0, 1], [2, 2]]},
                {"tile": [0, 1, 0], "bounds": [[0, 0], [0, 0], [0, 0]]},
            ],
        },
    })
    answer = solve_floor_problem(proof)
    assert floor_proof_outcome(proof, answer).complete
    assert answer["positions"] == 120 * width * 10**20 and answer["moved_positions"] == 90 * width
    assert answer["regions"][0]["global_bounds"] == [(width + 3, width + 4), (5, 6), (56, 56)]
    assert answer["regions"][1]["target_tile"] == (0, 1, 0)


def test_an_overlapping_permutation_cannot_claim_tile_reuse():
    from core.cognition.lattice_tiles import LatticeTilesSpec

    with pytest.raises(ValueError, match="disjoint"):
        LatticeTilesSpec(tile_shape=[8, 8], grid_shape=[2, 2],
                         cycles=[[[0, 0], [1, 1]], [[0, 0], [0, 1]]]).prove(fuel=100)


def test_one_proof_represents_all_co_moving_origins_without_enumerating():
    from core.cognition.lattice_paths import LatticePathSpec

    spread = 10**45
    answer = LatticePathSpec.model_validate(
        {**INPUTS, "co_moving_shifts": [[-spread, spread], [-spread, spread]]}
    ).prove(fuel=200)
    assert answer["last_step"] == 1
    assert answer["placement_count"] == (2 * spread + 1)**2
    assert answer["placement_sample_pairs"] == 2 * answer["placement_count"]
    assert answer["last_position_box"] == [(3-spread, 3+spread), (6-spread, 6+spread)]
    assert answer["proof_steps"] < 200
