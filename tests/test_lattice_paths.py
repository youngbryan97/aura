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
    from core.cognition.floor_result_text import floor_result_text

    rendered = floor_result_text(request, result, floor_proof_outcome(request, result))
    assert "```aura-plot" in rendered and '"points":[[2,7],[3,6]]' in rendered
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
    display = json.loads(result.text.split("```aura-plot\n", 1)[1].removesuffix("\n```"))
    assert display["basis"] == "computed" and display["axes"] == ["x", "y"]
    assert display["series"][0]["points"] == [[2, 7], [3, 6]]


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


def test_interleaved_spiral_samples_use_one_polynomial_per_phase():
    from core.cognition.lattice_paths import LatticePathSpec

    radius = 10**34
    answer = LatticePathSpec.model_validate({
        "origin": [0, 0], "offsets": [[0, 4], [0]],
        "following_phases": [[[0], [1, 4]], [[-2, -4], [0]], [[0], [-3, -4]]],
        "bounds": [[-10*radius, 10*radius], [-10*radius, 10*radius]],
        "blockers": [[[0, 0], [4*radius + 1, 4*radius + 1]]],
        "horizon": 8*radius,
    }).prove(fuel=200)
    # At chronological step k, take the formula for k % 4 and use k // 4.
    assert answer["period"] == 4
    assert answer["last_step"] == 4*radius
    assert answer["stopped_at"] == 4*radius + 1 and answer["reason"] == "blocker"
    assert answer["last_position"] == (4*radius, 0)


def test_a_later_phase_can_leave_the_board_at_its_first_sample():
    from core.cognition.lattice_paths import LatticePathSpec

    answer = LatticePathSpec.model_validate({
        "origin": [0], "offsets": [[0, 1]], "following_phases": [[[100, -1]]],
        "bounds": [[0, 5]], "horizon": 6,
    }).prove(fuel=100)
    assert answer["stopped_at"] == 1 and answer["reason"] == "boundary"
    assert answer["last_position"] == (0,)


def test_tile_seam_reuse_requires_same_adjacency():
    from core.cognition.lattice_tiles import LatticeTilesSpec

    swap = [[[0], [1]]]
    assert LatticeTilesSpec(tile_shape=[1], grid_shape=[2], cycles=swap).prove(fuel=100)[
        "unit_adjacency_preserved"
    ]
    answer = LatticeTilesSpec(tile_shape=[10**28], grid_shape=[2], cycles=swap).prove(fuel=100)
    assert not answer["unit_adjacency_preserved"]
    assert abs(answer["seam_counterexample"]["image_difference"][0]) == 2 * 10**28 - 1


@pytest.mark.asyncio
async def test_path_reaches_the_ordinary_floor_chat_handler_with_no_generation():
    import json

    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_floor_analysis import read_explicit_floor_problem

    signed_input = json.dumps({"schema": "aura.floor_problem.v1", "problem": {"kind": "lattice_path", **INPUTS}})
    with recording_turn("exact-movement", phases_available=()) as turn:
        result = await read_explicit_floor_problem(signed_input)
    assert result is not None
    reply, status = result
    assert status == "floor_proved" and "Step 2 meets a blocked region" in reply
    observation, = turn.floor_problem_outcomes
    assert observation["kind"] == "lattice_path" and observation["work"] > 0
    assert not turn.model_generation


def test_fixed_frame_origin_proof_covers_every_start_in_a_huge_box():
    from core.cognition.lattice_paths import LatticePathSpec

    width = 10**45
    proof = LatticePathSpec.model_validate({
        "origin": [1, 1], "offsets": [[0, 1], [0, -4, 1]],
        "bounds": [[0, width], [0, width]], "horizon": 4, "check_fixed_frame_origins": True,
    }).prove(fuel=500)
    # The second axis reaches its minimum at k=2. Using only the two endpoints
    # would claim starts with second coordinate 0, 1, 2, or 3.
    origins = proof["origins_for_full_horizon"]
    assert origins["status"] == "proved"
    assert origins["boundary_origin_box"] == ((0, width - 4), (4, width))
    assert origins["boundary_origin_count"] == (width - 3)**2
    assert proof["last_step"] == 0


def test_fixed_frame_returns_a_concrete_origin_when_a_blocker_breaks_reuse():
    from core.cognition.lattice_paths import LatticePathSpec

    proof = LatticePathSpec.model_validate({
        "origin": [0, 0], "offsets": [[0, 1], [0, -1]],
        "bounds": [[0, 10], [-10, 10]], "blockers": [[[5, 5], [5, 5]]],
        "horizon": 4, "check_fixed_frame_origins": True,
    }).prove(fuel=500)
    result = proof["origins_for_full_horizon"]
    assert result["status"] == "mixed_or_blocked"
    witness = result["blocked_example"]
    x, y = witness["origin"]
    step = witness["step"]
    assert (x + step, y - step) == (5, 5)
    assert 0 <= x <= 6 and -6 <= y <= 10


def test_blocked_origin_does_not_prevent_checking_other_origins():
    from core.cognition.lattice_paths import LatticePathSpec

    proof = LatticePathSpec.model_validate({
        "origin": [0], "offsets": [[0, 1]], "bounds": [[0, 9]], "blockers": [[[0, 0]]],
        "horizon": 2, "check_fixed_frame_origins": True,
    }).prove(fuel=100)
    assert proof["samples"] == 0 and proof["stopped_at"] == 0
    assert proof["reason"] == "blocker" and proof["last_position"] is None
    assert proof["origins_for_full_horizon"]["blocked_example"] == {"step": 0, "origin": (0,)}


def test_injective_affine_frame_preserves_the_proof_and_compiles_the_image():
    from core.cognition.lattice_paths import LatticePathSpec

    answer = LatticePathSpec.model_validate({
        **INPUTS, "co_moving_linear_map": [[1, 1], [-2, 0], [0, 3]],
        "co_moving_shifts": [[-3, 3], [0, 0], [4, 5]],
    }).prove(fuel=500)
    assert answer["stopped_at"] == 2
    region = answer["coordinate_transport"]
    assert region["phase_coordinates"] == (((9, 0), (-4, -2), (21, -3)),)
    assert region["last_position"] == (9, -6, 18)
    assert answer["last_position_box"] == [(6, 12), (-6, -6), (22, 23)]


def test_map_that_collapses_an_axis_cannot_reuse_blocking_proof():
    from core.cognition.lattice_paths import LatticePathSpec

    spec = LatticePathSpec.model_validate({**INPUTS, "co_moving_linear_map": [[1, 1], [2, 2]]})
    with pytest.raises(ValueError, match="merges distinct"):
        spec.prove(fuel=500)


def test_exact_correspondences_determine_an_affine_frame_and_reject_inconsistent_pairs():
    from core.cognition.lattice_paths import LatticePathSpec

    pairs = [
        {"before": [2, 3], "after": [19, 3, 16]},
        {"before": [3, 3], "after": [21, 2, 16]},
        {"before": [2, 6], "after": [22, 3, 25]},
        {"before": [4, 6], "after": [26, 1, 25]},
    ]
    answer = LatticePathSpec.model_validate({**INPUTS, "frame_correspondences": pairs}).prove(fuel=500)
    transport = answer["coordinate_transport"]
    assert transport["inferred_from_pairs"]
    assert transport["linear_map"] == [[2, 1], [-1, 0], [0, 3]] and transport["offset"] == (12, 5, 7)
    assert transport["last_position"] == (24, 2, 25) and answer["stopped_at"] == 2
    short = LatticePathSpec.model_validate({**INPUTS, "frame_correspondences": pairs[:2]}).prove(fuel=500)
    assert short["status"] == "unresolved"
    pairs[-1]["after"] = [26, 1, 24]
    with pytest.raises(ValueError, match="inconsistent"):
        LatticePathSpec.model_validate({**INPUTS, "frame_correspondences": pairs}).prove(fuel=500)
