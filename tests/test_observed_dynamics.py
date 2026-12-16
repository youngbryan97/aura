"""The learner receives observations from an executable world and predicts fresh steps."""

import json

import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", [9, 701])
async def test_native_investigation_fits_and_checks_the_local_simulators_motion(seed):
    from core.cognition.native_problem import work_out_native_problem
    from core.runtime.chat_delivery_journal import canonical_request_hash

    problem = json.dumps({"schema": "aura.native_problem.v1", "backend": "motion investigation", "inputs": {"seed": seed}})
    answer = await work_out_native_problem(problem, within_s=8)
    assert answer is not None and answer.complete
    result = answer.receipt["worker_evidence"]
    assert result["rank"] == result["columns"] == 7
    assert result["maximum_error"] < 1e-6
    assert len(result["fit"]) == 40 and len(result["checks"]) == 16
    assert result["coefficients"][2][2] == pytest.approx(.92, abs=1e-6)
    assert result["coefficients"][4][2] == pytest.approx(.092, abs=1e-6)
    for check in result["checks"]:
        forecast = {key: check[key] for key in ("scene", "inputs", "predicted")}
        assert canonical_request_hash(forecast) == check["forecast_sha256"]


def test_investigation_does_not_keep_a_transition_law_after_a_regime_change():
    from core.cognition.observed_dynamics import investigate_dynamics
    from core.embodiment.simulator_bridge import LocalPhysics2DSimulator

    simulator = LocalPhysics2DSimulator()

    def reset(seed):
        simulator.damping = .92 if seed < 8 else .5
        return simulator.reset(seed).to_vector()[:4]

    result = investigate_dynamics(reset, lambda action: simulator.step(action).to_vector()[:4],
                                  controls=2, seed=0, tolerance=1e-5)
    assert result["status"] == "unresolved"
    assert result["termination"] == "held_out_mismatch"
    assert result["coefficients"] is None
    assert result["maximum_error"] > .01


@pytest.mark.asyncio
async def test_native_investigation_uses_the_law_to_reach_a_fresh_target():
    from core.cognition.native_problem import work_out_native_problem

    request = {"schema": "aura.native_problem.v1", "backend": "motion investigation",
               "inputs": {"seed": 123, "try_goal": True}}
    answer = await work_out_native_problem(json.dumps(request), within_s=8)
    assert answer is not None and answer.complete
    result = answer.receipt["worker_evidence"]
    assert result["pursuit"]["law_sha256"] == result["law"]["receipt_sha256"]
    assert result["pursuit"]["termination"] == "goal_observed"
    assert all(row["error"] <= result["law"]["tolerance"] for row in result["pursuit"]["trials"])
    assert 1 <= len(result["pursuit"]["trials"]) < 160
    assert "the target was reached" in answer.text


def test_target_pursuit_stops_after_a_prediction_error():
    from core.cognition.observed_dynamics import investigate_dynamics, pursue_observed_target
    from core.embodiment.simulator_bridge import LocalPhysics2DSimulator

    simulator = LocalPhysics2DSimulator()

    def step(action):
        return simulator.step(action).to_vector()[:4]

    law = investigate_dynamics(
        lambda seed: simulator.reset(seed).to_vector()[:4],
        step, controls=2, seed=17, tolerance=1e-5,
    )
    initial = simulator.reset(800)
    simulator.damping = .3
    outcome = pursue_observed_target(
        law, initial.to_vector()[:4], initial.target, step, steps=40, arrival_error=.02,
    )
    assert outcome["status"] == "unresolved" and outcome["termination"] == "dynamics_changed"
    assert len(outcome["trials"]) == 1 and outcome["trials"][0]["error"] > law["tolerance"]
