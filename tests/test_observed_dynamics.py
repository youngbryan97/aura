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


def test_pursuit_rechecks_retained_dynamics_before_any_control_is_used():
    from copy import deepcopy

    from core.cognition.observed_dynamics import investigate_dynamics, pursue_observed_target, recheck_observed_dynamics
    from core.embodiment.simulator_bridge import LocalPhysics2DSimulator
    from core.runtime.chat_delivery_journal import canonical_request_hash

    simulator = LocalPhysics2DSimulator()
    law = investigate_dynamics(
        lambda seed: simulator.reset(seed).to_vector()[:4],
        lambda action: simulator.step(action).to_vector()[:4], controls=2, seed=5, tolerance=1e-5,
    )
    retained = json.loads(json.dumps(law))
    assert recheck_observed_dynamics(retained)

    def no_action(_):
        pytest.fail("Rejected proof cannot issue a control")

    tampered = deepcopy(retained)
    tampered["coefficients"][0][0] = 0.0
    tampered["receipt_sha256"] = canonical_request_hash({
        key: value for key, value in tampered.items() if key != "receipt_sha256"
    })
    assert not recheck_observed_dynamics(tampered)
    with pytest.raises(ValueError, match="checked law"):
        pursue_observed_target(tampered, [0.0] * 4, [1.0, 1.0], no_action, steps=1, arrival_error=.02)


@pytest.mark.asyncio
async def test_native_investigation_reaches_a_goal_without_a_velocity_channel():
    from core.cognition.native_problem import work_out_native_problem

    request = {"schema": "aura.native_problem.v1", "backend": "motion investigation",
               "inputs": {"seed": 123, "try_goal": True, "position_only": True}}
    answer = await work_out_native_problem(json.dumps(request), within_s=8)
    assert answer is not None and answer.complete
    evidence = answer.receipt["worker_evidence"]
    assert evidence["state_representation"] == "position_history"
    assert evidence["reset_probe_steps"] == 13
    assert evidence["law"]["rank"] == evidence["law"]["columns"] == 7
    assert evidence["pursuit"]["termination"] == "goal_observed"
    assert "displacement between observations" in answer.text
    for row in evidence["pursuit"]["trials"]:
        dx, dy = row["observed"][2:]
        assert dx == pytest.approx(row["observed"][0] - row["before"][0])
        assert dy == pytest.approx(row["observed"][1] - row["before"][1])


def test_position_history_measures_motion_instead_of_assuming_rest_at_reset():
    from core.cognition.observed_dynamics import position_history_observer

    observed_controls = []

    def advance(action):
        observed_controls.append(action)
        return (5.0,) if len(observed_controls) == 1 else (10.0,)

    reset, step = position_history_observer(lambda _seed: (2.0,), advance, controls=2)
    assert reset(20) == (5.0, 3.0)
    assert observed_controls == [(0.0, 0.0)]
    assert step((0.5, -0.5)) == (10.0, 5.0)
