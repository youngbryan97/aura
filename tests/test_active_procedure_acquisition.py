from __future__ import annotations

import json
import random
from itertools import product

import pytest

from core.learning.active_procedure import compile_observation_pool, what_to_observe
from core.learning.procedure_induction import ProcedureInducer, TaskInstance, accuracy


@pytest.mark.parametrize("rows, outputs", [
    (((3,), (-2,), (0,), (8,)), (9, 0)),
    ((((3, 7),), ((0, 1, 2),), ((2,),), ((5, 3),)), ((7, 3), (2,))),
    (((1, 4), (-5, 3), (7, 2), (8, 11)), (25, 81)),
])
def test_fixed_observations_preserve_every_matching_program_and_drop_only_nonmatches(rows, outputs):
    support = (TaskInstance(rows[2], outputs[1]), TaskInstance(rows[0], outputs[0]))
    full = compile_observation_pool(rows)
    restricted = compile_observation_pool(rows, required=support)
    assert full.complete and restricted.complete and restricted.evaluated < full.evaluated
    assert restricted.hypotheses
    assert restricted.hypotheses == tuple(
        (v, p) for v, p in full.hypotheses if (v[0], v[2]) == outputs
    )
    restricted.choose(support)
    for changed in (support[:1], (*support[:1], TaskInstance(rows[0], 17))):
        with pytest.raises(ValueError):
            restricted.choose(changed)
    limited = compile_observation_pool(rows, required=support, fuel=restricted.evaluated - 1)
    assert not limited.complete and limited.choose(support).consensus is None


def test_fixed_observations_cannot_contradict_the_declared_pool():
    rows = ((1,), (3,), (9,))
    for support in ((TaskInstance((2,), 1),), (TaskInstance((1,), 3),) * 2,
                    (TaskInstance((1,), 3), TaskInstance((3,), [1]))):
        with pytest.raises(ValueError):
            compile_observation_pool(rows, required=support)


def _population():
    rng = random.Random(291)
    fixtures = (
        ("calibration", lambda: tuple(rng.randrange(-6, 10) for _ in range(3)),
         lambda row: row[0] * (row[1] - row[2])),
        ("sensor clearance", lambda: (tuple(rng.randrange(-9, 10) for _ in range(rng.randrange(2, 6))),),
         lambda row: max(row[0]) - min(row[0])),
        ("token transformation", lambda: (tuple(rng.randrange(0, 7) for _ in range(rng.randrange(2, 6))),),
         lambda row: tuple(reversed(row[0][1:]))),
    )
    for name, sample, reference in fixtures:
        rows = {}
        while len(rows) < 30:
            rows.setdefault(sample(), None)
        yield name, tuple(rows)[:18], tuple(rows)[18:], reference


@pytest.mark.parametrize(("name", "pool_rows", "holdout", "reference"), list(_population()),
                         ids=("calibration", "clearance", "token-transform"))
def test_two_chosen_observations_acquire_a_transferable_procedure(name, pool_rows, holdout, reference):
    pool = compile_observation_pool(pool_rows)
    learned = ()
    independently_checked = tuple(TaskInstance(row, reference(row)) for row in holdout)
    for _ in range(2):
        possible = tuple(row for row in pool_rows if row not in tuple(item.inputs for item in learned))
        repeated_search = what_to_observe(learned, possible)
        choice = pool.choose(learned)
        assert repeated_search == choice
        assert choice.probe in possible
        assert 0 < choice.worst_remaining < choice.viable_behaviors
        learned += (TaskInstance(choice.probe, reference(choice.probe)),)
    fitted = ProcedureInducer().induce(learned).program
    passive = tuple(TaskInstance(row, reference(row)) for row in pool_rows[:len(learned)])
    passive_fit = ProcedureInducer().induce(passive).program
    assert accuracy(fitted, independently_checked) == 1
    assert ProcedureInducer().induce(()).program is None
    if name == "token transformation":
        assert passive_fit is None or accuracy(passive_fit, independently_checked) < 1
    # The same computed pool serves both choices. Withholding the pool repeats
    # exactly the same computation to produce each choice.
    assert pool.evaluated > 0
    assert all(row.inputs not in pool_rows for row in independently_checked)


def test_partial_search_cannot_certify_its_only_observed_hypothesis():
    support = (TaskInstance((1,), 1),)
    choices = ((4,), (12,))
    limited = what_to_observe(support, choices, fuel=1)
    assert limited.viable_behaviors == 1 and not limited.complete_search
    assert limited.consensus is None
    with pytest.raises(ValueError, match="distinct"):
        what_to_observe(support, ((1,), (7,)))


def test_second_observation_can_depend_on_the_first_measurement(monkeypatch):
    from core.learning import active_procedure
    from core.learning.procedure_induction import Program

    predictions = (
        (1, 1, 1, 1, 0), (0, 1, 1, 0, 0), (0, 0, 0, 1, 0), (1, 1, 0, 0, 1),
        (1, 0, 1, 1, 1), (1, 1, 1, 1, 1), (0, 1, 0, 0, 1), (0, 1, 0, 0, 0),
    )
    rows = tuple((index,) for index in range(5))
    # Only the observation policy is under test. The finite behavior vectors
    # stand in for predictions from the executable grammar.
    hypotheses = tuple((vector, Program(1, (), projection=0)) for vector in predictions)
    pool = active_procedure.ProcedureObservationPool(rows, hypotheses, 0, True)
    immediate = pool.choose(())
    looked_ahead = pool.choose((), observations_left=2)
    assert immediate.probe == (0,)
    assert looked_ahead.probe == (2,)
    assert looked_ahead.worst_remaining == immediate.worst_remaining == 4
    assert looked_ahead.worst_after_plan == 2
    for value in (0, 1):
        second = pool.choose((TaskInstance(looked_ahead.probe, value),))
        assert second.worst_remaining <= looked_ahead.worst_after_plan
    budgeted = pool.choose((), observations_left=2, probe_costs=(1, 2, 3, 4, 5), observation_budget=2)
    assert budgeted.probe == (0,) and budgeted.probe_cost == 1
    assert budgeted.observations_planned == 1
    assert budgeted.worst_after_plan == budgeted.worst_remaining
    exhausted = pool.choose((), observation_budget=0)
    assert exhausted.probe is None and exhausted.budget_exhausted
    assert exhausted.viable_behaviors == len(predictions) and exhausted.consensus is None
    monkeypatch.setattr(active_procedure, "_MAX_POLICY_INTERSECTIONS", 0)
    limited = pool.choose((), observations_left=2)
    assert limited.probe == immediate.probe and not limited.complete_plan


def test_a_bounded_policy_reuses_each_observation_across_an_adaptive_plan():
    from core.learning.active_procedure import ProcedureObservationPool
    from core.learning.procedure_induction import Program

    rows = tuple((index,) for index in range(4))
    predictions = tuple((0, *bits) for bits in product((0, 1), repeat=3))
    hypotheses = tuple((vector, Program(1, (), projection=0)) for vector in predictions)
    pool = ProcedureObservationPool(rows, hypotheses, 0, True)
    costs = (1, 2, 3, 4)

    short = pool.choose((), observations_left=2, probe_costs=costs, observation_budget=9)
    long = pool.choose((), observations_left=3, probe_costs=costs, observation_budget=9)
    assert short.worst_after_plan == 2
    assert long.complete_plan and long.observations_planned == 3 and long.worst_after_plan == 1
    assert long.probe == (1,) and long.probe_cost == 2
    assert pool.choose((), observations_left=24, probe_costs=costs, observation_budget=9) == long
    for vector in predictions:
        remaining = 9
        observations = ()
        for horizon in (3, 2, 1):
            chosen = pool.choose(
                observations, observations_left=horizon, probe_costs=costs, observation_budget=remaining,
            )
            slot, = chosen.probe
            observations += (TaskInstance(chosen.probe, vector[slot]),)
            remaining -= chosen.probe_cost
        resolved = pool.choose(observations, observation_budget=remaining)
        assert resolved.viable_behaviors == 1 and resolved.consensus is not None and remaining == 0

    limited = pool.choose((), observations_left=4, probe_costs=costs, observation_budget=8)
    assert limited.complete_plan and limited.observations_planned == 2 and limited.worst_after_plan == 2
    no_split = pool.choose((), observations_left=4, probe_costs=costs, observation_budget=1)
    assert no_split.probe is None and no_split.viable_behaviors == 8
    assert not no_split.budget_exhausted and no_split.consensus is None


def test_observation_planning_minimizes_total_cost_at_the_same_worst_case_remainder():
    from core.learning.active_procedure import ProcedureObservationPool
    from core.learning.procedure_induction import Program

    rows = ((0,), (1,), (2,))
    hypotheses = tuple(((index, first, second), Program(1, (), projection=0))
                       for index, (first, second) in enumerate(product((0, 1), repeat=2)))
    pool = ProcedureObservationPool(rows, hypotheses, 0, True)
    costs = (8, 1, 2)

    single = pool.choose((), observations_left=1, probe_costs=costs)
    assert single.probe == (0,) and single.minimum_plan_cost == 8
    plan = pool.choose((), observations_left=2, probe_costs=costs)
    assert plan.probe == (1,) and plan.observations_planned == 2
    assert plan.worst_after_plan == single.worst_after_plan == 1 and plan.minimum_plan_cost == 3
    for vector, _ in hypotheses:
        second = pool.choose((TaskInstance((1,), vector[1]),), probe_costs=costs,
                             observation_budget=plan.minimum_plan_cost - plan.probe_cost)
        assert second.probe == (2,) and second.minimum_plan_cost == second.probe_cost == 2


def test_the_cost_of_a_reduction_does_not_require_resolving_every_cheaper_branch():
    from core.learning.active_procedure import ProcedureObservationPool
    from core.learning.procedure_induction import Program

    rows = ((0,), (1,), (2,))
    predictions = ((0, 0, 0), (0, 0, 1), (0, 0, 2), (1, 0, 0), (1, 1, 0))
    pool = ProcedureObservationPool(rows, tuple((vector, Program(1, (), projection=0)) for vector in predictions), 0, True)
    # The largest branch cannot be split with the affordable probes. The
    # cheaper second probe would only split a branch already below the limit.
    plan = pool.choose((), observations_left=2, probe_costs=(3, 1, 9), observation_budget=4)
    assert plan.probe == (0,) and plan.worst_after_plan == 3
    assert plan.minimum_plan_cost == 3 and plan.observations_planned == 1


@pytest.mark.asyncio
async def test_registered_worker_chooses_an_observation_without_witnessing_its_output():
    from core.cognition.native_problem import work_out_native_problem

    problem = json.dumps({
        "schema": "aura.native_problem.v1", "backend": "procedure observation",
        "inputs": {"support": [{"inputs": [[1, 5]], "output": 4}],
                   "probes": [[[1, 2, -3]], [[0, 7]], [[-7, 2, -1, 2]]], "depth": 2, "observations_left": 5},
    })
    result = await work_out_native_problem(problem, within_s=4)
    assert result is not None and result.complete
    found = result.receipt["worker_evidence"]
    assert found["search_complete"]
    assert found["probe"] in [[[1, 2, -3]], [[0, 7]], [[-7, 2, -1, 2]]]
    assert 0 < found["worst_remaining"] < found["viable_behaviors"]
    assert "output" not in found
    source = json.loads(problem)
    source["inputs"].update(observation_budget=0, probe_costs=[1, 3, 2])
    unaffordable = await work_out_native_problem(json.dumps(source), within_s=4)
    assert unaffordable is not None and not unaffordable.complete
    receipt = unaffordable.receipt["worker_evidence"]
    assert receipt["budget_exhausted"] and receipt["probe"] is None
    assert receipt["status"] == "unresolved"


@pytest.mark.asyncio
async def test_selected_observations_persist_through_a_new_worker_and_require_the_artifact(tmp_path):
    from core.cognition.worked_apart import Worked, worked_apart
    from core.learning.observed_procedure import APPLICATION_SCHEMA, EXAMPLES_SCHEMA

    _, rows, hidden, reference = next(fixture for fixture in _population() if fixture[0] == "token transformation")
    pool = compile_observation_pool(rows)
    observations = ()
    for _ in range(2):
        probe = pool.choose(observations).probe
        observations += (TaskInstance(probe, reference(probe)),)

    def example(instance):
        return {"inputs": instance.inputs, "output": instance.output}

    raw = json.dumps({
        "schema": EXAMPLES_SCHEMA, "support": [example(item) for item in observations],
        "checks": [example(TaskInstance(row, reference(row))) for row in hidden[:2]],
    })
    source = tmp_path / "observed.json"
    source.write_text(raw, encoding="utf-8")
    fitted = await worked_apart(
        "observed_procedure", {"text": source.read_text(), "path": str(source), "apply": False}, within_s=4,
    )
    assert isinstance(fitted, Worked) and fitted.established
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps(fitted.evidence), encoding="utf-8")
    new = hidden[2]
    experience = {"schema": APPLICATION_SCHEMA, "inputs": new}
    for retained in (True, False):
        payload = {**experience, "artifact": json.loads(artifact.read_text()) if retained else None}
        applied = await worked_apart(
            "observed_procedure", {"text": json.dumps(payload), "path": str(artifact), "apply": True}, within_s=4,
        )
        assert isinstance(applied, Worked) and applied.established is retained
        if retained:
            assert applied.evidence["result"] == list(reference(new))
            assert applied.evidence["input_previously_checked"] is False
