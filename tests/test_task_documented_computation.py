"""The task engine must carry the same registered values as an owner turn."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.agency.autonomous_task_engine import AutonomousTaskEngine, StepStatus, TaskPlan
from tests.test_documented_composition import JOIN, OUT_OF_ORDER, PAIR, PROFILE, Adjusted, Index, Profile, Tally, Total, catalog

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def restored(plan):
    return TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr("core.agency.autonomous_task_engine.config",
                        SimpleNamespace(paths=SimpleNamespace(data_dir=tmp_path)))
    tools = catalog()
    monkeypatch.setattr("core.cognition.invoking_herself.discoverable_skills", lambda **_: tools)
    engine = AutonomousTaskEngine(None)
    engine.MAX_RETRIES = 0
    engine._persist_plan_state = AsyncMock(return_value=True)
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncMock(return_value=True))
    calls = []
    changes = {}

    async def dispatch(name, arguments, **options):
        assert options["origin"] == "user"
        calls.append((name, arguments))
        result = await tools[name].skill_class().execute(arguments, options)
        return result | changes if name == Index.name else result

    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=dispatch))

    async def planned(goal=JOIN):
        plan = await engine._decompose_goal(goal, "measure", {"origin": "user"})
        assert plan is not None and plan.steps, plan.context
        assert [step.calculation_output for step in plan.steps] == ["value"] + ["amount"] * (len(plan.steps) - 1)
        plan.token_id = engine._capability_manager.generate_token([step.tool for step in plan.steps]).token_id
        return plan

    return engine, planned, calls, changes, tools


@pytest.mark.asyncio
async def test_restored_calculation_keeps_all_declared_result_ports(runner):
    engine, _, calls, _, tools = runner
    tools.update(catalog(Profile, Total))
    plan = await engine._decompose_goal(PROFILE, "measure", {"origin": "user"})
    assert plan is not None and len(plan.steps) == 2
    assert plan.steps[0].calculation_output == ("adjusted", "balance")
    plan.token_id = engine._capability_manager.generate_token([step.tool for step in plan.steps]).token_id
    await engine._execute_step_with_retry(plan.steps[0], plan)
    assert plan.steps[0].observed_outputs == {"adjusted": [22, 1, -2], "balance": 21}

    recovered = restored(plan)
    await engine._execute_plan(recovered, None)
    assert recovered.steps[1].result_summary == "441"
    assert calls == [(Profile.name, {"y0": [29, 8, 5], "z1": 7}),
                     (Total.name, {"p": [22, 1, -2], "q": 21})]

    tampered = restored(plan)
    tampered.steps[0].observed_outputs["balance"] = 40
    await engine._execute_plan(tampered, None)
    assert tampered.status == "failed" and len(calls) == 2


@pytest.mark.asyncio
async def test_resume_after_producer_uses_one_checked_result_twice(runner):
    engine, planned, calls, _, _ = runner
    plan = await planned()
    await engine._execute_step_with_retry(plan.steps[0], plan)
    assert plan.steps[0].verified, plan.steps[0].error
    recovered = restored(plan)
    await engine._execute_plan(recovered, None)
    assert calls == [(Index.name, {"y0": [29, 8, 5], "z1": 7}),
                     (Tally.name, {"p": 22, "q": 3}), (Tally.name, {"p": 22, "q": 66})], recovered.steps
    result = await engine._synthesize_result(restored(recovered), 0)
    assert result.steps_completed == 3 and "1452" in result.summary
    assert "untrusted" not in json.dumps(recovered.to_runtime_dict())
    assert recovered.steps[2].observed_input_digests == {
        "p": recovered.steps[0].observed_output_digest, "q": recovered.steps[1].observed_output_digest,
    }
    tampered = restored(recovered)
    tampered.steps[-1].result_summary = "88888"
    result = await engine._synthesize_result(tampered, 0)
    assert result.steps_completed == 2 and "88888" not in result.summary


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["roles", "clause", "links", "receipt", "observation", "schema", "dependency", "scope"])
async def test_saved_plan_cannot_reinterpret_verified_output(runner, fault):
    engine, planned, calls, _, tools = runner
    plan = await planned()
    await engine._execute_step_with_retry(plan.steps[0], plan)
    assert plan.steps[0].verified
    recovered = restored(plan)
    first, second, last = recovered.steps
    if fault == "roles":
        tools[Tally.name].description = "Compute a parcel tally. The group count is p and the base reading is q."
    elif fault == "clause":
        last.asked = second.asked
    elif fault == "links":
        last.result_bindings["q"], last.result_bindings["p"] = last.result_bindings["p"], last.result_bindings["q"]
    elif fault == "receipt":
        first.raw_result["calculation_receipt"] = "changed"
    elif fault == "observation":
        first.raw_result["observation"]["value"] = 20
    elif fault == "schema":
        tools[Index.name].contract_version = "changed"
    elif fault == "dependency":
        second.depends_on.clear()
    else:
        tools[Tally.name].effect_scope = "state_mutation"
    await engine._execute_plan(recovered, None)
    assert len(calls) == 1
    assert recovered.status == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [{"effect_verified": False}, {"value": -1}, {"value": 300}, {"value": True}])
async def test_task_holds_consumers_on_failed_producer_or_invalid_input(runner, change):
    engine, planned, calls, changes, _ = runner
    changes.update(change)
    plan = await planned(PAIR)
    await engine._execute_plan(plan, None)
    assert len(calls) == 1
    assert plan.steps[-1].status != StepStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_missing_source_cannot_become_an_independent_task(runner):
    engine, _, calls, _, _ = runner
    plan = await engine._decompose_goal(PAIR.replace("previous", "third"), "bad", {"origin": "user"})
    assert not plan.steps and plan.context.get("unbound_result")
    assert not calls


@pytest.mark.asyncio
async def test_requirement_driven_plan_preserves_the_forward_reference_after_reload(runner):
    engine, planned, calls, _, _ = runner
    plan = await planned(OUT_OF_ORDER)
    assert plan.steps[0].asked in OUT_OF_ORDER and plan.steps[1].asked.startswith("Compute a parcel tally")
    await engine._execute_step_with_retry(plan.steps[0], plan)
    assert plan.steps[0].verified
    recovered = restored(plan)
    await engine._execute_plan(recovered, None)
    assert calls == [(Index.name, {"y0": [29, 8, 5], "z1": 7}), (Tally.name, {"p": 22, "q": 3})]
    assert recovered.steps[1].observed_input_digests == {"p": recovered.steps[0].observed_output_digest}


@pytest.mark.asyncio
@pytest.mark.parametrize("series", [False, True])
async def test_reopen_durable_observation_under_the_same_owner_and_resume_only_the_tail(runner, tmp_path, series):
    import asyncio

    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    engine, planned, calls, _, tools = runner
    if series:
        tools.update(catalog(Adjusted, Total))
    del engine._persist_plan_state
    with bind_shared_past_scope(SharedPastScope("line-3", "operator", "owner")):
        plan = await planned()
        plan.context["task_scope"] = ["operator", "line-3", "owner"]
        plan.status = "running"
        engine._active_plans[plan.plan_id] = plan
        await engine._execute_step_with_retry(plan.steps[0], plan)
        assert plan.steps[0].verified
        assert engine._persist_path.is_relative_to(tmp_path)
        assert await engine._persist_plan_state(plan)
    reopened = await asyncio.to_thread(AutonomousTaskEngine, None)
    reopened._safety_registry = engine._safety_registry
    request = {"resume_plan_id": plan.plan_id, "origin": "user"}
    with bind_shared_past_scope(SharedPastScope("line-3", "another", "owner")):
        assert not reopened._recovery_candidates(request)
    with bind_shared_past_scope(SharedPastScope("line-3", "operator", "owner")):
        candidate, = reopened._recovery_candidates(request)
        assert candidate.status == "interrupted"
        result = await reopened.execute_goal(JOIN, context=request)
    assert result.succeeded and result.plan_id == plan.plan_id and ("1323" if series else "1452") in result.summary, result
    assert [name for name, _ in calls] == [Index.name, Tally.name, Tally.name]
    if series:
        assert [args["p"] for _, args in calls[1:]] == [[22, 1, -2], [22, 1, -2]]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["order", "element", "port", "copy"])
async def test_saved_series_must_replay_before_either_consumer(runner, fault):
    engine, planned, calls, _, tools = runner
    tools.update(catalog(Adjusted, Total))
    plan = await planned()
    await engine._execute_step_with_retry(plan.steps[0], plan)
    assert plan.steps[0].verified
    recovered = restored(plan)
    first = recovered.steps[0]
    if fault == "order":
        first.observed_outputs["value"].reverse()
    elif fault == "element":
        first.observed_outputs["value"][1] = True
    elif fault == "port":
        first.observed_output_ports["value"] = "changed"
    else:
        first.raw_result["observation"]["value"].reverse()
    await engine._execute_plan(recovered, None)
    assert len(calls) == 1 and recovered.status == "failed"
