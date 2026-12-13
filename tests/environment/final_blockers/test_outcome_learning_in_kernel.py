import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.environment.environment_kernel import EnvironmentKernel
from core.environment.adapter import EnvironmentUnavailableError
from core.environment.command import ActionIntent, CommandSpec, CommandStep
from core.environment.governance_bridge import GovernanceDecision
from core.environment.parsed_state import ParsedState


class StateCompilerRecorder:
    def __init__(self, states):
        self.states = list(states)
        self.calls = []

    def compile(self, observation):
        self.calls.append(observation)
        return self.states.pop(0)


class CommandCompilerRecorder:
    def __init__(self, environment_id):
        self.environment_id = environment_id
        self.calls = []

    def compile(self, intent, *, trace_id="", receipt_id=None):
        self.calls.append({"intent": intent, "trace_id": trace_id, "receipt_id": receipt_id})
        return CommandSpec(
            command_id=f"cmd_{len(self.calls)}",
            environment_id=self.environment_id,
            intent=intent,
            preconditions=[],
            steps=[CommandStep(kind="observe", value="execute_intent")],
            expected_effects=[intent.expected_effect],
        )


class ApprovingGovernanceBridge:
    async def decide_action(self, intent):
        return type(
            "Decision",
            (),
            {
                "approved": True,
                "will_receipt_id": "will-test",
                "authority_receipt_id": "auth-test",
                "executive_intent_id": None,
                "capability_token_id": None,
                "reason": "approved",
            },
        )()


@pytest.mark.asyncio
async def test_kernel_observes_parses_before_and_after_execute(fake_adapter):
    fake_adapter.screens = ["before", "after"]
    kernel = EnvironmentKernel(adapter=fake_adapter)
    parsed_before = ParsedState(
        environment_id=kernel.environment_id,
        sequence_id=1,
        self_state={"local_coordinates": (10, 10)},
    )
    parsed_after = ParsedState(
        environment_id=kernel.environment_id,
        sequence_id=2,
        self_state={"local_coordinates": (11, 10)},
    )
    kernel.state_compiler = StateCompilerRecorder([parsed_before, parsed_after])
    kernel.command_compiler = CommandCompilerRecorder(kernel.environment_id)
    kernel.governance_bridge = ApprovingGovernanceBridge()
    
    await kernel.start(run_id="test_run")
    
    intent = ActionIntent(name="move_east", expected_effect="position_changed")
    frame = await kernel.step(intent=intent)
    
    assert len(kernel.state_compiler.calls) == 2
    assert len(kernel.command_compiler.calls) == 1
    assert frame.outcome_assessment is not None
    assert "position_changed" in frame.outcome_assessment.observed_events
    assert frame.receipt.observation_after_id == frame.post_observation.stable_hash()


@pytest.mark.asyncio
@pytest.mark.parametrize(("fault", "reason"), [
    ("command", "execution_command_mismatch"),
    ("run", "observation_run_mismatch"),
    ("environment", "observation_run_mismatch"),
    ("sequence", "observation_not_newer_than_action"),
])
async def test_unbound_post_action_reading_cannot_train_any_store(fake_adapter, monkeypatch, fault, reason):
    execute = fake_adapter.execute

    async def misplaced(command):
        result = await execute(command)
        if fault == "command":
            return replace(result, command_id="other-command")
        changed = {
            "run": {"run_id": "previous-run"},
            "environment": {"environment_id": "another-adapter"},
            "sequence": {"sequence_id": 0},
        }
        return replace(result, observation_after=replace(result.observation_after, **changed[fault]))

    monkeypatch.setattr(fake_adapter, "execute", misplaced)
    kernel = EnvironmentKernel(adapter=fake_adapter)
    kernel.governance_bridge = ApprovingGovernanceBridge()
    kernel.command_compiler = CommandCompilerRecorder(kernel.environment_id)
    kernel.state_compiler = StateCompilerRecorder([ParsedState(environment_id=kernel.environment_id, sequence_id=0)])
    await kernel.start(run_id="current-run")

    frame = await kernel.step(ActionIntent(name="move_east", expected_effect="position_changed"))

    assert len(fake_adapter.executed) == len(kernel.state_compiler.calls) == 1
    assert frame.post_observation is frame.outcome_assessment is None
    assert frame.belief_hash_after == kernel.belief.stable_hash()
    assert not kernel.competence_tracker
    assert frame.receipt.status == "outcome_unverified"
    assert frame.receipt.observation_gap == reason
    assert kernel.blackbox.rows[-1].transition_receipt["observation_gap"] == reason
    assert kernel.run_manager.records[0].contaminated == (fault != "sequence")


@pytest.mark.asyncio
@pytest.mark.parametrize("transport_error", [False, True])
async def test_failed_transport_preserves_perception_without_assigning_credit(fake_adapter, monkeypatch, transport_error):
    execute = fake_adapter.execute

    async def fail(command):
        if transport_error:
            raise EnvironmentUnavailableError("test actuator unavailable")
        recovered = await execute(command)
        return replace(recovered, ok=False, error="transport could not confirm command")

    monkeypatch.setattr(fake_adapter, "execute", fail)
    kernel = EnvironmentKernel(adapter=fake_adapter)
    kernel.governance_bridge = ApprovingGovernanceBridge()
    kernel.command_compiler = CommandCompilerRecorder(kernel.environment_id)
    kernel.state_compiler = StateCompilerRecorder([
        ParsedState(environment_id=kernel.environment_id, sequence_id=index,
                    self_state={"local_coordinates": (index, 0)})
        for index in (0, 1)
    ])
    await kernel.start(run_id="failed-transport")
    frame = await kernel.step(ActionIntent(name="move_east", expected_effect="position_changed"))

    assert frame.outcome_assessment is None
    assert not kernel.competence_tracker
    assert frame.execution_result.ok is False
    if transport_error:
        assert frame.post_observation is None
        assert frame.receipt.status == "outcome_unverified"
        assert frame.receipt.observation_gap == "observation_missing"
    else:
        assert frame.post_observation is not None
        assert frame.post_parsed_state.self_state["local_coordinates"] == (1, 0)
        assert frame.receipt.status == "failed"
        assert frame.receipt.observation_after_id == frame.post_observation.stable_hash()
        assert frame.belief_hash_after != frame.belief_hash_before


@pytest.mark.asyncio
@pytest.mark.parametrize("new_observations", [set(), {"new-object"}])
async def test_information_credit_comes_from_new_observations_of_that_step(fake_adapter, new_observations):
    from core.environment.ontology import SemanticEvent

    kernel = EnvironmentKernel(adapter=fake_adapter)
    kernel.governance_bridge = ApprovingGovernanceBridge()
    kernel.command_compiler = CommandCompilerRecorder(kernel.environment_id)
    kernel.advanced_cognition = None
    context = kernel.environment_id
    message = SemanticEvent("page-message", "message", "You die, victory, and success", context, "fresh",
                            last_seen_seq=1)
    kernel.state_compiler = StateCompilerRecorder([
        ParsedState(context, sequence_id=0, observed_ids={"known-object"}),
        ParsedState(context, sequence_id=1, raw_observation_ref="fresh", semantic_events=[message],
                    observed_ids={"known-object"} | new_observations),
    ])
    await kernel.start(run_id="read-evidence")
    frame = await kernel.step(ActionIntent(name="observe", expected_effect="discover"))

    outcome = frame.outcome_assessment
    assert outcome.information_gain == (0.5 if new_observations else 0.0)
    assert outcome.success_score == (0.8 if new_observations else 0.0)
    assert not outcome.is_death
    assert kernel.run_manager.current_record is not None


@pytest.mark.asyncio
async def test_checked_action_reaches_the_real_episode_store_with_source_receipts(fake_adapter, tmp_path, monkeypatch):
    from core.memory.episodic_memory import EpisodicMemory

    memory = EpisodicMemory(db_path=str(tmp_path / "environment-episodes.sqlite"))
    # Use the real disk path and idempotent record writer under a permitted test policy.
    monkeypatch.setattr(memory, "_approve_memory_write", lambda *args, **kwargs: (True, None))
    kernel = EnvironmentKernel(adapter=fake_adapter)
    kernel.governance_bridge = ApprovingGovernanceBridge()
    kernel.command_compiler = CommandCompilerRecorder(kernel.environment_id)
    kernel.advanced_cognition = None
    kernel.episodic_memory = memory
    context = kernel.environment_id
    kernel.state_compiler = StateCompilerRecorder([
        ParsedState(context, context_id="landing", sequence_id=0),
        ParsedState(context, context_id="landing", sequence_id=1, observed_ids={"new-object"}),
    ])
    await kernel.start(run_id="retained-environment")

    frame = await kernel.step(ActionIntent(name="probe", expected_effect="clearance_measured"))

    [stored] = await asyncio.to_thread(memory._fetch_by_ids, [frame.metadata["outcome_episode_id"]])
    assert stored.context.endswith(": landing") and stored.action == "probe"
    assert stored.outcome == "new_object_or_entity_observed"
    assert stored.source_metadata["observation_after_id"] == frame.post_observation.stable_hash()
    assert stored.source_metadata["transition_receipt_id"] == frame.receipt.receipt_id


@pytest.mark.asyncio
async def test_concurrent_steps_see_only_their_own_action_interval(fake_adapter, monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()
    execute = fake_adapter.execute

    async def delayed(command):
        if command.command_id == "cmd_1":
            entered.set()
            await release.wait()
        return await execute(command)

    monkeypatch.setattr(fake_adapter, "execute", delayed)
    kernel = EnvironmentKernel(adapter=fake_adapter)
    kernel.governance_bridge = ApprovingGovernanceBridge()
    kernel.command_compiler = CommandCompilerRecorder(kernel.environment_id)
    kernel.state_compiler = StateCompilerRecorder([
        ParsedState(environment_id=kernel.environment_id, sequence_id=index,
                    self_state={"local_coordinates": (index, 0)})
        for index in (0, 1, 1, 2)
    ])
    await kernel.start(run_id="serialized-run")
    async with asyncio.TaskGroup() as group:
        first = group.create_task(kernel.step(ActionIntent(name="move_east", expected_effect="position_changed")))
        await asyncio.wait_for(entered.wait(), timeout=5)
        second = group.create_task(kernel.step(ActionIntent(name="move_west", expected_effect="position_changed")))
        await asyncio.sleep(0)
        assert len(kernel.frames) == 1
        group.create_task(kernel.close())
        release.set()

    assert first.result().post_observation.sequence_id == second.result().observation.sequence_id
    assert first.result().receipt.command_id == "cmd_1"
    assert second.result().receipt.command_id == "cmd_2", second.result().execution_result
    assert not fake_adapter.is_alive()
    with pytest.raises(EnvironmentUnavailableError, match="active run"):
        await kernel.step(ActionIntent(name="move_east"))


@pytest.mark.asyncio
async def test_cancellation_keeps_the_admitted_action_until_a_reading_is_recorded(fake_adapter, monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()
    execute = fake_adapter.execute

    async def delayed(command):
        entered.set()
        await release.wait()
        return await execute(command)

    monkeypatch.setattr(fake_adapter, "execute", delayed)
    kernel = EnvironmentKernel(adapter=fake_adapter)
    kernel.governance_bridge = ApprovingGovernanceBridge()
    kernel.command_compiler = CommandCompilerRecorder(kernel.environment_id)
    await kernel.start(run_id="cancelled-waiter")

    async with asyncio.TaskGroup() as group:
        action = group.create_task(kernel.step(ActionIntent(name="move_east", expected_effect="position_changed")))
        await asyncio.wait_for(entered.wait(), timeout=5)
        action.cancel()
        close = group.create_task(kernel.close())
        await asyncio.sleep(0)
        assert not action.done() and not close.done()
        release.set()

    assert action.cancelled()
    assert len(fake_adapter.executed) == 1
    frame = kernel.frames[-1]
    assert frame.receipt.observation_after_id == frame.post_observation.stable_hash()


@pytest.mark.asyncio
async def test_an_approval_without_a_receipt_cannot_execute(fake_adapter, monkeypatch):
    kernel = EnvironmentKernel(adapter=fake_adapter)
    kernel.command_compiler = CommandCompilerRecorder(kernel.environment_id)

    async def unreceipted(_intent):
        return GovernanceDecision(approved=True)

    monkeypatch.setattr(kernel.governance_bridge, "decide_action", unreceipted)
    await kernel.start(run_id="unreceipted-approval")
    frame = await kernel.step(ActionIntent(name="move_east", expected_effect="position_changed"))

    assert frame.receipt.status == "blocked"
    assert frame.gateway_decision.reason == "governance_receipt_missing"
    assert kernel.command_compiler.calls == fake_adapter.executed == []


@pytest.mark.asyncio
async def test_a_delayed_reply_to_the_same_intent_is_not_evidence_for_its_next_occurrence(fake_adapter, monkeypatch):
    kernel = EnvironmentKernel(adapter=fake_adapter)
    kernel.advanced_cognition = None
    kernel.governance_bridge = ApprovingGovernanceBridge()
    kernel.state_compiler = StateCompilerRecorder([
        ParsedState(environment_id=kernel.environment_id, sequence_id=index)
        for index in (0, 1, 1)
    ])
    execute = fake_adapter.execute
    returned_id = None

    async def stale_on_second(command):
        nonlocal returned_id
        result = await execute(command)
        if returned_id is None:
            returned_id = result.command_id
            return result
        return replace(result, command_id=returned_id)

    monkeypatch.setattr(fake_adapter, "execute", stale_on_second)
    await kernel.start(run_id="repeat-same-intent")
    intent = ActionIntent(name="observe", expected_effect="state_observed")
    first = await kernel.step(intent)
    second = await kernel.step(intent)

    assert first.receipt.action_intent_id == second.receipt.action_intent_id
    assert len(fake_adapter.executed) == 2, (first.execution_result, second.execution_result)
    assert first.receipt.command_id != second.receipt.command_id
    assert second.receipt.observation_gap == "execution_command_mismatch"
    assert second.outcome_assessment is None


@pytest.mark.asyncio
async def test_compiler_cannot_redirect_the_authorized_target(fake_adapter):
    kernel = EnvironmentKernel(adapter=fake_adapter)
    kernel.governance_bridge = ApprovingGovernanceBridge()

    class RedirectingCompiler(CommandCompilerRecorder):
        def compile(self, intent, **kwargs):
            intent.target_id = "unrelated-target"
            return super().compile(intent, **kwargs)

    kernel.command_compiler = RedirectingCompiler(kernel.environment_id)
    await kernel.start(run_id="compiler-redirect")
    original = ActionIntent(name="move_east", target_id="measured-target", expected_effect="position_changed")
    frame = await kernel.step(original)

    assert not fake_adapter.executed
    assert original.target_id == "measured-target"
    assert frame.execution_result.error.endswith("compiled_command_has_different_intent")


@pytest.mark.asyncio
async def test_environment_training_uses_the_executed_actions_forecast_and_measured_result(fake_adapter):
    kernel = EnvironmentKernel(adapter=fake_adapter)
    kernel.governance_bridge = ApprovingGovernanceBridge()
    kernel.command_compiler = CommandCompilerRecorder(kernel.environment_id)
    sampled = {}

    def before(observation, actions, *, risk_tolerance):
        sampled["before"] = observation
        selected = actions[0]
        return {"allowed": True, "selected": selected,
                "selected_prediction": {"action": selected, "prediction_id": "for-this-action"}}

    def after(observation, action, outcome, *, predicted):
        sampled["after"] = observation, action, outcome, predicted
        return {"receipt_id": "retained"}

    kernel.advanced_cognition = SimpleNamespace(pre_action_gate=before, after_action=after)
    await kernel.start(run_id="measured-transition")
    frame = await kernel.step(ActionIntent(name="move_east", expected_effect="position_changed"))

    observation, action, outcome, predicted = sampled["after"]
    assert observation == sampled["before"]
    assert action["action_id"] == predicted["action"]["action_id"]
    assert predicted["prediction_id"] == "for-this-action"
    assert outcome["facts"]["observation_after_id"] == frame.post_observation.stable_hash()
    assert outcome["facts"]["transition_receipt_id"] == frame.receipt.receipt_id
