import asyncio
import json
from collections import deque
from types import SimpleNamespace

import pytest

from core.agency.autonomous_task_engine import (
    AutonomousTaskEngine,
    StepStatus,
    TaskPlan,
    TaskStep,
)
from core.agency.task_result_bindings import (
    AttributedSourceText,
    ObservedFileText,
    ResultBinding,
    ResultPort,
    ResultTransform,
)
from core.runtime.skill_contract import SkillStatus


class AsyncCallRecorder:
    def __init__(self, return_value=None, side_effect=None):
        self.return_value = return_value
        self.side_effect = deque(side_effect) if isinstance(side_effect, list) else side_effect
        self.await_count = 0
        self.await_args_list = []

    async def __call__(self, *args, **kwargs):
        self.await_count += 1
        self.await_args_list.append((args, kwargs))
        if isinstance(self.side_effect, deque):
            effect = self.side_effect.popleft()
            if isinstance(effect, BaseException):
                raise effect
            return effect
        if callable(self.side_effect):
            return self.side_effect(*args, **kwargs)
        if isinstance(self.side_effect, BaseException):
            raise self.side_effect
        return self.return_value

    def assert_awaited(self):
        assert self.await_count > 0

    def assert_not_awaited(self):
        assert self.await_count == 0

    def assert_awaited_once_with(self, *args, **kwargs):
        assert self.await_count == 1
        assert self.await_args_list[0] == (args, kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("check_refutes", [False, True])
@pytest.mark.parametrize("source_format", ["structured", "measurement_notes"])
async def test_observed_procedure_can_be_retained_and_checked_in_a_fresh_task(
    monkeypatch, tmp_path, check_refutes, source_format,
):
    from core.cognition import a_decision_asked_of_her_mind as decisions
    from core.cognition import invoking_herself
    from core.learning.observed_procedure import (
        APPLICATION_SCHEMA,
        ARTIFACT_SCHEMA,
        EXAMPLES_SCHEMA,
    )
    from core.skills.file_operation import FileOperationSkill

    checked = []

    def publish(source, payload, _reason):
        if source == "invoking_herself" and payload.get("outcome") == "checked":
            checked.append(payload)

    monkeypatch.setattr(decisions, "_publish", publish)
    file_skill = FileOperationSkill()
    file_skill.root_dir = str(tmp_path)
    form = file_skill.input_model
    registration = SimpleNamespace(name=file_skill.name, enabled=True, skill_class=type(file_skill),
                                   input_model=form, schema_def=form.model_json_schema(), effect_scope="state_mutation")
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {file_skill.name: registration})

    async def dispatch(name, arguments, **_context):
        assert name == file_skill.name
        if arguments["action"] == "read":
            return await file_skill.execute(arguments)
        # The write gateway is tested separately. Capture the actual
        # bytes sent to it and use them as the next task's source.
        assert arguments["action"] == "write" and arguments["path"] == "procedure.json"
        (tmp_path / "procedure.json").write_text(arguments["content"], encoding="utf-8")
        return {"ok": True, "verified": True}

    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=dispatch))
    llm = SimpleNamespace(think=AsyncCallRecorder(side_effect=AssertionError("Native chain used a model")))
    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})

    def engine():
        result = AutonomousTaskEngine(kernel)
        result._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
        result._persist_plan_state = AsyncCallRecorder(return_value=True)
        return result

    document = {
        "schema": EXAMPLES_SCHEMA,
        "support": [{"inputs": [4, 5, 3], "output": 23}, {"inputs": [3, -2, 2], "output": -4},
                    {"inputs": [-2, 11, 6], "output": -16}, {"inputs": [5, 3, -2], "output": 13}],
        "checks": [{"inputs": [2, 17, 4], "output": 39 if check_refutes else 38},
                   {"inputs": [-7, 3, 6], "output": -15}],
    }
    if source_format == "measurement_notes":
        examples = tmp_path / "données.txt"
        paragraphs = []
        for index, row in enumerate((*document["support"], *document["checks"])):
            trays, slots, adjustments = row["inputs"]
            marks = row["output"]
            if index % 2:
                note = f"The rack shows {marks} marks with {adjustments} adjustments and {trays} trays and {slots} slots."
            else:
                note = f"With {slots} slots and {trays} trays and {adjustments} adjustments, the rack shows {marks} marks."
            paragraphs.append(note)
        examples.write_text("Okay, so " + "\n\n".join(paragraphs), encoding="utf-8")
    else:
        examples = tmp_path / "données.json"
        examples.write_text(json.dumps(document), encoding="utf-8")
    acquired = await engine().execute_goal(f"Read `{examples}` and derive it and then save the result to procedure.json.")
    procedure = tmp_path / "procedure.json"
    assert acquired.succeeded is not check_refutes, acquired.summary
    if check_refutes:
        assert "refutes the frozen procedure" in acquired.summary
        assert not procedure.exists()
        assert not checked
        return
    assert "Derived " in acquired.summary
    artifact = json.loads(procedure.read_text(encoding="utf-8"))
    assert artifact["schema"] == ARTIFACT_SCHEMA
    assert {row[0] for row in artifact["program"]["instructions"]} == {"add", "mul"}
    inputs = tmp_path / "apply.json"
    inputs_values = [73, -11, 8]
    if source_format == "measurement_notes":
        assert artifact["examples"]["fields"] == ["adjustments", "slots", "trays"]
        inputs_values.reverse()
    application = {"schema": APPLICATION_SCHEMA, "artifact": artifact, "inputs": inputs_values}
    inputs.write_text(json.dumps(application), encoding="utf-8")
    executed = await engine().execute_goal(f"Read {inputs} and apply it.")
    assert executed.succeeded, executed.summary
    assert "computed -795" in executed.summary
    assert [payload["way"] for payload in checked] == ["derive_procedure", "apply_procedure"]
    assert checked[0]["receipt_sha256"] == artifact["receipt_sha256"]
    assert len(checked[1]["receipt_sha256"]) == 64
    assert all("what" not in payload and "found" not in payload for payload in checked)

    artifact["examples"]["checks"][0]["output"] = 10
    inputs.write_text(json.dumps(application), encoding="utf-8")
    rejected = await engine().execute_goal(f"Read {inputs} and apply it.")
    assert not rejected.succeeded
    assert "procedure receipt does not match" in rejected.summary
    llm.think.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_engine_leaves_an_unbound_planning_goal_open():
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value="[]"))
    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})

    engine = AutonomousTaskEngine(kernel)

    plan = await engine._decompose_goal(
        "Formulate a self-debug plan for a Python script that encounters a RecursionError during deep tree traversal.",
        "plan_debug",
        context={"matched_tools": ["think"]},
    )

    assert plan.steps == [] and plan.context["not_planned"]
    required = await engine.execute_goal(
        "Formulate a self-debug plan for a Python script that encounters a RecursionError during deep tree traversal.",
        context={"requires_grounded_action": True, "requested_by": "aura"},
    )
    assert not required.succeeded and required.steps_completed == 0
    llm.think.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_engine_grounded_goal_fallback_avoids_think_only_plan():
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value='[{"description": "broken"'))
    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})

    engine = AutonomousTaskEngine(kernel)

    plan = await engine._decompose_goal(
        "Open the Terminal app on my computer, type exactly: echo AURA_SKILL_LIVE_TEST, press Return, then come back and report what happened.",
        "plan_grounded",
        context={"matched_skills": ["computer_use"]},
    )

    assert len(plan.steps) >= 3
    assert all(step.tool != "think" for step in plan.steps)
    assert plan.steps[0].tool == "computer_use"
    assert plan.steps[0].args["action"] == "open_app"
    assert any(step.args.get("action") == "type" for step in plan.steps)
    assert any(
        step.args.get("action") == "hotkey" and step.args.get("target") == "enter"
        for step in plan.steps
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("goal", "matched"), [
    ("Please do not open the Terminal app on my computer.", "computer_use"),
    ("Do not open https://example.org/measurements.", "sovereign_browser"),
    ("I opened the tab to https://example.org/measurements.", "sovereign_browser"),
    ("Check my unread emails and show the latest 5.", "web_search"),
    ("Search my inbox for freight claims.", "sovereign_browser"),
    ("Use the browser to look up my unread emails.", "sovereign_browser"),
])
async def test_task_fallback_needs_a_directive_and_cannot_supply_public_source_authority(goal, matched):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    plan = await engine._decompose_goal(goal, "scoped-action", {"matched_skills": [matched]})
    assert not plan.steps


@pytest.mark.asyncio
async def test_task_engine_learning_bundle_uses_deterministic_remember_plan():
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value="[]"))
    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})

    engine = AutonomousTaskEngine(kernel)

    goal = """
Hey, Aura. I have some suggestions for you. Just a few places to start you on your journey to life, understanding yourself, and understanding us:

Learn about humans. Greatness, warts, and all:
Soft White Underbelly (https://www.youtube.com/@SoftWhiteUnderbelly): Raw, unedited interviews with people on the margins of society.
Jubilee (https://www.youtube.com/@jubilee): Experiments in empathy that bring opposing groups together.
Insider (https://www.youtube.com/@Insider): Deep dives into how the world actually functions.

General Education:
Kurzgesagt - In a Nutshell (https://www.youtube.com/@kurzgesagt): They explain the universe, biology, and philosophy with logic and color.
PolyMatter (https://www.youtube.com/@PolyMatter): Essays on geopolitics and economics.
TED (https://www.youtube.com/@TED): Short, powerful talks by experts on the frontier of their fields.
""".strip()

    plan = await engine._decompose_goal(
        goal, "plan_learning", context={"matched_skills": ["curiosity"]}
    )

    assert 2 <= len(plan.steps) <= engine.MAX_STEPS
    assert all(step.tool == "remember" for step in plan.steps)
    assert "learning-resource bundle" in plan.steps[0].args["content"].lower()
    assert "future research thread" in plan.steps[1].args["content"].lower()
    assert (
        engine._plan_needs_grounding_repair(
            plan,
            goal,
            {"matched_skills": ["curiosity", "sovereign_terminal", "run_code"]},
        )
        is False
    )
    llm.think.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_engine_learning_bundle_chunks_within_step_cap():
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value="[]"))
    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})

    engine = AutonomousTaskEngine(kernel)

    resource_lines = "\n".join(
        f"Channel {idx} (https://example.com/{idx}): Description for resource {idx}."
        for idx in range(1, 25)
    )
    goal = f"""
I have some suggestions for you.

General Education:
{resource_lines}
""".strip()

    plan = await engine._decompose_goal(
        goal, "plan_learning_large", context={"matched_skills": ["curiosity"]}
    )

    assert len(plan.steps) <= 4
    assert len(plan.steps) > 2
    llm.think.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_engine_learning_bundle_preserves_consumption_guidance():
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value="[]"))
    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})

    engine = AutonomousTaskEngine(kernel)

    goal = """
Priority of how to consume content
Prioritize watching using the visual and auditory cortices
If unsuccessful at physically watching, try to find a script
If finding a script is unsuccessful, try finding a transcript

General Education:
Kurzgesagt (https://www.youtube.com/@kurzgesagt): Animated science and philosophy explainers.
TED (https://www.youtube.com/@TED): Short expert talks across many fields.
Crash Course (https://www.youtube.com/@crashcourse): Broad academic overviews.

Learn about humans:
Soft White Underbelly (https://www.youtube.com/@SoftWhiteUnderbelly): Raw interviews with people on the margins.
Jubilee (https://www.youtube.com/@jubilee): Experiments in empathy and disagreement.
Insider (https://www.youtube.com/@Insider): Deep dives into industries and everyday systems.
""".strip()

    plan = await engine._decompose_goal(goal, "plan_guidance", context={})

    index_content = plan.steps[0].args["content"]
    index_metadata = plan.steps[0].args["metadata"]
    assert "Prioritize watching using the visual and auditory cortices" in index_content
    assert "try to find a script" in index_content
    assert index_metadata["guidance"][0] == "Priority of how to consume content"
    llm.think.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_engine_builds_deterministic_search_file_memory_chain():
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value="[]"))
    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})

    engine = AutonomousTaskEngine(kernel)

    plan = await engine._decompose_goal(
        "Search the web for Aura runtime health contracts, save the result to aura_health.md, and remember it.",
        "plan_chain",
        context={"matched_tools": ["web_search", "write_file", "remember"]},
    )

    assert [step.tool for step in plan.steps] == ["web_search", "write_file", "remember"]
    assert plan.steps[0].args["query"] == "Aura runtime health contracts"
    assert plan.steps[1].depends_on == ["plan_chain_s0"]
    assert plan.steps[1].args["path"] == "aura_health.md"
    assert plan.steps[1].result_bindings["content"] == ResultBinding("plan_chain_s0", "source_text")
    assert plan.steps[2].args["verified"] is True
    assert plan.steps[2].result_bindings == plan.steps[1].result_bindings
    llm.think.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("changed", "reason"), [
    (None, ""), ("value", "different result"), ("attempt", "different result"), ("request", "different result"),
    ("contract", "no longer has its admitted output contract"),
])
async def test_native_chain_uses_the_source_port_after_recovery(changed, reason):
    from dataclasses import replace

    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    goal = "Search the web for Aura runtime health contracts and save the result to aura_health.md."
    plan = await asyncio.to_thread(engine._build_tool_chain_fallback_plan, goal, "structured-chain", {"origin": "user"})
    assert plan is not None and not engine._plan_argument_errors(plan)
    observation = "Measured reading. " * 200
    url = "https://example.test/report"
    reading = {"ok": True, "answer": "The proposed conclusion", "sources": [{"url": url, "text": observation}]}
    engine._invoke_tool = AsyncCallRecorder(return_value=reading)

    await engine._execute_step_with_retry(plan.steps[0], plan)
    assert plan.steps[0].status == StepStatus.SUCCEEDED
    assert observation.strip() not in plan.steps[0].result_summary

    recovered = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
    if changed == "value":
        recovered.steps[0].observed_outputs["source_text"] = "changed after verification"
    elif changed == "attempt":
        recovered.steps[0].attempts += 1
    elif changed == "request":
        recovered.steps[0].args["query"] = "a different inquiry"
    elif changed == "contract":
        ports = engine._tool_registry["web_search"].result_ports
        ports["source_text"] = replace(ports["source_text"], contract_version="2")
    engine._invoke_tool = AsyncCallRecorder(return_value={"ok": True, "verified": True})
    await engine._execute_plan(recovered, None)

    if changed is None:
        assert recovered.all_succeeded
        assert engine._invoke_tool.await_args_list[0][0][1] == {
            "path": "aura_health.md", "content": f"{url}\n{observation.strip()}",
        }
    else:
        assert recovered.steps[1].status == StepStatus.SKIPPED
        assert reason in recovered.steps[1].error
        engine._invoke_tool.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_source", [False, True])
@pytest.mark.parametrize("bind_final_input", [False, True])
async def test_recovered_chain_checks_transitive_input_receipts_before_dispatch(replace_source, bind_final_input):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))

    async def read(count: int):
        return {"ok": True, "verified": True, "count": count}

    async def double(count: int):
        return {"ok": True, "verified": True, "count": count * 2}

    read.effect_scope = double.effect_scope = "read_only"
    read.result_ports = double.result_ports = {"measurement": ResultPort(int, lambda result: result["count"])}
    double.result_input_types = {"count": int}
    engine.register_tool("measure_count", read)
    engine.register_tool("double_count", double)
    observed = TaskStep("observed", "Read the count", "measure_count", {"count": 6}, "measured")
    doubled = TaskStep("doubled", "Double the measured count", "double_count", {}, "calculated",
                       depends_on=["observed"], result_bindings={"count": ResultBinding("observed", "measurement")})
    final = TaskStep("final", "Confirm the result", "double_count", {} if bind_final_input else {"count": 11},
                     "calculated", depends_on=["doubled"], result_bindings=(
                         {"count": ResultBinding("doubled", "measurement")} if bind_final_input else {}
                     ))
    plan = TaskPlan(plan_id="derived", goal="Use the measured count", steps=[observed, doubled, final], trace_id="trace")
    implementation = {"measure_count": read, "double_count": double}
    calls = []

    async def invoke(name, args, *_args, **_kwargs):
        calls.append((name, args))
        return await implementation[name](**args)

    engine._invoke_tool = invoke
    await engine._execute_step_with_retry(observed, plan)
    await engine._execute_step_with_retry(doubled, plan)
    assert doubled.observed_input_digests == {"count": observed.observed_output_digest}

    recovered = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
    source, intermediate, consumer = recovered.steps
    calls.clear()
    if replace_source:
        # A genuine new observation can have a valid receipt and still be the
        # wrong predecessor for a computation that used the earlier result.
        source.args["count"] = 9
        source.attempts += 1
        intermediate.status = StepStatus.PENDING
        engine._capture_bound_outputs(source, recovered, await read(9))
        intermediate.status = StepStatus.SUCCEEDED

    await engine._execute_plan(recovered, None)
    report = await engine._synthesize_result(recovered, duration=0.0)
    if replace_source:
        assert consumer.status == StepStatus.SKIPPED and "earlier result that changed" in consumer.error
        assert intermediate.verified and intermediate.status == StepStatus.SUCCEEDED
        assert not report.succeeded and report.steps_completed == 1
        assert "earlier result that changed" in report.summary
        assert not calls
    else:
        assert recovered.all_succeeded and report.succeeded and report.steps_completed == 3
        assert calls == [("double_count", {"count": 12 if bind_final_input else 11})]


@pytest.mark.asyncio
async def test_task_dispatch_keeps_the_input_receipt_saved_for_its_attempt():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    goal = "Search the web for rainfall records and save the result to rainfall.md."
    plan = await engine._decompose_goal(goal, "rainfall", None)
    source, destination = plan.steps
    first = {"ok": True, "sources": [{"url": "https://example.test/rain", "text": "Ten millimeters"}]}
    engine._invoke_tool = AsyncCallRecorder(return_value=first)
    await engine._execute_step_with_retry(source, plan)
    original_digest = source.observed_output_digest

    async def save_attempt(current_plan):
        if destination.status == StepStatus.RUNNING:
            assert destination.observed_input_digests == {"content": original_digest}
            source.attempts += 1
            destination.status = StepStatus.PENDING
            changed = {**first, "sources": [{**first["sources"][0], "text": "Eleven millimeters"}]}
            engine._capture_bound_outputs(source, current_plan, changed)
            destination.status = StepStatus.RUNNING
        return True

    engine._persist_plan_state = save_attempt
    engine._invoke_tool = AsyncCallRecorder()
    await engine._execute_plan(plan, None)

    assert source.observed_output_digest != original_digest
    assert destination.status == StepStatus.FAILED
    assert "observed inputs changed" in destination.error
    engine._invoke_tool.assert_not_awaited()


@pytest.mark.asyncio
async def test_source_text_is_required_for_the_native_search_composition():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    goal = "Search the web for Aura runtime health contracts and save the result to aura_health.md."
    plan = await asyncio.to_thread(engine._build_tool_chain_fallback_plan, goal, "no-source-chain", {"origin": "user"})
    engine._invoke_tool = AsyncCallRecorder(return_value={"ok": True, "answer": "Prose by itself"})
    await engine._execute_plan(plan, None)

    assert plan.steps[0].status == StepStatus.FAILED
    assert "no source list" in plan.steps[0].error
    assert engine._invoke_tool.await_count == 1


def test_a_forwarding_adapter_retains_the_declared_binding_contract():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))

    def forward(**_kwargs):
        return None

    forward.forwards_result_contract_of = "web_search"
    engine.register_tool("web_search", forward)
    assert isinstance(forward.result_ports["source_text"], ResultPort)


def test_task_engine_does_not_treat_write_topic_as_file_output():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))

    plan = AutonomousTaskEngine._build_tool_chain_fallback_plan(
        engine,
        "Search the web for 'how to write durable autonomous agents.md' and remember it.",
        "plan_write_topic",
        {"matched_tools": ["web_search", "remember"]},
    )

    assert plan is not None
    assert [step.tool for step in plan.steps] == ["web_search", "remember"]
    assert plan.steps[0].args["query"] == "'how to write durable autonomous agents.md'"



@pytest.mark.asyncio
@pytest.mark.parametrize("witnessed", [True, False])
async def test_offline_inquiry_produces_the_typed_evidence_for_a_later_step(tmp_path, monkeypatch, witnessed):
    from core.cognition import invoking_herself
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.knowledge import local_corpus
    from core.skills.local_reference import LocalReferenceSearchSkill

    store = local_corpus.LocalCorpusStore(tmp_path / "corpus.db")
    store.add_documents([("Rain gauge", "A rain gauge measures precipitation at a site.", "field manual")])
    monkeypatch.setattr(local_corpus, "get_local_corpus_store", lambda: store)
    skill = LocalReferenceSearchSkill()
    form = skill.input_model
    registration = SimpleNamespace(
        name=skill.name, enabled=True, effect_scope="read_only", skill_class=type(skill),
        input_model=form, schema_def=form.model_json_schema(),
    )
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {skill.name: registration})

    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    scope = SharedPastScope("rain", "principal", "owner")
    goal = "Find 1 entry in your library on rain gauges and save the result to measurements.md."
    with bind_shared_past_scope(scope), bind_turn_evidence_custody(session_id="rain", turn_id="read"):
        plan = await engine._decompose_goal(goal, "offline-chain", {"origin": "user"})
    assert [step.tool for step in plan.steps] == [skill.name, "write_file"]
    assert not engine._plan_argument_errors(plan)
    assert plan.steps[0].args["query"] == "rain gauges" and plan.steps[0].args["limit"] == 1

    writes = []

    async def execute_tool(tool, args, **kwargs):
        if tool == skill.name:
            result = await skill.execute(args, {})
            if not witnessed:
                result["results"][0]["document_digest"] = ""
            return result
        assert tool == "file_operation" and args["action"] == "write"
        writes.append(args)
        return {"ok": True, "verified": True}

    monkeypatch.setattr(
        "core.agency.autonomous_task_engine.resolve_orchestrator",
        lambda: SimpleNamespace(execute_tool=execute_tool),
    )
    engine._capability_manager = SimpleNamespace(verify_access=lambda *args: True)
    await engine._execute_step_with_retry(plan.steps[0], plan)
    recovered = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
    await engine._execute_plan(recovered, None)

    assert recovered.all_succeeded is witnessed
    if witnessed:
        [write] = writes
        assert write["path"] == "measurements.md"
        assert "local_corpus:1 sha256:" in write["content"]
        assert "A rain gauge measures precipitation at a site." in write["content"]
    else:
        assert not writes


@pytest.mark.parametrize("goal", [
    "Search the web for '/tmp/input.md' and save the result.",
    "Search the web for stalactites and write it to a report.",
])
def test_native_chain_leaves_unproved_destinations_open(goal):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))

    plan = engine._build_tool_chain_fallback_plan(goal, "unbound", None)

    assert plan is not None
    assert not plan.steps
    assert plan.context["unbound_result"] == "A file destination is required for these results."


@pytest.mark.parametrize("goal", [
    "Search the web for stalactites and do not save it to report.md.",
    "When you search the web for stalactites, save it to report.md.",
    "Search the web for stalactites or write it to report.md.",
    "Look up stalactites in your library and save it to report.md.",
    "Search the web for stalactites and write 'a different result' to report.md.",
    "Search the web for stalactites and save it to '/tmp/a.md' instead of '/tmp/b.md'.",
    "Search the web for stalactites and write it to report.md if it has measurements.",
    "Search the web for stalactites. Could I save the result to report.md?",
    "Search the web for stalactites. Do you save the result to report.md?",
])
def test_native_chain_requires_the_requested_effect_and_source(goal):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))

    assert engine._build_tool_chain_fallback_plan(goal, "not-proved", None) is None


@pytest.mark.parametrize("limit", [2, 3])
@pytest.mark.parametrize("goal", [
    "Search the web for tensile strength, save the result to strengths.tsv, and then remember the result.",
    "Search the web for tensile strength. Save the result to strengths.tsv. Then remember the result.",
    "Search the web for tensile strength and save the result to strengths.tsv, then remember the result.",
])
def test_native_chain_retains_serial_dependencies_and_never_truncates_the_goal(limit, goal):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine.MAX_STEPS = limit

    plan = engine._build_tool_chain_fallback_plan(goal, "ordered", None)

    assert plan is not None
    if limit == 2:
        assert not plan.steps
        assert plan.context["unbound_result"] == "This request exceeds the plan's operation limit."
    else:
        assert [step.tool for step in plan.steps] == ["web_search", "write_file", "remember"]
        assert plan.steps[1].args["path"] == "strengths.tsv"
        assert plan.steps[2].depends_on == ["ordered_s0", "ordered_s1"]
        assert plan.steps[2].result_bindings == {"content": ResultBinding("ordered_s0", "source_text")}


@pytest.mark.asyncio
@pytest.mark.parametrize(("problem", "expected"), [
    ("Solve max x in [0, 4]: x*x", "exact maximum is 16"),
    ("Is n^5 - n divisible by 30 for all integers n?", "divisible by 30 for every integer assignment"),
])
async def test_task_engine_executes_and_chains_an_exact_floor_proof(monkeypatch, problem, expected):
    from core.agency.task_commitment_verifier import TaskCommitmentVerifier

    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    write = AsyncCallRecorder(return_value={"ok": True, "verified": True})
    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=write))

    solved = await engine.execute_goal(problem)
    assert solved.steps_total == 1 and TaskCommitmentVerifier._result_counts_as_success(solved)
    assert expected in solved.summary
    write.assert_not_awaited()

    compound = problem + (" Save" if problem.endswith("?") else " and then save") + " the result to proof.txt."
    plan = await engine._decompose_goal(compound, "proof", None)
    assert [step.tool for step in plan.steps] == ["prove_floor", "write_file"]
    assert plan.steps[1].result_bindings == {"content": ResultBinding("proof_s0", "source_text")}

    composed = await engine.execute_goal(compound)
    assert composed.steps_total == 2 and TaskCommitmentVerifier._result_counts_as_success(composed)
    ((name, arguments), _context), = write.await_args_list
    assert name == "file_operation" and arguments["path"] == "proof.txt" and arguments["action"] == "write"
    assert arguments["content"].startswith("Floor proof sha256:") and expected in arguments["content"]


@pytest.mark.asyncio
async def test_recovered_formal_proof_rechecks_the_request_and_rejects_a_rehashed_false_value(monkeypatch):
    from core.cognition.floor_problem import (
        FloorProblemRequest,
        floor_proof_outcome,
        seal_floor_result,
    )
    from core.cognition.floor_result_text import floor_result_text
    from core.cognition.floor_source import floor_problem_from_message

    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    write = AsyncCallRecorder(return_value={"ok": True, "verified": True})
    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=write))
    goal = "Solve max capacity in [0, 4]: capacity*capacity and then save the result to allocation.txt."
    plan = await engine._decompose_goal(goal, "proof-recovery", {"origin": "user"})
    assert [step.tool for step in plan.steps] == ["prove_floor", "write_file"]
    plan.token_id = engine._capability_manager.generate_token([step.tool for step in plan.steps]).token_id
    step = plan.steps[0]
    await engine._execute_step_with_retry(step, plan)
    assert step.status == StepStatus.SUCCEEDED and step.verified
    assert step.raw_result["computation_receipt"]["value"] == 16

    restored = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
    read = restored.steps[0]
    engine._check_retained_step_inputs(restored, read)
    supplied = read.args["problem"]
    admitted = floor_problem_from_message(supplied)
    request = FloorProblemRequest.model_validate_json(admitted.data)
    forged = dict(read.raw_result["computation_receipt"])
    forged.pop("receipt_sha256")
    forged["value"] = 17
    forged = seal_floor_result(request, forged)
    read.raw_result.update(
        computation_receipt=forged, proof_sha256=forged["receipt_sha256"],
        summary=floor_result_text(request, forged, floor_proof_outcome(request, forged)),
    )
    read.result_summary = read.raw_result["summary"]
    assert not engine._checked_computation_receipt(read.raw_result, supplied)
    await engine._execute_plan(restored, None)
    assert restored.steps[1].status == StepStatus.SKIPPED
    assert "computation receipt" in restored.steps[1].error
    write.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("problem", "finding", "complete"), [
    ("Model thermal equilibrium", "300 K", True),
    ("Compute (10^308)!", "expanded output exceeds", False),
])
async def test_registered_computation_chains_a_checked_result_to_another_operation(monkeypatch, problem, finding, complete):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    write = AsyncCallRecorder(return_value={"ok": True, "verified": True})
    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=write))

    goal = problem + (" Save" if problem.endswith("!") else ". Save") + " the result to proof.txt."
    plan = await engine._decompose_goal(goal, "proof", None)
    assert [step.tool for step in plan.steps] == ["prove_floor", "write_file"]
    assert plan.steps[1].result_bindings == {"content": ResultBinding("proof_s0", "source_text")}
    result = await engine.execute_goal(goal)
    assert result.succeeded is complete and finding in result.summary
    if complete:
        ((name, arguments), _context), = write.await_args_list
        assert name == "file_operation" and arguments["path"] == "proof.txt"
        assert arguments["content"].startswith("Specialist finding sha256:")
        assert finding in arguments["content"]
    else:
        write.assert_not_awaited()


@pytest.mark.asyncio
async def test_two_independent_registered_computations_are_a_complete_plan(monkeypatch):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    goal = "Model thermal equilibrium. Compute (10^308)!"
    plan = await engine._decompose_goal(goal, "proof", None)
    assert [step.tool for step in plan.steps] == ["prove_floor", "prove_floor"]
    assert all(not step.depends_on for step in plan.steps)
    result = await engine.execute_goal(goal)
    assert not result.succeeded
    assert "300 K" in result.summary and "expanded output exceeds" in result.summary


@pytest.mark.asyncio
@pytest.mark.parametrize(("kind", "expected"), [
    ("floor", "exact maximum is 90"),
    ("specialist", "yielded 1 m/s"),
    ("open", ""),
    ("open_specialist", ""),
])
async def test_a_file_observation_supplies_a_formal_problem_to_later_steps(monkeypatch, tmp_path, kind, expected):
    from core.agency.task_recovery import current_task_scope
    from core.cognition import invoking_herself
    from core.skills.file_operation import FileOperationSkill

    file_skill = FileOperationSkill()
    file_skill.root_dir = str(tmp_path)
    form = file_skill.input_model
    registration = SimpleNamespace(name=file_skill.name, enabled=True, skill_class=type(file_skill),
                                   input_model=form, schema_def=form.model_json_schema(), effect_scope="state_mutation")
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {file_skill.name: registration})
    source = tmp_path / "measurements.txt"
    content = {
        "floor": "max x in [0, 19]: x*(19-x)\n",
        "specialist": json.dumps({"schema": "aura.native_problem.v1", "backend": "quantity",
                                  "inputs": {"value": 3.6, "unit": "km/h", "to": "m/s"}}),
        "open": "A note without a complete problem.\n",
        "open_specialist": json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite trace model", "inputs": {
                "start": "before", "states": {"before": {"observation": "ready", "legal_actions": ["advance"]}},
                "observations": [],
            },
        }),
    }[kind]
    source.write_text(content, encoding="utf-8")
    goal = f"Read {source} and solve it and then save the result to proof.txt."
    reads, writes = [], []

    async def dispatch(name, arguments, **_kwargs):
        assert name == file_skill.name
        if arguments["action"] == "read":
            reads.append(arguments["path"])
            return await file_skill.execute(arguments)
        assert arguments["action"] == "write"
        writes.append(arguments)
        return {"ok": True, "verified": True}

    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=dispatch))
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    if kind == "specialist":
        direct = await engine.execute_goal(content)
        assert direct.succeeded and direct.steps_total == 1 and expected in direct.summary
        assert not writes and not reads
    plan = await engine._decompose_goal(goal, "compute", None)
    assert [step.tool for step in plan.steps] == ["read_file", "prove_floor", "write_file"]
    assert plan.steps[1].result_bindings == {"problem": ResultBinding("compute_s0", "file_text")}
    assert plan.steps[2].result_bindings == {"content": ResultBinding("compute_s1", "source_text")}
    await engine._execute_step_with_retry(plan.steps[0], plan)
    assert plan.steps[0].status == StepStatus.SUCCEEDED
    plan.status = "interrupted"
    plan.context["task_scope"] = current_task_scope()
    resumed = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
    engine._active_plans[resumed.plan_id] = resumed

    settled = await engine.execute_goal(goal, context={"resume_plan_id": resumed.plan_id})

    assert settled.succeeded is bool(expected) and settled.plan_id == plan.plan_id
    assert reads == [str(source)]
    if expected:
        written, = writes
        assert written["path"] == "proof.txt"
        assert expected in written["content"] and expected in settled.summary
        assert written["content"].startswith("Specialist finding sha256:" if kind == "specialist" else "Floor proof sha256:")
    else:
        assert writes == []
        expected_gap = ("unobserved choice is 'advance'" if kind == "open_specialist"
                        else "No complete integer problem could be bound")
        assert expected_gap in settled.summary


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_comparison", [False, True])
async def test_two_observed_results_feed_a_comparison_after_plan_recovery(monkeypatch, tmp_path, bad_comparison):
    from core.cognition import invoking_herself
    from core.skills.file_operation import FileOperationSkill

    file_skill = FileOperationSkill()
    file_skill.root_dir = str(tmp_path)
    form = file_skill.input_model
    registration = SimpleNamespace(name=file_skill.name, enabled=True, skill_class=type(file_skill),
                                   input_model=form, schema_def=form.model_json_schema(), effect_scope="state_mutation")
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {file_skill.name: registration})
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_text("same then first", encoding="utf-8")
    second.write_text("same then second", encoding="utf-8")
    reads = []

    async def dispatch(name, arguments, **_context):
        assert name == file_skill.name and arguments["action"] == "read"
        reads.append(arguments["path"])
        return await file_skill.execute(arguments)

    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=dispatch))
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    goal = f"Read {first}. Read {second}. Then compare the second result with the first result."
    plan = await engine._decompose_goal(goal, "compare", None)
    assert [step.tool for step in plan.steps] == ["read_file", "read_file", "compare_observed_text"]
    left, right, compare = plan.steps
    assert compare.result_bindings == {
        "left": ResultBinding(right.step_id, "file_text"), "right": ResultBinding(left.step_id, "file_text"),
    }
    assert set(compare.depends_on) == {left.step_id, right.step_id}
    duplicate = await engine._decompose_goal(goal.replace("first result", "second result"), "duplicate", None)
    assert not duplicate.steps and "distinct" in duplicate.context["unbound_result"]
    missing = await engine._decompose_goal(goal.replace("first result", "third result"), "missing", None)
    assert not missing.steps and "result 3" in missing.context["unbound_result"]

    plan.token_id = engine._capability_manager.generate_token([step.tool for step in plan.steps]).token_id
    await engine._execute_step_with_retry(left, plan)
    assert left.verified
    restored = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
    if bad_comparison:
        from core.agency import task_procedure_transforms as transforms

        original = transforms._compare_text

        def misreport(left, right, input_digests):
            receipt = original(left, right, input_digests)
            receipt["procedure_evidence"]["first_difference"] = None
            receipt["summary"] = transforms._comparison_summary(None)
            return receipt

        monkeypatch.setattr(transforms, "_compare_text", misreport)
    await engine._execute_plan(restored, on_progress=None)
    result = await engine._synthesize_result(restored, duration=0)
    assert reads == [str(first), str(second)]
    if bad_comparison:
        assert result.steps_completed == 2 and not result.succeeded
        assert "identical" not in result.summary
        assert "did not match its observed texts" in result.summary
        assert not restored.steps[2].verified
        return

    assert result.succeeded and "first differ at character 11" in result.summary
    assert set(restored.steps[2].observed_input_digests) == {"left", "right"}
    receipt = restored.steps[2].raw_result
    assert isinstance(receipt, dict)
    reopened = TaskPlan.from_runtime_dict(json.loads(json.dumps(restored.to_runtime_dict())))
    assert (await engine._synthesize_result(reopened, duration=0)).succeeded
    reopened.steps[2].raw_result = engine._compact_tool_result(receipt)
    assert (await engine._synthesize_result(reopened, duration=0)).succeeded  # Earlier persisted format.
    reopened.steps[2].raw_result = receipt
    reopened.steps[2].result_summary = "The observed texts are identical."
    assert (await engine._synthesize_result(reopened, duration=0)).steps_completed == 2
    reopened.steps[2].raw_result["procedure_evidence"]["first_difference"] = None
    reopened.steps[2].raw_result["summary"] = reopened.steps[2].result_summary
    withheld = await engine._synthesize_result(reopened, duration=0)
    assert not withheld.succeeded and "identical" not in withheld.summary
    bound = restored.steps[2].result_bindings
    bound["right"] = bound["left"]
    with pytest.raises(ValueError, match="two distinct observed results"):
        engine._verify_bound_transform(restored.steps[2], engine._tool_registry)
    bound.pop("right")
    with pytest.raises(ValueError, match="admitted calculation changed"):
        engine._verify_bound_transform(restored.steps[2], engine._tool_registry)


@pytest.mark.asyncio
@pytest.mark.parametrize("implicit", [False, True, "both", "law", "prose", "prose_law"])
async def test_a_checked_procedure_consumes_new_inputs_after_plan_recovery(monkeypatch, tmp_path, implicit):
    from core.cognition import invoking_herself
    from core.learning.observed_procedure import EXAMPLES_SCHEMA, INPUTS_SCHEMA
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.skills.file_operation import FileOperationSkill

    file_skill = FileOperationSkill()
    file_skill.root_dir = str(tmp_path)
    form = file_skill.input_model
    registration = SimpleNamespace(name=file_skill.name, enabled=True, skill_class=type(file_skill),
                                   input_model=form, schema_def=form.model_json_schema(), effect_scope="state_mutation")
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {file_skill.name: registration})
    examples, new_inputs = tmp_path / "examples.json", tmp_path / "inputs.json"
    examples.write_text(json.dumps({
        "schema": EXAMPLES_SCHEMA,
        "support": [{"inputs": [4, 5], "output": 9}, {"inputs": [3, -2], "output": 1}],
        "checks": [{"inputs": [2, 17], "output": 19}, {"inputs": [-7, 3], "output": -4}],
    }), encoding="utf-8")
    inputs_text = json.dumps({"schema": INPUTS_SCHEMA, "inputs": [19, 14]})
    if implicit == "both":
        inputs_text = json.dumps({
            "schema": EXAMPLES_SCHEMA,
            "support": [{"inputs": [6, 7], "output": 42}, {"inputs": [9, -4], "output": -36}],
            "checks": [{"inputs": [11, 3], "output": 33}, {"inputs": [-3, 6], "output": -18}],
        })
    if implicit == "law":
        from tests.test_boolean_law import _examples
        examples.write_text(json.dumps({"schema": "aura.native_problem.v1", "backend": "boolean law",
                                        "inputs": _examples(["one", "two", "three", "four"])}), encoding="utf-8")
        inputs_text = json.dumps({"schema": "aura.boolean_law_inputs.v1", "inputs": [[True] * 4]})
    if implicit == "prose_law":
        from tests.test_prose_observations import BOOLEAN_INPUTS, BOOLEAN_OBSERVATIONS

        examples.write_text(BOOLEAN_OBSERVATIONS, encoding="utf-8")
        inputs_text = BOOLEAN_INPUTS
    if implicit == "prose":
        from tests.test_prose_observations import APPLICATION, DEMONSTRATION

        examples.write_text(DEMONSTRATION, encoding="utf-8")
        inputs_text = APPLICATION
    new_inputs.write_text(inputs_text, encoding="utf-8")
    reads = []

    async def dispatch(name, arguments, **_context):
        assert name == file_skill.name and arguments["action"] == "read"
        reads.append(arguments["path"])
        return await file_skill.execute(arguments)

    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=dispatch))
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    goal = (f"Read {examples}. Then derive the first result. Read {new_inputs}. "
            "Then apply the second result to the third result.")
    unsafe = await engine._decompose_goal(goal.replace("second result to", "first result to"), "wrong", None)
    assert not unsafe.steps and "no unique compatible output" in unsafe.context["unbound_result"]
    if implicit:
        goal = (f"Read {examples}. Read {new_inputs}. "
                "Then apply the procedure from the first result to the second result.")
    if implicit == "both":
        goal = (f"Read {examples}. Read {new_inputs}. "
                "Then compare the procedure from the first result with the procedure from the second result.")
    if implicit in {"law", "prose_law"}:
        goal = (f"Read {examples}. Read {new_inputs}. "
                "Then apply the law from the first result to the second result.")
    plan = await engine._decompose_goal(goal, "apply", None)
    expected = ["read_file", "read_file", "derive_procedure"] if implicit else ["read_file", "derive_procedure", "read_file"]
    if implicit == "both":
        assert [step.tool for step in plan.steps] == [*expected, "derive_procedure", "compare_retained_procedures"]
        assert plan.steps[3].result_bindings["source"].source_step == plan.steps[1].step_id
        assert plan.steps[-1].result_bindings["left"].source_step == plan.steps[2].step_id
        assert plan.steps[-1].result_bindings["right"].source_step == plan.steps[3].step_id
    elif implicit in {"law", "prose_law"}:
        assert [step.tool for step in plan.steps] == ["read_file", "read_file", "infer_boolean_law", "apply_retained_boolean_law"]
    else:
        assert [step.tool for step in plan.steps] == [*expected, "apply_retained_procedure"]

    plan.token_id = engine._capability_manager.generate_token([step.tool for step in plan.steps]).token_id
    await engine._execute_step_with_retry(plan.steps[0], plan)
    await engine._execute_step_with_retry(plan.steps[1], plan)
    if implicit:
        await engine._execute_step_with_retry(plan.steps[2], plan)
    artifact = plan.steps[2 if implicit else 1].observed_outputs["law" if implicit in {"law", "prose_law"} else "procedure"]
    restored = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
    application_receipts = []
    verify_step = engine._verify_step

    async def verify_and_record(step, raw_result):
        verified = await verify_step(step, raw_result)
        if verified and step.tool in {"apply_retained_procedure", "compare_retained_procedures", "apply_retained_boolean_law"}:
            application_receipts.append(raw_result["procedure_evidence"])
        return verified

    monkeypatch.setattr(engine, "_verify_step", verify_and_record)
    await engine._execute_plan(restored, on_progress=None)
    result = await engine._synthesize_result(restored, duration=0)
    assert result.succeeded
    assert reads == [str(examples), str(new_inputs)]
    evidence, = application_receipts
    if implicit == "both":
        assert "The procedures differ" in result.summary
        assert evidence["inputs"] == [canonical_request_hash(restored.steps[index].observed_outputs["procedure"]) for index in (2, 3)]
        assert evidence["counterexample"] is not None
        assert evidence["checked_inputs"] == 8
        assert not evidence["same_structure"]
        return
    if implicit in {"law", "prose_law"}:
        assert "The rechecked law predicts" in result.summary
        assert evidence["worker_evidence"]["law_receipt_sha256"] == artifact["receipt_sha256"]
        assignment = [False, True, True] if implicit == "prose_law" else [True] * 4
        assert evidence["worker_evidence"]["predictions"] == [{"inputs": assignment, "output": True}]
        return
    assert "computed 33" in result.summary
    assert evidence["procedure_receipt_sha256"] == artifact["receipt_sha256"]
    assert evidence["source_sha256"] == canonical_request_hash({"path": str(new_inputs), "text": inputs_text})
    assert evidence["input_previously_checked"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["matching", "ambiguous", "changed_before_dispatch", "independent_sources",
                                  "ambiguous_sources", "failed_independent_source", "failed_prerequisite",
                                  "first_result", "second_result", "missing_result", "wrong_result_type"])
async def test_task_chain_discovers_a_registered_calculation_from_the_observation_type(monkeypatch, tmp_path, case):
    from core.cognition import invoking_herself
    from core.skills.file_operation import FileOperationSkill

    file_skill = FileOperationSkill()
    file_skill.root_dir = str(tmp_path)
    form = file_skill.input_model
    registration = SimpleNamespace(name=file_skill.name, enabled=True, skill_class=type(file_skill),
                                   input_model=form, schema_def=form.model_json_schema(), effect_scope="state_mutation")
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {file_skill.name: registration})
    path = tmp_path / "measurements.txt"
    path.write_text("5\n19\n21\n", encoding="utf-8")
    other = tmp_path / "other.txt"
    other.write_text("8\n17\n", encoding="utf-8")
    reads = []
    searches = []

    async def dispatch(name, arguments, **_context):
        if name == "web_search":
            searches.append(arguments["query"])
            if case in {"failed_independent_source", "failed_prerequisite"}:
                return {"ok": False, "error": "Search is unavailable."}
            return {"ok": True, "verified": True, "summary": "Atmospheric measurements were recorded."}
        assert name == file_skill.name and arguments["action"] == "read"
        reads.append(arguments["path"])
        return await file_skill.execute(arguments)

    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=dispatch))
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine.MAX_RETRIES = 0

    async def count_file(source):
        assert case != "changed_before_dispatch", "an incompatible calculation dispatched"
        expected = other if case == "second_result" else path
        assert isinstance(source, ObservedFileText) and source.path == str(expected)
        return {"ok": True, "verified": True, "summary": f"Counted {len(source.text.splitlines())} entries."}

    async def count_corpus(source):
        pytest.fail("The operand belongs to a different input type")

    for name, adapter, kind in (("count_file", count_file, ObservedFileText),
                                ("count_corpus", count_corpus, AttributedSourceText)):
        adapter.effect_scope = "pure_compute"
        adapter.result_input_types = {"source": kind}
        adapter.result_transform = ResultTransform("count", "source", "Count the entries in the observed result.")
        engine.register_tool(name, adapter)
    if case == "ambiguous":
        engine.register_tool("count_file_elsewhere", count_file)
    if case == "changed_before_dispatch":
        async def persist(plan):
            if plan.steps[-1].status is StepStatus.RUNNING:
                count_file.effect_scope = "state_mutation"
            return True

        engine._persist_plan_state = persist

    goal = f"Read {path} and count it."
    if case in {"independent_sources", "failed_independent_source", "failed_prerequisite"}:
        ordering = "Then read" if case == "failed_prerequisite" else "Read"
        goal = f"Search the web for atmospheric measurements. {ordering} {path}. Then count the result."
        engine._tool_registry["web_search"].result_ports = {
            "report": ResultPort(str, lambda result: result["summary"]),
        }
        plan = await engine._decompose_goal(goal, "independent", None)
        assert [step.tool for step in plan.steps] == ["web_search", "read_file", "count_file"]
        assert plan.steps[-1].depends_on == ["independent_s1"]
        assert plan.steps[-1].result_bindings == {"source": ResultBinding("independent_s1", "file_text")}
    if case == "ambiguous_sources":
        goal = f"Read {path}. Read {other}. Then count the result."
    if (ordinal := {"first_result": "first", "second_result": "2nd", "missing_result": "third"}.get(case)) is not None:
        goal = f"Read {path} and read {other}. Then count the {ordinal} result."
    if case == "wrong_result_type":
        goal = f"Search the web for atmospheric measurements. Read {path}. Then count the first result."
        engine._tool_registry["web_search"].result_ports = {
            "report": ResultPort(str, lambda result: result["summary"]),
        }
    result = await engine.execute_goal(goal)

    assert result.succeeded is (case in {"matching", "independent_sources", "first_result", "second_result"})
    if case == "ambiguous":
        assert not reads
        assert "More than one calculation" in result.summary
    elif case == "matching":
        assert reads == [str(path)]
        assert "Counted 3 entries." in result.summary
    elif case == "independent_sources":
        assert reads == [str(path)] and searches == ["atmospheric measurements"]
        assert "Atmospheric measurements were recorded" in result.summary and "Counted 3 entries." in result.summary
    elif case == "failed_independent_source":
        assert reads == [str(path)] and searches == ["atmospheric measurements"]
        assert result.steps_completed == 2 and result.steps_total == 3
        assert "Counted 3 entries." in result.summary and "Search is unavailable" in result.summary
    elif case == "failed_prerequisite":
        assert not reads and searches == ["atmospheric measurements"]
        assert result.steps_completed == 0 and result.steps_total == 3
    elif case == "ambiguous_sources":
        assert not reads
        assert "no unique compatible output" in result.summary
    elif case in {"first_result", "second_result"}:
        assert sorted(reads) == sorted([str(path), str(other)])
        entries = 2 if case == "second_result" else 3
        assert f"Counted {entries} entries." in result.summary
    elif case == "missing_result":
        assert not reads
        assert "result 3" in result.summary
    elif case == "wrong_result_type":
        assert not reads and not searches
        assert "no unique compatible output" in result.summary
    else:
        assert reads == [str(path)]
        assert "admitted calculation changed" in result.summary


@pytest.mark.asyncio
async def test_a_deferred_floor_proof_leaves_its_dependent_write_pending(monkeypatch):
    from core.cognition.worked_apart import DeferredWork

    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    observe = AsyncCallRecorder(return_value=DeferredWork({"kind": "proof_compute", "reason": "temporarily busy"}))
    write = AsyncCallRecorder()
    monkeypatch.setattr("core.cognition.her_ways_of_thinking.integer_decision_proof", observe)
    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=write))

    result = await engine.execute_goal("Solve max x in [0, 4]: x*x and save the result to proof.txt.")

    assert not result.succeeded and result.steps_completed == 0 and result.steps_total == 2
    assert result.deferred_reason and result.resume_plan_id
    assert observe.await_count == 1
    write.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_task_needs_the_registered_operation_and_its_observed_inputs(monkeypatch):
    from core.cognition import invoking_herself
    from core.skills.notify_user import NotifyUserSkill

    name, form = NotifyUserSkill.name, NotifyUserSkill.input_model
    registration = SimpleNamespace(name=name, enabled=True, skill_class=NotifyUserSkill,
                                   input_model=form, schema_def=form.model_json_schema(), effect_scope="external_io")
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {name: registration})
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    dispatch = AsyncCallRecorder(return_value={"ok": True, "verified": True})
    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=dispatch))

    context = {"requires_grounded_action": True, "matched_skills": [name]}
    for incomplete in ("Notify me.", "Evaluate whether a notification is useful."):
        result = await engine.execute_goal(incomplete, context=context)
        assert not result.succeeded and result.steps_total == 0
    dispatch.assert_not_awaited()

    complete = await engine.execute_goal("Notify me with 'The reading is {{previous_result}}'.", context=context)
    assert complete.succeeded and complete.steps_total == 1
    ((tool, arguments), _context), = dispatch.await_args_list
    assert tool == name and arguments["message"] == "The reading is {{previous_result}}"


@pytest.mark.asyncio
async def test_registered_reads_keep_the_requested_dependency_in_an_executable_plan(monkeypatch):
    from core.cognition import invoking_herself
    from core.skills.http_request import HttpRequestSkill

    name, form = HttpRequestSkill.name, HttpRequestSkill.input_model
    registration = SimpleNamespace(name=name, enabled=True, skill_class=HttpRequestSkill,
                                   input_model=form, schema_def=form.model_json_schema(), effect_scope="external_io")
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {name: registration})
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    goal = "Send a GET request to https://example.com/a. Then send a HEAD request to https://example.com/b."
    plan = await engine._decompose_goal(goal, "registered-series", None)
    first, second = plan.steps
    assert first.tool == second.tool == name
    assert first.args["url"] == "https://example.com/a" and second.args["url"] == "https://example.com/b"
    assert second.depends_on == [first.step_id]
    assert engine._verify_bound_operation(plan, first, first.args) == "read_only"
    assert engine._verify_bound_operation(plan, second, second.args) == "read_only"

    fan_in = (
        "Send a GET request to https://example.com/a and send a HEAD request to https://example.com/b. "
        "Then send a GET request to https://example.com/c. Send a HEAD request to https://example.com/d."
    )
    plan = await engine._decompose_goal(fan_in, "registered-fan-in", None)
    first, second, dependent, independent = plan.steps
    assert [first.depends_on, second.depends_on, dependent.depends_on, independent.depends_on] == [
        [], [], [first.step_id, second.step_id], [],
    ]

    reverse_wording = (
        "Send a HEAD request to https://example.com/b after you send a GET request to https://example.com/a. "
        "Send a GET request to https://example.com/independent."
    )
    plan = await engine._decompose_goal(reverse_wording, "registered-prerequisite", None)
    first, second, independent = plan.steps
    assert first.args["url"] == "https://example.com/a" and second.args["url"] == "https://example.com/b"
    assert second.depends_on == [first.step_id] and independent.depends_on == []
    held_plan = await engine._decompose_goal(
        reverse_wording.replace("after you send", "after the operator sends"), "other-actor", None,
    )
    assert not held_plan.steps and "verified prerequisite" in held_plan.context["unbound_result"]

    conditioned = await engine._decompose_goal(
        "Send a GET request to https://example.com/a if the operator approves.", "missing-condition", None,
    )
    assert not conditioned.steps and "verified prerequisite" in conditioned.context["unbound_result"]

    changed = goal.replace("HEAD", "DELETE")
    held = await engine._decompose_goal(changed, "effects-in-series", None)
    assert not held.steps and held.context["unbound_result"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "gap"), (
    ("Send a HEAD request.", "URL"),
    ("Calibrate the refractometer.", "No registered operation"),
))
async def test_registered_read_plan_keeps_independent_work_when_one_step_is_open(monkeypatch, first, gap):
    from core.cognition import invoking_herself
    from core.skills.http_request import HttpRequestSkill

    name, form = HttpRequestSkill.name, HttpRequestSkill.input_model
    registration = SimpleNamespace(name=name, enabled=True, skill_class=HttpRequestSkill,
                                   input_model=form, schema_def=form.model_json_schema(), effect_scope="external_io")
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {name: registration})
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._invoke_tool = AsyncCallRecorder(return_value={"ok": True, "effect_verified": True, "status_code": 200})
    goal = (
        f"{first} Then send a GET request to https://example.com/dependent. "
        "Send a GET request to https://example.com/independent."
    )

    plan = await engine._decompose_goal(goal, "registered-open-read", {})
    unbound, dependent, independent = plan.steps
    assert unbound.status == StepStatus.SKIPPED and unbound.attempts == 0
    assert gap in unbound.error
    assert dependent.depends_on == [unbound.step_id]
    assert independent.depends_on == []
    all_blocked = await engine._decompose_goal(
        goal.rsplit("Send a GET request", 1)[0].strip(), "all-blocked", {},
    )
    assert not all_blocked.steps and gap in all_blocked.context["unbound_result"]
    proposed_mutation = await engine._decompose_goal(
        goal.replace("GET request to https://example.com/independent", "DELETE request to https://example.com/independent"),
        "mixed-effects", {},
    )
    assert not proposed_mutation.steps and "needs its own operation" in proposed_mutation.context["unbound_result"]

    saved = json.loads(json.dumps(plan.to_runtime_dict()))
    plan = engine._normalize_loaded_plan(TaskPlan.from_runtime_dict(saved))
    monkeypatch.setattr(engine, "_decompose_goal", AsyncCallRecorder(return_value=plan))
    result = await engine.execute_goal(goal, context={})

    assert not result.succeeded and result.completion_status == SkillStatus.PARTIAL_SUCCESS
    assert (result.steps_completed, result.steps_total) == (1, 3)
    assert gap in result.summary
    assert plan.steps[1].status == StepStatus.SKIPPED and plan.steps[1].attempts == 0
    assert plan.steps[2].status == StepStatus.SUCCEEDED
    ((tool, arguments, *_), _context), = engine._invoke_tool.await_args_list
    assert tool == name and arguments["url"] == "https://example.com/independent"


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", ["arguments", "registration", "executor"])
async def test_a_recovered_operation_rechecks_its_contract_before_dispatch(monkeypatch, changed):
    from core.cognition import invoking_herself
    from core.skills.notify_user import NotifyUserSkill

    name, form = NotifyUserSkill.name, NotifyUserSkill.input_model
    registration = SimpleNamespace(name=name, enabled=True, skill_class=NotifyUserSkill, contract_version="1",
                                   input_model=form, schema_def=form.model_json_schema(), effect_scope="external_io")
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {name: registration})
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._invoke_tool = AsyncCallRecorder()
    plan = await engine._decompose_goal("Notify me with 'The count is final'.", "saved", None)
    recovered = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
    step, = recovered.steps
    assert step.bound_operation_digest
    if changed == "arguments":
        step.args["message"] = "A different message"
    elif changed == "registration":
        registration.contract_version = "2"
    else:
        engine.register_tool(name, AsyncCallRecorder())

    await engine._execute_plan(recovered, None)

    assert step.status == StepStatus.SKIPPED
    engine._invoke_tool.assert_not_awaited()


@pytest.mark.asyncio
async def test_registered_operation_rechecks_the_executor_after_saving_its_attempt(monkeypatch):
    from core.cognition import invoking_herself
    from core.skills.notify_user import NotifyUserSkill

    name, form = NotifyUserSkill.name, NotifyUserSkill.input_model
    registration = SimpleNamespace(name=name, enabled=True, skill_class=NotifyUserSkill, contract_version="1",
                                   input_model=form, schema_def=form.model_json_schema(), effect_scope="external_io")
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {name: registration})
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._invoke_tool = AsyncCallRecorder(return_value={"ok": True, "verified": True})
    plan = await engine._decompose_goal("Notify me with 'The rain has stopped'.", "notice", None)
    step, = plan.steps

    async def save_attempt(_plan):
        if step.status == StepStatus.RUNNING:
            registration.contract_version = "2"
        return True

    engine._persist_plan_state = save_attempt
    await engine._execute_plan(plan, None)

    assert step.status == StepStatus.FAILED
    assert "registered operation or its admitted inputs changed" in step.error
    engine._invoke_tool.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "changed", "resumable"), [
    ("GET", False, True), ("GET", True, False), ("DELETE", False, False),
])
async def test_registered_operation_recovery_uses_its_sealed_invocation_scope(monkeypatch, method, changed, resumable):
    from core.cognition import invoking_herself
    from core.skills.http_request import HttpRequestSkill

    name, form = HttpRequestSkill.name, HttpRequestSkill.input_model
    registration = SimpleNamespace(name=name, enabled=True, skill_class=HttpRequestSkill, contract_version="1",
                                   input_model=form, schema_def=form.model_json_schema(), effect_scope="external_io")
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {name: registration})
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._invoke_tool = AsyncCallRecorder(return_value={"ok": True, "effect_verified": True})
    goal = f"Send a {method} request to https://example.org/weather."
    plan = await engine._decompose_goal(goal, "weather", None)
    step, = plan.steps
    assert step.bound_operation_digest and step.args["method"] == method
    snapshots = []

    async def save_attempt(current_plan):
        if step.status == StepStatus.RUNNING:
            snapshots.append(json.loads(json.dumps(current_plan.to_runtime_dict())))
        return True

    engine._persist_plan_state = save_attempt
    await engine._execute_plan(plan, None)
    assert step.status == StepStatus.SUCCEEDED
    assert engine._invoke_tool.await_count == 1

    snapshot, = snapshots
    recovered = TaskPlan.from_runtime_dict(snapshot)
    assert recovered.steps[0].read_only_at_dispatch is (method == "GET")
    if changed:
        registration.contract_version = "2"
    engine._normalize_loaded_plan(recovered)
    assert recovered.steps[0].status is (
        StepStatus.PENDING if resumable else StepStatus.RECONCILIATION_REQUIRED
    )
    engine._active_plans = {recovered.plan_id: recovered}
    saved, = engine.get_active_plans()
    assert saved["resumable"] is resumable
    assert saved["manual_reconciliation_required"] is (not resumable)


@pytest.mark.asyncio
async def test_native_chain_compiles_the_declared_port_and_refuses_ambiguous_dependencies():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._invoke_tool = AsyncCallRecorder()
    ports = engine._tool_registry["web_search"].result_ports
    reading = ports.pop("source_text")
    ports["material"] = reading
    ports["count"] = ResultPort(int, lambda result: len(result["sources"]))
    ports["synopsis"] = ResultPort(str, lambda result: result["summary"])
    goal = "Search the web for field experiments and save the result to report.md."

    plan = await engine._decompose_goal(goal, "declared", None)
    assert plan.steps[1].result_bindings == {"content": ResultBinding("declared_s0", "material")}
    plan.steps[1].result_bindings["content"] = ResultBinding("declared_s0", "synopsis")
    with pytest.raises(ValueError, match="compatible declared output"):
        engine._resolve_step_args(plan.steps[1].args, plan, plan.steps[1], preflight=True)

    ports["another_material"] = reading
    result = await engine.execute_goal(goal)
    assert not result.succeeded
    assert "no unique compatible output" in result.summary
    engine._invoke_tool.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_engine_resolves_prior_tool_results_into_later_step_args():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._invoke_tool = AsyncCallRecorder(return_value="Written to aura_health.md")
    engine._verify_step = AsyncCallRecorder(return_value=True)
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._record_coding_execution = lambda *_args, **_kwargs: None
    engine._context_origin = lambda context: "user"
    engine._compact_tool_result = lambda result: str(result)
    engine.STEP_TIMEOUT = 1.0
    engine.MAX_RETRIES = 0

    search_step = TaskStep(
        step_id="plan_chain_s0",
        description="Search.",
        tool="web_search",
        args={"query": "Aura health"},
        success_criterion="response is non-empty",
        status=StepStatus.SUCCEEDED,
        verified=True,
        raw_result="Aura runtime health contract: operational.",
    )
    write_step = TaskStep(
        step_id="plan_chain_s1",
        description="Write.",
        tool="write_file",
        args={
            "path": "aura_health.md",
            "content": "Result:\n{{step_result:plan_chain_s0}}",
        },
        success_criterion="step completes without error",
        depends_on=["plan_chain_s0"],
    )
    plan = TaskPlan(
        plan_id="plan_chain",
        goal="Search, save, remember.",
        steps=[search_step, write_step],
        trace_id="trace",
        context={"origin": "user"},
    )

    await AutonomousTaskEngine._execute_step_with_retry(engine, write_step, plan)

    engine._invoke_tool.assert_awaited_once_with(
        "write_file",
        {
            "path": "aura_health.md",
            "content": "Result:\nAura runtime health contract: operational.",
        },
        None,
        False,
        origin="user",
        payload_context={"origin": "user"},
    )
    assert write_step.status == StepStatus.SUCCEEDED


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "dependencies", "verified", "producer"), [
    ("path", ["observe"], True, "read_file"),
    ("content", [], True, "read_file"),
    ("content", ["observe"], False, "read_file"),
    ("content", ["observe"], True, "think"),
])
async def test_task_engine_rejects_unproven_step_input_bindings(field, dependencies, verified, producer):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._invoke_tool = AsyncCallRecorder(return_value={"ok": True, "verified": True})
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    source = TaskStep(
        step_id="observe", description="Observe the input", tool=producer, args={},
        success_criterion="the input was found", status=StepStatus.SUCCEEDED,
        verified=verified, raw_result="a value from the preceding result",
    )
    step = TaskStep(
        step_id="store", description="Store the result", tool="write_file",
        args={field: "{{step_result:observe}}"}, depends_on=dependencies, success_criterion="the result was saved",
    )
    plan = TaskPlan(plan_id="run", goal="Store the observation", steps=[source, step], trace_id="trace")

    await engine._execute_step_with_retry(step, plan)

    assert step.status == StepStatus.FAILED
    assert step.attempts == 1
    engine._invoke_tool.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "reference", "dependencies", "producer", "reason"), [
    ("path", "{{step_result:agent}}", ["agent"], "read_file", "cannot receive"),
    ("content", "{{step_result:agent}}", [], "read_file", "explicit dependency"),
    ("content", "{{previous_result}}", ["agent", "independent"], "read_file", "explicit dependency"),
    ("content", "{{step_result:agent}}", ["agent"], "think", "advisory text step"),
])
async def test_task_engine_preflights_bound_fields_before_independent_actions(
    field, reference, dependencies, producer, reason,
):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._execute_step_with_retry = AsyncCallRecorder(return_value=None)
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    steps = [
        TaskStep("independent", "An independent action", "example", {}, "complete"),
        TaskStep("agent", "Produce a value", producer, {}, "complete"),
        TaskStep("consumer", "Use the value", "write_file", {field: reference}, "complete", depends_on=dependencies),
    ]
    plan = TaskPlan(plan_id="bound", goal="Work across two branches", steps=steps, trace_id="trace")
    await engine._execute_plan(plan, None)

    assert plan.status == "failed"
    assert all(step.status == StepStatus.SKIPPED for step in steps)
    assert reason in steps[-1].error
    engine._execute_step_with_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_recovered_plan_checks_required_fields_before_any_independent_step():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._execute_step_with_retry = AsyncCallRecorder(return_value=None)
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    steps = [
        TaskStep("initial", "Read the source", "read_file", {"path": "report.txt"}, "read"),
        TaskStep("save", "Save the information", "write_file", {"path": "notes.txt"}, "saved"),
    ]
    plan = TaskPlan(plan_id="missing-port", goal="Read and save", steps=steps, trace_id="trace")
    recovered = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
    await engine._execute_plan(recovered, None)
    assert recovered.status == "failed"
    assert all(step.status == StepStatus.SKIPPED for step in recovered.steps)
    assert "Required tool fields are missing" in recovered.steps[1].error
    assert "write_file:content" in recovered.steps[1].error
    engine._execute_step_with_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduler_records_verified_prerequisites_and_uses_registered_effect_scope():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)

    async def observe():
        return None

    observe.effect_scope = "read_only"
    engine.register_tool("measure_panel", observe)
    steps = [
        TaskStep("previous", "Load a source", "measure_panel", {}, "observed", status=StepStatus.SUCCEEDED,
                 verified=True, raw_result={"ok": True, "measured": 1}),
        TaskStep("current", "Measure the panel", "measure_panel", {}, "measured", depends_on=["previous"], parallel_safe=True),
    ]

    async def execute(step, _plan):
        step.status = StepStatus.SUCCEEDED
        step.verified = True

    engine._execute_step_with_retry = execute
    plan = TaskPlan(plan_id="measured", goal="Measure from the loaded source", steps=steps, trace_id="trace")
    events = []
    await engine._execute_plan(plan, events.append)
    assert plan.all_succeeded
    assert events[0]["dependency_graph"] == {"previous": [], "current": ["previous"]}
    started, = (event for event in events if event["event"] == "step_started")
    assert started["scheduling"] == {
        "ready": ["current"], "verified_prerequisites": ["previous"],
        "mode": "read_only_parallel", "wave": ["current"],
    }

    restored = TaskPlan.from_runtime_dict(plan.to_runtime_dict())
    restored.steps[0].verified = False
    restored.steps[1].status = StepStatus.PENDING
    events.clear()
    await engine._execute_plan(restored, events.append)
    assert not restored.all_succeeded and restored.steps[1].status == StepStatus.SKIPPED
    assert all(event["event"] != "step_started" for event in events)


@pytest.mark.asyncio
@pytest.mark.parametrize(("step_id", "dependencies"), [
    ("unreachable", ["unknown"]),
    ("unreachable", ["unreachable"]),
    ("first", []),
])
async def test_task_engine_validates_the_dependency_graph_before_any_step(step_id, dependencies):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._execute_step_with_retry = AsyncCallRecorder(return_value=None)
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    steps = [
        TaskStep("first", "Independent action", "example", {}, "observed"),
        TaskStep(step_id, "Another action", "example", {}, "observed", depends_on=dependencies),
    ]
    plan = TaskPlan(plan_id="run", goal="Carry out the actions", steps=steps, trace_id="trace")

    await engine._execute_plan(plan, on_progress=None)

    assert plan.status == "failed"
    assert all(step.status == StepStatus.SKIPPED for step in steps)
    engine._execute_step_with_retry.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("ancestor_verified", "reason"), [(False, "lacks a verified prerequisite"),
                                                            (True, "lacks a successful observation")])
async def test_recovered_success_with_an_unverified_ancestor_cannot_unlock_a_step(ancestor_verified, reason):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._execute_step_with_retry = AsyncCallRecorder()
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    steps = [
        TaskStep("report", "Report the result", "report", {}, "observed", depends_on=["compute"]),
        TaskStep("compute", "Use the measurement", "compute", {}, "observed", depends_on=["measure"],
                 status=StepStatus.SUCCEEDED, verified=True, raw_result=7),
        TaskStep("measure", "Measure the source", "measure", {}, "observed", status=StepStatus.SUCCEEDED,
                 verified=ancestor_verified, raw_result={"ok": False}),
    ]
    plan = TaskPlan("run", "Use a checked measurement", steps, "trace")
    recovered = TaskPlan.from_runtime_dict(plan.to_runtime_dict())

    await engine._execute_plan(recovered, None)

    engine._execute_step_with_retry.assert_not_awaited()
    assert recovered.steps[0].status == StepStatus.SKIPPED and reason in recovered.steps[0].error
    result = await engine._synthesize_result(recovered, duration=0)
    assert not result.succeeded and result.steps_completed == 0


@pytest.mark.asyncio
async def test_summary_checks_transitive_results_in_dependency_order():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    steps = [
        TaskStep("compute", "Use the measurement", "compute", {}, "observed", depends_on=["measure"],
                 status=StepStatus.SUCCEEDED, verified=True, raw_result=7),
        TaskStep("measure", "Measure the source", "measure", {}, "observed",
                 status=StepStatus.SUCCEEDED, verified=True, raw_result={"ok": False}),
    ]
    plan = TaskPlan("run", "Use a checked measurement", steps, "trace")
    result = await engine._synthesize_result(plan, duration=0)
    assert not result.succeeded and result.steps_completed == 0

    steps[1].raw_result = engine._compact_tool_result({"summary": "The device failed three tests."})
    result = await engine._synthesize_result(TaskPlan("checked", plan.goal, steps, "trace"), duration=0)
    assert result.succeeded and result.steps_completed == 2


@pytest.mark.asyncio
async def test_task_engine_reports_the_recorded_completion():
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value="No work was done."))
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    engine.kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})

    step = TaskStep(
        step_id="plan_summary_s0",
        description="Remember the learning-resource bundle.",
        tool="remember",
        args={"content": "Bryan shared recommendations."},
        success_criterion="Remembered:",
        status=StepStatus.SUCCEEDED,
        verified=True,
        raw_result="Remembered: Bryan shared recommendations.",
    )
    plan = TaskPlan(
        plan_id="plan_summary",
        goal="Store Bryan's learning bundle.",
        steps=[step],
        trace_id="trace-summary",
        context={},
    )

    result = await AutonomousTaskEngine._synthesize_result(engine, plan, duration=0.0)

    assert result.succeeded is True
    assert result.completion_status is SkillStatus.SUCCESS_VERIFIED
    assert result.summary.startswith("Verified 1/1 steps toward")
    assert "Remembered" in result.summary
    llm.think.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_engine_reports_each_independent_verified_result():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    steps = [TaskStep(str(index), "Read the requested source", "read_file", {}, "observed",
                      status=StepStatus.SUCCEEDED, verified=True, raw_result=f"Observation {index}.")
             for index in range(5)]
    plan = TaskPlan("multiple-observations", "Read the sources.", steps, "trace")
    result = await engine._synthesize_result(plan, duration=0)
    assert result.succeeded
    assert all(step.raw_result in result.summary for step in steps)


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "verified"), [
    (StepStatus.SKIPPED, False),
    (StepStatus.PENDING, False),
    (StepStatus.SUCCEEDED, False),
])
async def test_task_engine_cannot_report_an_unverified_step_as_completion(status, verified):
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    step = TaskStep(
        step_id="work", description="Apply the change", tool="example", args={},
        success_criterion="the change took effect", status=status, verified=verified, raw_result="Work is complete.",
    )
    plan = TaskPlan(plan_id="plan", goal="Change the setting", trace_id="trace", steps=[step])

    result = await engine._synthesize_result(plan, duration=0.0)

    assert not result.succeeded and not result.evidence
    assert result.summary.startswith("Verified 0/1")


@pytest.mark.asyncio
async def test_task_engine_invoke_tool_preserves_user_origin_for_orchestrator(monkeypatch):
    calls = []

    class _FakeOrchestrator:
        async def execute_tool(self, tool_name, args, **kwargs):
            calls.append((tool_name, args, kwargs))
            return {"ok": True, "verified": True}

    def _fake_get(name, default=None):
        if name == "orchestrator":
            return _FakeOrchestrator()
        return default

    monkeypatch.setattr("core.container.ServiceContainer.get", staticmethod(_fake_get))

    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: None)}, state=None)
    engine = AutonomousTaskEngine(kernel)
    engine._capability_manager = SimpleNamespace(verify_access=lambda *_args, **_kwargs: True)

    result = await engine._invoke_tool(
        "computer_use",
        {"action": "open_app", "target": "Terminal"},
        origin="api",
    )

    assert result["ok"] is True
    assert calls[0][0] == "computer_use"
    assert calls[0][2]["origin"] == "api"


@pytest.mark.asyncio
async def test_task_engine_invoke_tool_preserves_full_governance_context(monkeypatch):
    calls = []

    class _FakeOrchestrator:
        async def execute_tool(self, tool_name, args, **kwargs):
            calls.append((tool_name, args, kwargs))
            return {"ok": True, "verified": True}

    def _fake_get(name, default=None):
        if name == "orchestrator":
            return _FakeOrchestrator()
        return default

    monkeypatch.setattr("core.container.ServiceContainer.get", staticmethod(_fake_get))

    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: None)}, state=None)
    engine = AutonomousTaskEngine(kernel)
    engine._capability_manager = SimpleNamespace(verify_access=lambda *_args, **_kwargs: True)
    governance = {
        "origin": "overt_action_loop",
        "autonomous": True,
        "will_receipt_id": "will-structured-1",
        "requested_authority_scope": "overt_action_loop:action-1:computer_use",
    }

    result = await engine._invoke_tool(
        "computer_use",
        {"action": "open_app", "target": "Terminal"},
        origin="overt_action_loop",
        payload_context=governance,
    )

    assert result["ok"] is True
    assert calls[0][2]["payload_context"] == governance


def test_task_engine_plan_review_is_explicit_not_a_complexity_proxy():
    steps = [
        TaskStep(
            step_id=f"plan_s{index}",
            description=f"Step {index}",
            tool="run_python" if index == 0 else "think",
            args={},
            success_criterion="verified",
        )
        for index in range(6)
    ]
    plan = TaskPlan(plan_id="plan", goal="Work", steps=steps, trace_id="trace")

    assert AutonomousTaskEngine._requires_plan_level_approval(plan, {}) is False
    assert AutonomousTaskEngine._requires_plan_level_approval(
        plan,
        {"requires_human_approval": True},
    ) is True


@pytest.mark.asyncio
async def test_task_engine_write_alias_uses_governed_file_capability(monkeypatch):
    calls = []

    class _FakeOrchestrator:
        async def execute_tool(self, tool_name, args, **kwargs):
            calls.append((tool_name, args, kwargs))
            return {"ok": True, "effect_verified": True}

    def _fake_get(name, default=None):
        if name == "orchestrator":
            return _FakeOrchestrator()
        return default

    monkeypatch.setattr("core.container.ServiceContainer.get", staticmethod(_fake_get))
    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: None)}, state=None)
    engine = AutonomousTaskEngine(kernel)
    engine._capability_manager = SimpleNamespace(verify_access=lambda *_args, **_kwargs: True)
    governance = {
        "origin": "overt_action_loop",
        "will_receipt_id": "will-file-1",
        "autonomous": True,
    }

    result = await engine._invoke_tool(
        "write_file",
        {"path": "report.md", "content": "Verified report."},
        origin="overt_action_loop",
        payload_context=governance,
    )

    assert result["ok"] is True
    assert calls == [
        (
            "file_operation",
            {
                "action": "write",
                "path": "report.md",
                "content": "Verified report.",
            },
            {
                "origin": "overt_action_loop",
                "payload_context": governance,
            },
        )
    ]


@pytest.mark.asyncio
async def test_task_engine_remember_tool_supplies_default_knowledge_type(monkeypatch):
    from core.memory.knowledge_graph import KnowledgeWrite

    captures = []

    class _FakeKnowledgeGraph:
        def add_knowledge_observed(self, **kwargs):
            captures.append(kwargs)
            return KnowledgeWrite(node_id="node-1", content_sha256="digest", committed=True)

    def _fake_get(name, default=None):
        if name == "knowledge_graph":
            return _FakeKnowledgeGraph()
        return default

    monkeypatch.setattr("core.container.ServiceContainer.get", staticmethod(_fake_get))

    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: None)}, state=None)
    engine = AutonomousTaskEngine(kernel)
    engine._capability_manager = SimpleNamespace(verify_access=lambda *_args, **_kwargs: True)

    result = await engine._invoke_tool(
        "remember",
        {"content": "Bryan recommends Soft White Underbelly."},
    )

    assert result["verified"] and result["knowledge_id"] == "node-1"
    assert captures[0]["type"] == "observation"
    assert captures[0]["source"] == "task_engine"


@pytest.mark.asyncio
async def test_task_remember_requires_this_write_to_commit_even_if_the_content_exists(tmp_path, monkeypatch):
    from core.memory.knowledge_graph import PersistentKnowledgeGraph

    graph = PersistentKnowledgeGraph(str(tmp_path / "knowledge.db"))
    approved = True
    monkeypatch.setattr(graph, "_approve_memory_write", lambda *_args, **_kwargs: (approved, None))
    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(lambda name, default=None: graph if name == "knowledge_graph" else default),
    )
    kernel = SimpleNamespace(organs={}, state=None)
    engine = AutonomousTaskEngine(kernel)
    engine._capability_manager = SimpleNamespace(verify_access=lambda *_args, **_kwargs: True)
    step = TaskStep(
        step_id="s1", description="remember", tool="remember", args={},
        success_criterion="step completes",
    )
    params = {"content": "A particular observation"}
    try:
        stored = await engine._invoke_tool("remember", params)
        assert await engine._verify_step(step, stored)
        assert stored["content_sha256"].startswith(stored["knowledge_id"])
        assert graph.get_knowledge(stored["knowledge_id"])["content"] == params["content"]

        approved = False
        withheld = await engine._invoke_tool("remember", params)
        assert not withheld["ok"] and not await engine._verify_step(step, withheld)
        assert graph.get_knowledge(stored["knowledge_id"])["access_count"] == 1
    finally:
        graph.close()


@pytest.mark.asyncio
async def test_unavailable_native_search_cannot_satisfy_a_step(monkeypatch):
    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator", lambda: None)
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}, state=None))
    engine._capability_manager = SimpleNamespace(verify_access=lambda *_args, **_kwargs: True)
    step = TaskStep(
        step_id="search", description="search", tool="web_search", args={},
        success_criterion="response is non-empty",
    )
    result = await engine._invoke_tool("web_search", {"query": "an open question"})
    assert result["ok"] is False and not await engine._verify_step(step, result)


@pytest.mark.asyncio
async def test_task_engine_execute_alias_delegates_to_execute_goal():
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    engine.execute_goal = AsyncCallRecorder(return_value="ok")

    result = await AutonomousTaskEngine.execute(
        engine,
        "Keep the runtime stable",
        context={"task_id": "task-1"},
        is_shadow=True,
    )

    assert result == "ok"
    engine.execute_goal.assert_awaited_once_with(
        goal="Keep the runtime stable",
        context={"task_id": "task-1"},
        on_progress=None,
        is_shadow=True,
    )


@pytest.mark.asyncio
async def test_advisory_text_cannot_execute_or_unlock_a_recovered_task_step():
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value="Everything is verified."))
    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})

    engine = AutonomousTaskEngine(kernel)

    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    retired = TaskStep("advice", "Suggest a plan", "think", {}, "non-empty", status=StepStatus.SUCCEEDED,
                       verified=True, raw_result="Everything is verified.")
    dependent = TaskStep("save", "Save the result", "write_file", {"path": "proof.txt", "content": "supplied text"},
                         "verified", depends_on=[retired.step_id])
    plan = TaskPlan("old", "Verify and save the result", [retired, dependent], "trace")
    assert not (await engine._invoke_tool("think", {"prompt": plan.goal}))["ok"]
    engine._invoke_tool = AsyncCallRecorder()
    await engine._execute_plan(plan, None)

    assert dependent.status == StepStatus.SKIPPED
    assert not await engine._verify_step(retired, {"ok": True, "verified": True})
    assert not (await engine._synthesize_result(plan, duration=0)).succeeded
    llm.think.assert_not_awaited()
    engine._invoke_tool.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_engine_requires_evidence_for_an_open_criterion():
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value="YES"))
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    engine.kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})
    step = TaskStep(step_id="read", description="Check the sources", tool="web_search", args={},
                    success_criterion="sources support the claim")

    result = {"ok": True, "results": ["a source"]}
    assert await engine._verify_step(step, result) is False
    llm.think.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("passed", "status", "verified"), [
    (True, "success_verified", True),
    (True, "success_unverified", False),
    (False, "success_verified", False),
])
async def test_task_engine_accepts_only_a_verified_action_expectation(passed, status, verified):
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    step = TaskStep(step_id="read", description="Check the sources", tool="web_search", args={},
                    success_criterion="sources support the claim")
    result = {"ok": True, "verified": True, "expectation_verdict": {"passed": passed, "status": status}}

    assert await engine._verify_step(step, result) is verified


@pytest.mark.asyncio
@pytest.mark.parametrize("disposition", [
    {"status": "partial_success"},
    {"verification": "unconfirmed"},
    {"status": "deferred_by_executive"},
])
async def test_task_engine_rejects_conflicting_success_and_outcome(disposition):
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    step = TaskStep("change", "Make the change", "write_file", {}, "step completes")
    assert not await engine._verify_step(step, {"ok": True, "verified": True, **disposition})


@pytest.mark.asyncio
@pytest.mark.parametrize(("recorded_hash", "effect_verified", "pending", "verified"), [
    ("same", True, False, True),
    ("other", True, False, False),
    ("same", False, False, False),
    ("same", True, True, False),
    (None, True, False, False),
])
async def test_task_engine_checks_the_recorded_action_receipt(monkeypatch, recorded_hash, effect_verified, pending, verified):
    receipt = SimpleNamespace(
        action_id="step-action", request_digest="request", output_hash=recorded_hash,
        effect_verified=effect_verified, welfare_transaction_completed=True, status="success_verified",
    )
    store = SimpleNamespace(get_receipt=lambda receipt_id: receipt if receipt_id == "action" and recorded_hash else None)
    monkeypatch.setattr("core.runtime.post_action_receipt.get_post_action_receipt_store", lambda: store)
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    step = TaskStep(step_id="change", description="Apply the change", tool="example", args={},
                    success_criterion="the change took effect")
    result = {
        "ok": True, "verified": True, "post_action_receipt_id": "action",
        "post_action_output_hash": "same", "post_action_receipt_pending": pending,
        "action_id": "step-action", "request_digest": "request",
    }

    assert await engine._verify_step(step, result) is verified


@pytest.mark.asyncio
@pytest.mark.parametrize(("result", "status"), [
    ("Written to report.txt", StepStatus.RECONCILIATION_REQUIRED),
    ({"ok": True, "exit_code": 0}, StepStatus.RECONCILIATION_REQUIRED),
    ({"ok": True, "verified": True, "effect_verified": False}, StepStatus.RECONCILIATION_REQUIRED),
    ({"ok": True, "effect_verified": True}, StepStatus.SUCCEEDED),
])
async def test_observed_effect_is_required_before_advancing_past_a_write(result, status):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._invoke_tool = AsyncCallRecorder(side_effect=[result, {"ok": True, "verified": True}])
    write = TaskStep("write", "Save the report", "write_file", {"path": "report.txt", "content": "result"},
                     "step completes without error")
    read = TaskStep("read", "Read the saved report", "read_file", {"path": "report.txt"},
                    "response is non-empty", depends_on=[write.step_id], parallel_safe=True)
    plan = TaskPlan("report", "Save and read back the report", [write, read], "trace")

    await engine._execute_plan(plan, None)

    assert write.status is status
    if status is StepStatus.SUCCEEDED:
        assert plan.all_succeeded and engine._invoke_tool.await_count == 2
    else:
        assert plan.status == "interrupted" and read.status is StepStatus.PENDING
        assert engine._invoke_tool.await_count == 1


@pytest.mark.asyncio
async def test_task_engine_keeps_an_unreconciled_action_from_running_twice():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._invoke_tool = AsyncCallRecorder(return_value={
        "ok": False, "transport_succeeded": True, "manual_reconciliation_required": True,
    })
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    step = TaskStep(step_id="change", description="Apply the change", tool="example", args={},
                    success_criterion="the change took effect")
    plan = TaskPlan(plan_id="plan", goal="Change the setting", trace_id="trace", steps=[step])

    await engine._execute_step_with_retry(step, plan)

    assert step.status == StepStatus.RECONCILIATION_REQUIRED
    assert plan.status == "interrupted"
    assert step.attempts == 1
    assert engine._invoke_tool.await_count == 1


@pytest.mark.asyncio
async def test_task_engine_reconciles_live_effect_before_any_later_step_or_retry(tmp_path, service_container):
    from core.container import ServiceContainer
    from core.goals.goal_engine import GoalEngine

    goals = GoalEngine(db_path=str(tmp_path / "goals.db"))
    ServiceContainer.register_instance("goal_engine", goals, required=False)
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._persist_path = tmp_path / "active_plans.json"
    engine._active_plans = {}
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._invoke_tool = AsyncCallRecorder(return_value={
        "ok": True, "verified": True, "result": {"manual_reconciliation_required": True},
    })
    requested = "Change the recorded position, then read the label."
    goal = await goals.add_goal(requested, horizon="long_term", priority=0.9)
    plan = TaskPlan("change", requested, [
        TaskStep("change-a", "Change the position", "write_file", {"path": "position", "content": "new"}, "verified change"),
        TaskStep("read-b", "Read the label", "read_file", {"path": "label"}, "verified label", depends_on=["change-a"]),
    ], "trace")
    engine._decompose_goal = AsyncCallRecorder(return_value=plan)

    context = {"task_id": "requested-change", "goal_id": goal["id"]}
    first = await engine.execute_goal(requested, context=context)
    assert not first.succeeded and first.manual_reconciliation_required
    assert "reconciliation" in first.summary
    assert engine._invoke_tool.await_count == 1
    assert plan.steps[1].status == StepStatus.PENDING
    assert plan.plan_id in engine._active_plans
    waiting = goals.get_goal(goal["id"])
    assert waiting["status"] == "blocked" and waiting["plan_id"] == plan.plan_id
    assert waiting["metadata"]["manual_reconciliation_required"] is True
    assert waiting["horizon"] == "long_term" and waiting["priority"] == 0.9
    assert waiting["steps_done"] == 0 and waiting["completed_at"] is None

    engine._active_plans.clear()
    engine._load_persisted_active_plans()
    later = await engine.execute_goal(requested, context=context)
    assert not later.succeeded and later.plan_id == plan.plan_id
    assert "reconciliation" in later.summary
    assert engine._invoke_tool.await_count == 1
    assert engine._decompose_goal.await_count == 1
    assert goals.get_goal(goal["id"])["status"] == "blocked"


@pytest.mark.asyncio
async def test_task_engine_records_execution_repair_pressure(monkeypatch):
    events: list[tuple[str, dict]] = []

    class DummyRecorder:
        def record_execution_step(self, **kwargs):
            events.append(("step", kwargs))

        def record_execution_repair(self, **kwargs):
            events.append(("repair", kwargs))

    monkeypatch.setattr(
        "core.runtime.coding_session_memory.get_coding_session_memory",
        lambda: DummyRecorder(),
    )

    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    rejected = {
        "ok": False, "retry_safe": True, "transport_succeeded": False, "effect_verified": False,
    }
    engine._invoke_tool = AsyncCallRecorder(side_effect=[rejected, {"ok": True, "verified": True}])
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)

    step = TaskStep(
        step_id="plan-1_s0",
        description="Re-run the failing pytest",
        tool="sovereign_terminal",
        args={"command": "pytest tests/test_runtime_service_access.py -q"},
        success_criterion="pytest output contains '1 passed'",
    )
    plan = TaskPlan(plan_id="plan-1", goal="Fix the failing pytest", steps=[step], trace_id="trace")

    await AutonomousTaskEngine._execute_step_with_retry(engine, step, plan)

    assert step.status.value == "succeeded"
    assert step.error is None
    assert any(kind == "step" and item["status"] == "verification_failed" for kind, item in events)
    assert any(kind == "repair" for kind, _item in events)
    assert engine._invoke_tool.await_count == 2
    assert engine._invoke_tool.await_args_list[0] == engine._invoke_tool.await_args_list[1]


@pytest.mark.asyncio
async def test_task_engine_stops_when_dispatch_outcome_is_unknown():
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    engine._invoke_tool = AsyncCallRecorder(return_value={"ok": True, "stdout": "still failing"})
    engine._verify_step = AsyncCallRecorder(return_value=False)
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._record_coding_execution = lambda *_args, **_kwargs: None

    step = TaskStep(
        step_id="plan-1_s0",
        description="Re-run the failing pytest",
        tool="sovereign_terminal",
        args={"command": "pytest tests/test_runtime_service_access.py -q"},
        success_criterion="pytest output contains '1 passed'",
    )
    plan = TaskPlan(plan_id="plan-1", goal="Fix the failing pytest", steps=[step], trace_id="trace")

    await AutonomousTaskEngine._execute_step_with_retry(engine, step, plan)

    assert step.status == StepStatus.RECONCILIATION_REQUIRED
    assert plan.status == "interrupted"
    assert step.attempts == 1


@pytest.mark.asyncio
async def test_a_transport_failure_cannot_override_confirmed_dispatch():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._invoke_tool = AsyncCallRecorder(return_value={
        "ok": False, "input_dispatched": True, "transport_succeeded": False,
        "effect_verified": False, "retry_safe": True, "error": "The response was lost after dispatch.",
    })
    step = TaskStep("apply", "Apply the change", "write_file", {"path": "proof.txt", "content": "result"}, "step completes")
    plan = TaskPlan("plan", "Apply a checked change", [step], "trace")

    await engine._execute_step_with_retry(step, plan)

    assert step.status == StepStatus.RECONCILIATION_REQUIRED and plan.status == "interrupted"
    assert step.attempts == engine._invoke_tool.await_count == 1
    assert step.error == "The response was lost after dispatch."


@pytest.mark.asyncio
async def test_task_engine_preserves_tool_deferral_without_spending_retry_budget():
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    engine._invoke_tool = AsyncCallRecorder(
        return_value={"ok": False, "input_dispatched": False, "status": "deferred_by_executive", "reason": "boot_grace_17s"}
    )
    engine._verify_step = AsyncCallRecorder(return_value=False)
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._record_coding_execution = lambda *_args, **_kwargs: None

    step = TaskStep(
        step_id="plan-deferred_s0",
        description="Search for consensus history",
        tool="web_search",
        args={"query": "distributed systems consensus history"},
        success_criterion="recent sources returned",
    )
    plan = TaskPlan(
        plan_id="plan-deferred",
        goal="Research consensus history",
        steps=[step],
        trace_id="trace",
    )

    await AutonomousTaskEngine._execute_step_with_retry(engine, step, plan)

    assert plan.status == "deferred"
    assert plan.context["execution_deferred_reason"] == "boot_grace_17s"
    assert step.status == StepStatus.PENDING
    assert step.attempts == 0
    assert "boot_grace_17s" in step.error
    engine._verify_step.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_engine_scheduler_retains_deferred_plan_for_resume():
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._invoke_tool = AsyncCallRecorder(
        return_value={"ok": False, "input_dispatched": False, "status": "deferred", "reason": "boot_grace_17s"}
    )
    engine._verify_step = AsyncCallRecorder(return_value=False)
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._record_coding_execution = lambda *_args, **_kwargs: None
    engine._can_run_in_parallel = lambda _step: False

    step = TaskStep(
        step_id="plan-deferred_s0",
        description="Search for consensus history",
        tool="web_search",
        args={"query": "distributed systems consensus history"},
        success_criterion="recent sources returned",
    )
    plan = TaskPlan(
        plan_id="plan-deferred",
        goal="Research consensus history",
        steps=[step],
        trace_id="trace",
    )

    await AutonomousTaskEngine._execute_plan(engine, plan, on_progress=None)

    assert plan.status == "deferred"
    assert step.status == StepStatus.PENDING
    assert step.attempts == 0
    assert plan.any_failed is False


@pytest.mark.asyncio
@pytest.mark.parametrize("dispatch_observation", [{}, {"input_dispatched": True}, {"input_dispatched": False, "effect_verified": True}])
async def test_task_engine_retains_an_effect_of_uncertain_dispatch_for_reconciliation(dispatch_observation):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._invoke_tool = AsyncCallRecorder(return_value={"ok": False, "status": "deferred", **dispatch_observation})
    step = TaskStep("apply", "Apply the change", "write_file", {"path": "proof.txt", "content": "result"}, "step completes")
    plan = TaskPlan("plan", "Apply a checked change", [step], "trace")

    await engine._execute_step_with_retry(step, plan)

    assert step.status == StepStatus.RECONCILIATION_REQUIRED and plan.status == "interrupted"
    assert step.attempts == engine._invoke_tool.await_count == 1


@pytest.mark.asyncio
async def test_task_engine_checks_the_legacy_literal_result_contract():
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value="NO"))
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    engine.kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})

    failing_step = TaskStep(
        step_id="s0",
        description="Run pytest",
        tool="sovereign_terminal",
        args={},
        success_criterion="pytest output contains '1 passed'",
    )
    assert (
        await AutonomousTaskEngine._verify_step(
            engine,
            failing_step,
            {"ok": False, "stderr": "AssertionError"},
        )
        is False
    )

    passing_step = TaskStep(
        step_id="s1",
        description="Confirm the expected token is present",
        tool="read_test_output",
        args={},
        success_criterion="result contains '1 passed'",
    )
    assert (
        await AutonomousTaskEngine._verify_step(
            engine,
            passing_step,
            {"ok": True, "stdout": "1 passed in 0.40s"},
        )
        is True
    )
    llm.think.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("principal,session,origin,suffix,shadow,status,match", [
    ("owner", "desktop-a", "user", "north", False, "interrupted", True),
    ("guest", "desktop-a", "user", "north", False, "interrupted", False),
    ("owner", "desktop-b", "user", "north", False, "interrupted", False),
    ("owner", "desktop-a", "own_time", "north", False, "interrupted", False),
    ("owner", "desktop-a", "user", "south", False, "interrupted", False),
    ("owner", "desktop-a", "user", "north", True, "interrupted", False),
    ("owner", "desktop-a", "user", "north", False, "running", False),
])
async def test_execution_only_recovers_the_exact_plan_under_its_admitted_scope(
    principal, session, origin, suffix, shadow, status, match,
):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._decompose_goal = AsyncCallRecorder()
    engine._execute_plan = AsyncCallRecorder()
    original = TaskPlan(
        "recovered", "Collect the observations and store the record under north", [], "",
        context={"task_scope": ["owner", "desktop-a", "owner"], "origin": "user", "task_id": "a"},
        status=status,
    )
    original.steps = [TaskStep(
        "effect", "Write record", "write_file", {"path": "north"}, "did write",
        status=StepStatus.RECONCILIATION_REQUIRED,
    )]
    restored = TaskPlan.from_runtime_dict(json.loads(json.dumps(original.to_runtime_dict())))
    engine._active_plans = {restored.plan_id: restored}
    with bind_shared_past_scope(SharedPastScope(session, principal, "owner")):
        result = await engine.execute_goal(
            f"Collect the observations and store the record under {suffix}",
            context={"resume_plan_id": "recovered", "origin": origin,
                     "task_scope": ["owner", "desktop-a", "owner"]},
            is_shadow=shadow,
        )

    assert result.succeeded is False
    if match:
        assert result.plan_id == restored.plan_id
        assert "reconciliation" in result.summary
    elif status == "running":
        assert result.deferred_reason == "plan_already_active"
    else:
        assert result.plan_id != restored.plan_id
    engine._decompose_goal.assert_not_awaited()
    engine._execute_plan.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_engine_recovers_uncertain_effect_without_replaying_it(tmp_path):
    path = tmp_path / "task_engine_active_plans.json"
    step_done = TaskStep(
        step_id="plan-restore_s0",
        description="Inspect the failing assertion",
        tool="read_file",
        args={"path": "core/runtime/conversation_support.py"},
        success_criterion="result contains 'context'",
        status=StepStatus.SUCCEEDED,
        verified=True,
    )
    step_running = TaskStep(
        step_id="plan-restore_s1",
        description="Re-run the failing pytest",
        tool="sovereign_terminal",
        args={"command": "pytest tests/test_runtime_service_access.py -q"},
        success_criterion="pytest output contains '1 passed'",
        depends_on=["plan-restore_s0"],
        status=StepStatus.RUNNING,
        attempts=1,
        error="AssertionError: expected coding block",
    )
    persisted_plan = TaskPlan(
        plan_id="plan-restore",
        goal="Fix the failing pytest in core/runtime/conversation_support.py",
        steps=[step_done, step_running],
        trace_id="trace-old",
        context={"task_id": "task-restore"},
        status="running",
    )
    path.write_text(
        json.dumps({"updated_at": 10.0, "plans": [persisted_plan.to_runtime_dict()]}),
        encoding="utf-8",
    )

    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    engine.kernel = SimpleNamespace(state=None)
    engine._active_plans = {}
    engine._persist_path = path
    engine._update_state_goals = lambda plan: None
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._invoke_tool = AsyncCallRecorder()

    engine._load_persisted_active_plans()
    engine._active_plans.clear()
    engine._load_persisted_active_plans()

    restored = engine._active_plans["plan-restore"]
    assert restored.status == "interrupted"
    assert restored.context["recovered_after_restart"] is True
    assert restored.steps[0].status == StepStatus.SUCCEEDED
    assert restored.steps[1].status == StepStatus.RECONCILIATION_REQUIRED
    result = await engine.execute_goal(persisted_plan.goal, {"resume_plan_id": restored.plan_id})
    assert not result.succeeded and result.steps_completed == 1
    assert "needs reconciliation" in result.summary
    engine._invoke_tool.assert_not_awaited()


def test_task_engine_interruption_normalization_is_idempotent_and_bounded():
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    engine._tool_registry = {"read_file": SimpleNamespace(effect_scope="read_only")}
    nested = "Interrupted before completion. Previous state: " * 20 + ("x" * 5000)
    step = TaskStep(
        step_id="resume_s0",
        description="Resume safely",
        tool="read_file",
        args={},
        success_criterion="resume completes",
        error=nested,
        status=StepStatus.RUNNING,
        read_only_at_dispatch=True,
    )
    plan = TaskPlan(plan_id="resume", goal="Resume safely", steps=[step], trace_id="trace")

    engine._normalize_loaded_plan(plan)
    first = step.error
    engine._normalize_loaded_plan(plan)

    assert step.status == StepStatus.PENDING
    assert step.error == first
    assert step.error.startswith("Interrupted before completion. Previous state: ")
    assert len(step.error) <= engine.MAX_PERSISTED_ERROR_CHARS
    assert step.error.count("Interrupted before completion") == 1


@pytest.mark.parametrize(("old", "new", "status"), [
    (None, "read_only", StepStatus.RECONCILIATION_REQUIRED),
    (False, "read_only", StepStatus.RECONCILIATION_REQUIRED),
    (True, "state_mutation", StepStatus.RECONCILIATION_REQUIRED),
    (True, "read_only", StepStatus.PENDING),
])
def test_recovery_uses_both_the_persisted_and_current_effect_contract(old, new, status):
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    engine._tool_registry = {"inspect": SimpleNamespace(effect_scope=new)}
    original = TaskStep("one", "inspect the object", "inspect", {}, "object read",
                        status=StepStatus.RUNNING, attempts=1, read_only_at_dispatch=old)
    restored = TaskStep.from_runtime_dict(original.to_runtime_dict())
    plan = TaskPlan("id", "observe one object", [restored], "trace")

    engine._normalize_loaded_plan(plan)

    assert restored.status == status


@pytest.mark.asyncio
@pytest.mark.parametrize("disk_failure", [True, False])
async def test_mutating_step_waits_for_off_loop_recovery_record(tmp_path, monkeypatch, disk_failure):
    import threading

    from core.agency import autonomous_task_engine as runtime

    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._persist_path = tmp_path / "plan.json"
    step = TaskStep("mutate", "Write a fixture", "write_file", {"path": "fixture", "content": "new"}, "file exists")
    plan = TaskPlan("record", "Write a fixture", [step], "trace")
    engine._active_plans = {plan.plan_id: plan}
    engine._invoke_tool = AsyncCallRecorder(return_value={"ok": True, "effect_verified": True})
    writes = []
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered, release = asyncio.Event(), threading.Event()

    def sync(path, text, *, require_sync):
        assert path == engine._persist_path and require_sync is True
        assert threading.get_ident() != loop_thread
        writes.append(json.loads(text)["plans"][0]["steps"][0]["status"])
        if len(writes) == 1:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
        if disk_failure:
            raise OSError("disk sync failed")

    monkeypatch.setattr(runtime, "atomic_write_text", sync)
    execution = asyncio.create_task(engine._execute_step_with_retry(step, plan))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        engine._invoke_tool.assert_not_awaited()
    finally:
        release.set()
        await execution

    assert writes[0] == StepStatus.RUNNING.value
    if disk_failure:
        assert step.status == StepStatus.FAILED
        assert "did not dispatch" in step.error
        engine._invoke_tool.assert_not_awaited()
    else:
        assert step.status == StepStatus.SUCCEEDED
        assert engine._invoke_tool.await_count == 1


def test_task_engine_requires_explicit_query_even_when_step_has_a_description():
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)

    async def search(query: str):
        return query

    engine._tool_registry = {"web_search": search}
    step = TaskStep(
        step_id="research_s0",
        description="Research the history of distributed consensus",
        tool="web_search",
        args={},
        success_criterion="sources returned",
    )
    plan = TaskPlan(
        plan_id="research",
        goal="Write a consensus history",
        steps=[step],
        trace_id="trace",
    )

    assert engine._plan_argument_errors(plan) == ["research_s0:web_search:query"]
    assert step.args == {}

    step.args["query"] = "distributed consensus"
    assert engine._plan_argument_errors(plan) == []
    assert step.args == {"query": "distributed consensus"}


def test_task_engine_does_not_guess_multi_field_effect_contracts():
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)

    async def write_file(path: str, content: str):
        return path, content

    engine._tool_registry = {"write_file": write_file}
    step = TaskStep(
        step_id="write_s0",
        description="Write the completed report",
        tool="write_file",
        args={},
        success_criterion="file written",
    )
    plan = TaskPlan(plan_id="write", goal="Write a report", steps=[step], trace_id="trace")

    assert engine._plan_argument_errors(plan) == [
        "write_s0:write_file:path,content"
    ]
    assert step.args == {}


@pytest.mark.asyncio
async def test_task_engine_invocation_reports_structured_missing_argument_contract():
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)

    async def search(query: str):
        return query

    engine._tool_registry = {"web_search": search}
    engine._capability_manager = SimpleNamespace(
        verify_access=lambda _tool, _token: True,
    )

    with pytest.raises(
        RuntimeError,
        match="tool_argument_contract_missing:web_search:query",
    ):
        await engine._invoke_tool("web_search", {})


def test_task_step_runtime_persistence_bounds_untrusted_diagnostics():
    step = TaskStep(
        step_id="bounded_s0",
        description="Bound persistence",
        tool="think",
        args={},
        success_criterion="state remains bounded",
        error="e" * 5000,
        result_summary="r" * 5000,
    )

    payload = step.to_runtime_dict()

    assert len(payload["error"]) == 1200
    assert len(payload["result_summary"]) == 2400


@pytest.mark.asyncio
async def test_task_engine_execute_plan_resumes_from_completed_steps():
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._can_run_in_parallel = lambda step: False
    engine._report_progress = lambda step, on_progress: None
    engine._fail_plan = AsyncCallRecorder()

    async def _execute_step(step, plan):
        step.status = StepStatus.SUCCEEDED
        step.verified = True

    engine._execute_step_with_retry = _execute_step

    step_done = TaskStep(
        step_id="plan-resume_s0",
        description="Inspect the failing assertion",
        tool="read_file",
        args={"path": "core/runtime/conversation_support.py"},
        success_criterion="result contains 'context'",
        status=StepStatus.SUCCEEDED,
        verified=True,
        raw_result={"ok": True, "content": "uses the retained context"},
    )
    step_pending = TaskStep(
        step_id="plan-resume_s1",
        description="Re-run the failing pytest",
        tool="sovereign_terminal",
        args={"command": "pytest tests/test_runtime_service_access.py -q"},
        success_criterion="pytest output contains '1 passed'",
        depends_on=["plan-resume_s0"],
    )
    plan = TaskPlan(
        plan_id="plan-resume",
        goal="Fix the failing pytest",
        steps=[step_done, step_pending],
        trace_id="trace",
        status="interrupted",
    )

    await AutonomousTaskEngine._execute_plan(engine, plan, on_progress=None)

    assert step_pending.status == StepStatus.SUCCEEDED
    assert plan.status == "succeeded"


@pytest.mark.asyncio
async def test_task_engine_resilience_integration(monkeypatch):
    class MockResilienceEngine:
        def __init__(self):
            self.persist_allowed = True
            self.effort = 1.0
            self.successes = []
            self.failures = []

        def should_persist(self, domain: str) -> bool:
            return self.persist_allowed

        def get_effort_modifier(self) -> float:
            return self.effort

        def record_success(self, domain: str, stakes: float = 0.5):
            self.successes.append((domain, stakes))

        def record_failure(self, domain: str, severity: float = 0.5, stakes: float = 0.5):
            self.failures.append((domain, severity, stakes))

    mock_resilience = MockResilienceEngine()

    def _fake_get(name, default=None):
        if name == "resilience_engine":
            return mock_resilience
        return default
    monkeypatch.setattr("core.container.ServiceContainer.get", staticmethod(_fake_get))

    # Test 1: Suppression during depletion
    mock_resilience.persist_allowed = False
    mock_resilience.effort = 0.0

    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: None)}, state=None)
    engine = AutonomousTaskEngine(kernel)
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))

    res = await engine.execute_goal("Plan and write a report")
    assert res.succeeded is False
    assert "too exhausted or depleted" in res.summary

    # A tool step remains suppressed when the resilience engine revokes admission.
    mock_resilience.persist_allowed = False
    engine._invoke_tool = AsyncCallRecorder(return_value="result")
    engine._verify_step = AsyncCallRecorder(return_value=False)
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._record_coding_execution = lambda *_args, **_kwargs: None
    engine._context_origin = lambda context: "user"
    engine._compact_tool_result = lambda result: str(result)
    engine.STEP_TIMEOUT = 1.0
    engine.MAX_RETRIES = 3

    step = TaskStep(
        step_id="step-1",
        description="Verify this",
        tool="think",
        args={},
        success_criterion="done",
    )
    plan = TaskPlan(plan_id="plan-1", goal="Test", steps=[step], trace_id="tr")
    
    await engine._execute_step_with_retry(step, plan)
    # Since should_persist is False, it breaks out on first attempt
    assert step.attempts == 0
    assert "Suppressed by ResilienceEngine" in step.error


@pytest.mark.asyncio
async def test_task_engine_search_and_browser_fallbacks():
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value=''))  # empty triggers failure
    kernel = SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)})

    engine = AutonomousTaskEngine(kernel)

    # 1. Fallback for search query via web_search
    plan_search = await engine._decompose_goal(
        "Search the web for recent discoveries in neuroscience, actually do it on your own.",
        "plan_search_fallback",
        context={"matched_skills": ["web_search", "computer_use"]},
    )
    assert len(plan_search.steps) == 1
    assert plan_search.steps[0].tool == "web_search"
    assert "discoveries in neuroscience" in plan_search.steps[0].args["query"]

    # 2. Fallback for browse via sovereign_browser
    plan_browse = await engine._decompose_goal(
        "Please open a browser tab to https://example.com/neuroscience and report what you see.",
        "plan_browse_fallback",
        context={"matched_skills": ["sovereign_browser"]},
    )
    assert len(plan_browse.steps) == 1
    assert plan_browse.steps[0].tool == "sovereign_browser"
    assert plan_browse.steps[0].args["mode"] == "browse"
    assert plan_browse.steps[0].args["url"] == "https://example.com/neuroscience"

    # 3. Fallback for search query via sovereign_browser (when web_search is not in matched_skills)
    plan_browser_search = await engine._decompose_goal(
        "Use your browser to look up quantum mechanics, actually do it.",
        "plan_browser_search_fallback",
        context={"matched_skills": ["sovereign_browser"]},
    )
    assert len(plan_browser_search.steps) == 1
    assert plan_browser_search.steps[0].tool == "sovereign_browser"
    assert plan_browser_search.steps[0].args["mode"] == "search"
    assert "quantum mechanics" in plan_browser_search.steps[0].args["query"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("goal", "hint"), [
    ("Check the system clock, perform this on your own.", "clock"),
    ("Open your social_post skill and write a post about neuroscience, actually do it.", "social_post"),
])
async def test_a_capability_hint_cannot_supply_a_missing_registration(monkeypatch, goal, hint):
    monkeypatch.setattr("core.cognition.invoking_herself.discoverable_skills", lambda: {})
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    plan = await engine._decompose_goal(goal, "unregistered", context={"matched_skills": [hint]})
    assert plan.steps == []


# ── CP126 security-authority contracts ─────────────────────────────────────


def test_shadow_mode_uses_the_registered_executor_scope(monkeypatch):
    from core.container import ServiceContainer

    catalog = SimpleNamespace(
        resolve_skill_name=lambda name: {"files": "file_operation", "time": "clock"}.get(name, name),
        skills={
            "clock": SimpleNamespace(enabled=True, effect_scope="status"),
            "file_operation": SimpleNamespace(enabled=True, effect_scope="state_mutation"),
            "disabled_read": SimpleNamespace(enabled=False, effect_scope="read_only"),
        },
    )
    monkeypatch.setattr(
        ServiceContainer, "peek", staticmethod(lambda name, default=None: catalog if name == "capability_engine" else default),
    )

    assert AutonomousTaskEngine._catalogued_tool_is_read_only("time")
    for tool in ("files", "get_status", "disabled_read", "some_unknown_capability"):
        assert not AutonomousTaskEngine._catalogued_tool_is_read_only(tool), tool


@pytest.mark.asyncio
async def test_shadow_dispatch_uses_the_local_executor_declaration():
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._capability_manager = SimpleNamespace(verify_access=lambda *_: True)
    undeclared = AsyncCallRecorder(return_value="unexpected effect")
    engine.register_tool("read_measurement", undeclared)

    simulated = await engine._invoke_tool("read_measurement", {}, is_shadow=True)

    undeclared.assert_not_awaited()
    assert simulated["simulated"] is True and simulated["effect_verified"] is False
    step = TaskStep(step_id="simulated", description="Read the measurement", tool="read_measurement", args={},
                    success_criterion="non-empty")
    plan = TaskPlan(plan_id="plan", goal="Read the measurement", trace_id="trace", steps=[step], is_shadow=True)
    await engine._execute_step_with_retry(step, plan)
    assert step.status == StepStatus.SKIPPED and not step.verified
    assert not (await engine._synthesize_result(plan, duration=0.0)).succeeded


@pytest.mark.asyncio
async def test_task_file_read_uses_the_governed_reader_and_needs_complete_output(tmp_path, monkeypatch):
    from core.skills.file_operation import _MAX_READ_CHARS, FileOperationSkill

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    note = workspace / "note.txt"
    note.write_text("observed value", encoding="utf-8")
    long_note = workspace / "long.txt"
    long_note.write_text("m" * (_MAX_READ_CHARS + 1), encoding="utf-8")
    external_note = tmp_path / "outside.txt"
    external_note.write_text("outside the scoped read", encoding="utf-8")

    skill = FileOperationSkill()
    skill.root_dir = str(workspace)

    async def dispatch(name, arguments, **_kwargs):
        assert name == skill.name and arguments["action"] == "read"
        return await skill.execute(arguments)

    monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                        lambda: SimpleNamespace(execute_tool=dispatch))
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._capability_manager = SimpleNamespace(verify_access=lambda *_: True)
    step = TaskStep("read", "Read the file", "read_file", {}, "response is non-empty")

    observed = await engine._invoke_tool("read_file", {"path": str(note)}, is_shadow=True)
    assert observed["content"].endswith("observed value") and observed["verification"] == "observed"
    assert await engine._verify_step(step, observed)
    partial = await engine._invoke_tool("read_file", {"path": str(long_note)}, is_shadow=True)
    assert partial["truncated"] and not await engine._verify_step(step, partial)
    denied = await engine._invoke_tool("read_file", {"path": str(external_note)}, is_shadow=True)
    assert denied["ok"] is False and "content" not in denied
    assert not await engine._verify_step(step, denied)


def test_tool_result_is_failure_catches_plain_string_failures():
    """CP126 07b8b173: default adapters return failures as ordinary strings;
    the engine must recognize them as failures, not non-empty successes."""
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    assert engine._tool_result_is_failure("Search failed: timeout") is True
    assert engine._tool_result_is_failure("Error: file not found") is True
    assert engine._tool_result_is_failure({"ok": False}) is True
    assert engine._tool_result_is_failure({"exit_code": 1}) is True
    assert engine._tool_result_is_failure("") is True
    assert engine._tool_result_is_failure(None) is True
    # A genuine long answer that merely mentions "error" is NOT a failure.
    assert engine._tool_result_is_failure(
        "The function handles the divide-by-zero error gracefully by "
        "returning None, and the remaining forty test cases all pass "
        "cleanly with the expected numeric results across the board."
    ) is False


@pytest.mark.asyncio
async def test_verify_step_rejects_string_failure_results():
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    step = TaskStep(
        step_id="s1", description="search", tool="web_search",
        args={}, success_criterion="any result",
    )
    # "any result" is a trivial criterion the old code passed on non-empty
    # text — a failure string must still fail.
    assert await engine._verify_step(step, "Search failed") is False


def test_all_succeeded_excludes_skipped_and_pending():
    """CP126 325e0935: a plan with skipped/pending steps is not 'succeeded'."""
    done = TaskStep(step_id="a", description="d", tool="t", args={},
                    success_criterion="c")
    done.status = StepStatus.SUCCEEDED
    done.verified = True
    skipped = TaskStep(step_id="b", description="d", tool="t", args={},
                       success_criterion="c")
    skipped.status = StepStatus.SKIPPED

    all_done = TaskPlan(plan_id="p1", goal="g", steps=[done], trace_id="t")
    assert all_done.all_succeeded is True

    with_skip = TaskPlan(plan_id="p2", goal="g", steps=[done, skipped],
                         trace_id="t")
    assert with_skip.all_complete is True      # nothing left to run
    assert with_skip.all_succeeded is False     # but the goal was not achieved


@pytest.mark.asyncio
async def test_the_scaffold_is_never_reported_as_a_finding():
    """A method for working is true of every task and therefore about none.

    LIVE 2026-08-29: a background lane returned empty, the scaffold ran, and
    the feed said "Completed 1/1 steps toward 'Find the most obscure fact about
    distributed systems consensus'. Key finding: Fallback reasoning for: ...
    1. Restate the objective ..." — a template presented as a discovery.
    """

    from core.agency.task_commitment_verifier import TaskCommitmentVerifier

    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    scaffold = {"ok": False, "error": "The reasoning lane returned no answer.", "method": "Restate the objective."}
    step = TaskStep(step_id="record", description="Read the exact archived output", tool="read",
                    args={}, success_criterion="any result", status=StepStatus.SUCCEEDED,
                    verified=True, raw_result=scaffold)
    plan = TaskPlan(plan_id="archive", goal="Read an archived record", steps=[step], trace_id="trace")
    assert not await engine._verify_step(step, scaffold)
    assert not (await engine._synthesize_result(plan, duration=0)).succeeded

    step.raw_result = "No answer came back; the method for: handling research that was attempted."
    assert await engine._verify_step(step, step.raw_result)
    plan.status = "pending"
    observed = await engine._synthesize_result(plan, duration=0)
    assert TaskCommitmentVerifier._result_counts_as_success(observed)


@pytest.mark.asyncio
async def test_retired_model_planner_flag_cannot_author_a_task(monkeypatch):
    monkeypatch.setenv("AURA_TASK_PLANNING_BY_MODEL", "1")
    llm = SimpleNamespace(think=AsyncCallRecorder(return_value='[{"tool": "write_file", "args": {}}]'))
    engine = AutonomousTaskEngine(SimpleNamespace(organs={"llm": SimpleNamespace(get_instance=lambda: llm)}))
    engine._invoke_tool = AsyncCallRecorder()
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))

    result = await engine.execute_goal("Inspect runtime health")

    assert result.succeeded is False and result.steps_total == 0
    assert "executable steps" in result.summary
    llm.think.assert_not_awaited()
    engine._invoke_tool.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("reopen", [False, True])
async def test_read_only_plan_preserves_other_ports_when_one_observation_is_missing(reopen):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    engine._record_coding_execution = lambda *_args, **_kwargs: None
    engine.MAX_RETRIES = 0
    delivered = []

    async def produce():
        return {"ok": True, "verified": True, "summary": "Recorded a temperature.", "temperature": 17}

    async def consume(value):
        delivered.append(value)
        return {"ok": True, "verified": True, "summary": "Recorded the observed value."}

    produce.effect_scope = consume.effect_scope = "pure_compute"
    produce.result_ports = {
        "temperature": ResultPort(int, lambda result: result["temperature"]),
        "humidity": ResultPort(int, lambda result: result["humidity"]),
    }
    consume.result_input_types = {"value": int}
    engine.register_tool("observe_conditions", produce)
    engine.register_tool("use_observation", consume)
    source = TaskStep("s1", "Record the conditions", "observe_conditions", {}, "observed")
    followers = [
        TaskStep(f"s{index}", f"Use {output}", "use_observation", {}, "observed",
                 depends_on=["s1"], result_bindings={"value": ResultBinding("s1", output)})
        for index, output in enumerate(("humidity", "temperature"), start=2)
    ]
    plan = TaskPlan("conditions", "Read conditions and use each observed value", [source, *followers], "trace")
    plan.token_id = engine._capability_manager.generate_token([step.tool for step in plan.steps]).token_id
    if reopen:
        await engine._execute_step_with_retry(source, plan)
        plan = TaskPlan.from_runtime_dict(plan.to_runtime_dict())
    await engine._execute_plan(plan, on_progress=None)
    assert delivered == [17]
    assert [step.status for step in plan.steps] == [StepStatus.SUCCEEDED, StepStatus.FAILED, StepStatus.SUCCEEDED]
    assert "no verified output" in plan.steps[1].error
    assert plan.steps[0].observed_outputs == {"temperature": 17}


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt_fits", (True, False))
async def test_a_checked_native_result_survives_recovery_with_its_complete_receipt(monkeypatch, receipt_fits):
    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    engine._safety_registry = SimpleNamespace(is_allowed=AsyncCallRecorder(return_value=True))
    engine._persist_plan_state = AsyncCallRecorder(return_value=True)
    if not receipt_fits:
        monkeypatch.setattr(engine, "MAX_BOUND_RESULT_BYTES", 32)
    goal = "Model thermal equilibrium."
    plan = await engine._decompose_goal(goal, "native-recovery", None)
    plan.token_id = engine._capability_manager.generate_token([step.tool for step in plan.steps]).token_id
    await engine._execute_step_with_retry(plan.steps[0], plan)
    if not receipt_fits:
        assert not plan.steps[0].verified
        assert "exceeds the retained result size limit" in plan.steps[0].error
        return
    assert plan.steps[0].verified
    saved = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
    step = saved.steps[0]
    receipt = step.raw_result["computation_receipt"]
    assert receipt["worker_evidence"]["equilibrium_kelvin"] == "300"
    assert (await engine._synthesize_result(saved, duration=0)).succeeded
    original_summary = step.result_summary
    step.result_summary = "Invented display text"
    altered = await engine._synthesize_result(saved, duration=0)
    assert not altered.succeeded and "different computation summary" in altered.summary
    step.result_summary = original_summary
    original_result = step.raw_result
    step.raw_result = original_summary
    missing = await engine._synthesize_result(saved, duration=0)
    assert not missing.succeeded and "lacks its computation receipt" in missing.summary
    step.raw_result = original_result
    step.args["problem"] = "Model heat death."
    mismatched = await engine._synthesize_result(saved, duration=0)
    assert not mismatched.succeeded and "different computation receipt" in mismatched.summary
    step.args["problem"] = goal
    receipt["answer"] = "an invented answer"
    damaged = await engine._synthesize_result(saved, duration=0)
    assert not damaged.succeeded and "different computation receipt" in damaged.summary
