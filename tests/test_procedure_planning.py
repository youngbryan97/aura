"""Task requirements, rather than input presence, constrain common procedures."""

from dataclasses import replace

import pytest

from core.cognition.procedure import (
    Backend,
    Effect,
    Origin,
    Precondition,
    ProceduralValue,
    ProcedureRegistry,
    Signature,
    compose,
)
from core.cognition.procedure_execution import BackendResult
from core.cognition.procedure_planning import execute_procedure_plan, plan_procedure, plan_procedure_candidates


def _register(registry, name, reads=(), writes=(), *, value=0, backend=Backend.TOOL):
    return registry.register(name, backend, Signature(tuple(reads), tuple(writes)),
        value=ProceduralValue(value_when_it_works=value), origin=Origin(learner="test_fixture"))


def _plan(registry, state, requirements, **kwargs):
    return plan_procedure(registry, state, requirements,
        max_steps=kwargs.pop("max_steps", 8), max_expansions=kwargs.pop("max_expansions", 100), **kwargs)


def test_novel_dependency_composition_is_selected_without_executing():
    registry = ProcedureRegistry()
    unrelated = _register(registry, "high value but unrelated", writes=(Effect("other", "integer"),), value=100)
    fetch = _register(registry, "fetch", reads=(Precondition("source", "string"),),
        writes=(Effect("numbers", "integer_sequence"),))
    total = _register(registry, "total", reads=(Precondition("numbers", "integer_sequence"),),
        writes=(Effect("total", "integer"),), backend=Backend.RLC)
    report = _register(registry, "report", reads=(Precondition("total", "integer"),),
        writes=(Effect("report", "string"),), backend=Backend.MACRO)
    plan = _plan(registry, {"source": "local.csv"}, (Precondition("report", "string"),))
    assert plan.found and plan.procedure_ids == (fetch.procedure_id, total.procedure_id, report.procedure_id)
    assert unrelated.procedure_id not in plan.procedure_ids
    assert plan.expanded == 3
    assert len(registry.procedures()) == 4


def test_scoped_plan_runs_the_reachable_composition_without_loading_unrelated_contracts(monkeypatch):
    registry = ProcedureRegistry()
    measure = _register(registry, "measure", writes=(Effect("width", "integer"),))
    report = _register(registry, "report", reads=(Precondition("width", "integer"),),
                       writes=(Effect("report", "string"),), backend=Backend.MACRO)
    requested = compose(registry, (measure, report), intern=True)
    _register(registry, "unrelated", writes=(Effect("report", "string"),), value=100)

    def unrelated_inventory(**_kwargs):
        pytest.fail("a successful scoped plan need only read its reachable contracts")

    monkeypatch.setattr(registry, "procedures", unrelated_inventory)
    backends = {
        Backend.TOOL: lambda *_: BackendResult({"width": 7}),
        Backend.MACRO: lambda _, state, __: BackendResult({"report": f"{state['width']} metres"}),
    }
    plan = _plan(registry, {}, (Precondition("report", "string"),),
                 eligible=(requested.procedure_id,), backends=backends)
    assert plan.procedure_ids == (requested.procedure_id,)
    observed = execute_procedure_plan(registry, plan, {}, backends=backends, closed_types=True)
    assert observed.completed
    assert observed.execution.resulting_state["report"] == "7 metres"
    assert [step.procedure_id for step in observed.execution.steps] == [measure.procedure_id, report.procedure_id]


def test_constant_goal_rejects_a_more_valuable_opposite_effect():
    registry = ProcedureRegistry()
    _register(registry, "disable", writes=(Effect("enabled", "boolean", False),), value=100)
    enable = _register(registry, "enable", writes=(Effect("enabled", "boolean", True),))
    plan = _plan(registry, {"enabled": False}, (Precondition("enabled", "boolean", True),))
    assert plan.procedure_ids == (enable.procedure_id,)


def test_concrete_output_type_refines_the_composition_port():
    registry = ProcedureRegistry()
    measure = _register(registry, "measure", writes=(Effect("value", "number", 2),))
    count = _register(registry, "count", reads=(Precondition("value", "integer"),),
        writes=(Effect("answer", "integer"),), backend=Backend.RLC)
    plan = _plan(registry, {}, (Precondition("answer", "integer", 3),))
    assert plan.procedure_ids == (measure.procedure_id, count.procedure_id)
    assert count.signature.follows(measure.signature)
    result = execute_procedure_plan(registry, plan, {}, backends={
        Backend.TOOL: lambda p, s, c: BackendResult({"value": 2}),
        Backend.RLC: lambda p, s, c: BackendResult({"answer": s["value"] + 1}),
    })
    assert result.completed


def test_nested_typed_constants_cannot_authorize_each_other():
    registry = ProcedureRegistry()
    measure = _register(registry, "measure", writes=(Effect("value", "mapping", {"ready": 1}),))
    consume = _register(registry, "consume", reads=(Precondition("value", "mapping", {"ready": True}),),
        writes=(Effect("answer", "integer"),), backend=Backend.RLC)
    requirement = Precondition("answer", "integer")
    assert not _plan(registry, {}, (requirement,)).found
    assert not consume.signature.follows(measure.signature)
    with pytest.raises(ValueError, match="cannot meet"):
        compose(registry, (measure, consume))
    plan = _plan(registry, {}, (Precondition("value", "mapping"),))
    run = execute_procedure_plan(registry, plan, {}, backends={
        Backend.TOOL: lambda p, s, c: BackendResult({"value": {"ready": True}}),
    })
    assert not run.completed and not run.requirements_met


def test_computed_output_is_not_a_prediction_of_its_exact_value():
    registry = ProcedureRegistry()
    procedure = _register(registry, "compute", writes=(Effect("answer", "integer"),))
    plan = _plan(registry, {}, (Precondition("answer", "integer", 42),))
    assert plan.found and plan.reason == "value_observation_required"
    assert plan.value_obligations == ((procedure.procedure_id, plan.requirements[0]),)
    for actual in (7, 42):
        run = execute_procedure_plan(registry, plan, {}, backends={
            Backend.TOOL: lambda p, s, c, actual=actual: BackendResult({"answer": actual}),
        })
        assert run.execution.completed
        assert run.completed is (actual == 42)
    assert registry.get(procedure.procedure_id).value.uses == 0


def test_computed_intermediate_is_observed_before_dependent_backend_executes():
    registry = ProcedureRegistry()
    first = _register(registry, "measure", writes=(Effect("x", "integer"),))
    second = _register(registry, "requires measured four", reads=(Precondition("x", "integer", 4),),
        writes=(Effect("answer", "integer"),), backend=Backend.RLC)
    plan = _plan(registry, {}, (Precondition("answer", "integer", 8),))
    assert plan.procedure_ids == (first.procedure_id, second.procedure_id)
    assert len(plan.value_obligations) == 2
    for actual in (3, 4):
        calls = []
        def compute(p, s, c, calls=calls):
            calls.append(s["x"])
            return BackendResult({"answer": 2 * s["x"]})
        run = execute_procedure_plan(registry, plan, {}, backends={
            Backend.TOOL: lambda p, s, c, actual=actual: BackendResult({"x": actual}), Backend.RLC: compute,
        })
        assert run.completed is (actual == 4)
        assert calls == ([4] if actual == 4 else [])


def test_impossible_constant_and_type_constraints_do_not_become_speculation():
    registry = ProcedureRegistry()
    _register(registry, "compute", writes=(Effect("answer", "integer"),))
    for goal in (
        (Precondition("answer", "integer", 1), Precondition("answer", "integer", 2)),
        (Precondition("answer", "any", "word"),),
        (Precondition("answer", "boolean", False),),
        (Precondition("answer", "integer", negated=True),),
    ):
        assert not _plan(registry, {}, goal).found


@pytest.mark.parametrize("produced,required,value", [
    ("integer", "number", 7), ("integer_sequence", "sequence", (2, 3)),
])
def test_structural_subtype_crosses_backend_boundary(produced, required, value):
    registry = ProcedureRegistry()
    first = _register(registry, "produce", writes=(Effect("x", produced),))
    second = _register(registry, "consume", reads=(Precondition("x", required),),
        writes=(Effect("answer", "string"),), backend=Backend.MACRO)
    plan = _plan(registry, {}, (Precondition("answer", "string", "observed"),))
    assert plan.procedure_ids == (first.procedure_id, second.procedure_id)
    result = execute_procedure_plan(registry, plan, {}, backends={
        Backend.TOOL: lambda p, s, c: BackendResult({"x": value}),
        Backend.MACRO: lambda p, s, c: BackendResult({"answer": "observed"}),
    })
    assert result.completed


@pytest.mark.parametrize("produced,required", [
    ("number", "integer"), ("sequence", "integer_sequence"),
    ("boolean", "number"), ("string", "sequence"),
])
def test_subtyping_does_not_invent_a_downcast(produced, required):
    registry = ProcedureRegistry()
    _register(registry, "produce", writes=(Effect("x", produced),))
    _register(registry, "consume", reads=(Precondition("x", required),),
        writes=(Effect("answer", "string"),))
    assert not _plan(registry, {}, (Precondition("answer", "string"),)).found


def test_task_identity_prevents_type_matched_semantic_substitution():
    registry = ProcedureRegistry()
    reads, writes = (Precondition("x", "integer"),), (Effect("answer", "integer"),)
    intended = _register(registry, "intended", reads, writes)
    _register(registry, "different computation", reads, writes, value=100)
    plan = _plan(registry, {"x": 5}, (Precondition("answer", "integer"),),
        eligible=(intended.procedure_id,))
    assert plan.procedure_ids == (intended.procedure_id,)
    assert not _plan(registry, {"x": 5}, plan.requirements, eligible=()).found


def test_all_preconditions_and_preserved_goals_must_hold():
    registry = ProcedureRegistry()
    _register(registry, "unsafe shortcut", writes=(Effect("answer", "integer"), Effect("keep", "boolean", False)))
    _register(registry, "missing input", reads=(Precondition("missing", "integer"),),
        writes=(Effect("answer", "integer"),))
    goal = (Precondition("answer", "integer"), Precondition("keep", "boolean", True))
    assert not _plan(registry, {"keep": True}, goal).found


def test_contradictory_constant_dependency_is_not_inferred_from_type():
    registry = ProcedureRegistry()
    _register(registry, "wrong constant", writes=(Effect("x", "integer", 3),))
    _register(registry, "needs four", reads=(Precondition("x", "integer", 4),),
        writes=(Effect("answer", "integer"),))
    assert not _plan(registry, {}, (Precondition("answer", "integer"),)).found


@pytest.mark.parametrize("checks", [
    (Precondition("port", "integer", 0), Precondition("port", "integer", 1)),
    (Precondition("port", "boolean", True), Precondition("port", "any", negated=True)),
    (Precondition("port", "integer"), Precondition("port", "string")),
])
def test_incompatible_goal_never_looks_like_unobserved_input(checks):
    registry = ProcedureRegistry()
    _register(registry, "producer", writes=(Effect("port"),), value=100)
    plan = _plan(registry, {}, checks, max_expansions=1)
    assert not plan.found
    assert plan.reason == "contradictory_requirements"
    assert plan.expanded == 0
    assert not plan.requirements_without_provider()
    assert set(plan.conflicting_requirements) == set(checks)


def test_conflicting_goal_names_only_the_required_constraints_independently_of_order():
    registry = ProcedureRegistry()
    left = Precondition("capacity", "integer", 2)
    right = Precondition("capacity", "integer", 3)
    extra = Precondition("capacity", "number")
    unrelated = Precondition("another_requirement", "string")
    requirements = (left, unrelated, extra, right)
    search = plan_procedure_candidates(
        registry, {}, requirements, max_steps=1, max_expansions=1, max_plans=1,
    )
    plan = _plan(registry, {}, requirements[::-1])

    assert search.complete and not search.plans and search.expanded == 0
    assert search.conflicting_requirements == plan.conflicting_requirements == (left, right)
    for requirement in search.conflicting_requirements:
        assert _plan(registry, {"capacity": requirement.equals}, (requirement,)).found


def test_negated_requirements_respect_observed_false_and_absence():
    registry = ProcedureRegistry()
    inactive = Precondition("port", "any", equals="unused annotation", negated=True)
    # False is a valid boolean observation and simultaneously absent to the
    # ordinary presence check. The annotation on the absence test is unused.
    disabled = Precondition("port", "boolean", False)
    producer = _register(registry, "deactivate", writes=(Effect("port", "boolean", False),))
    plan = _plan(registry, {}, (inactive, disabled))
    assert plan.procedure_ids == (producer.procedure_id,)
    assert execute_procedure_plan(registry, plan, {}, backends={
        Backend.TOOL: lambda *_: BackendResult({"port": False}),
    }).completed


def test_composition_refutes_a_shared_computed_value_with_no_possible_witness():
    registry = ProcedureRegistry()
    measured = _register(registry, "measure", writes=(Effect("sample", "integer"),))
    first = _register(registry, "first", reads=(Precondition("sample", "integer", 1),),
                      writes=(Effect("first_done", "boolean", True),))
    second = _register(registry, "second",
                       reads=(Precondition("sample", "integer", 2), Precondition("first_done", "boolean", True)),
                       writes=(Effect("second_done", "boolean", True),))
    with pytest.raises(ValueError, match="one output to satisfy incompatible reads"):
        compose(registry, (measured, first, second))
    required = (Precondition("second_done", "boolean", True),)
    eligible = (measured.procedure_id, first.procedure_id, second.procedure_id)
    assert not _plan(registry, {}, required, eligible=eligible, max_steps=3).found
    repeated = _plan(registry, {}, required, eligible=eligible)
    assert repeated.procedure_ids == (measured.procedure_id, first.procedure_id, measured.procedure_id, second.procedure_id)
    observations = iter((1, 2))

    def execute(procedure, _state, _context):
        if procedure == measured:
            return BackendResult({"sample": next(observations)})
        return BackendResult({procedure.signature.effects[0].key: True})

    assert execute_procedure_plan(registry, repeated, {}, backends={Backend.TOOL: execute}).completed

    refresh = _register(registry, "refresh", writes=(Effect("sample", "integer", 2),))
    assert compose(registry, (measured, first, refresh, second)).parts == (
        measured.procedure_id, first.procedure_id, refresh.procedure_id, second.procedure_id,
    )


def test_connection_checks_every_written_input_before_declaring_a_procedure_edge():
    first = Signature(effects=(Effect("primary", "boolean", True), Effect("required", "boolean", False)))
    second = Signature(preconditions=(Precondition("primary", "boolean", True),
                                      Precondition("required", "boolean", True)))
    assert not second.follows(first)


def test_false_can_be_a_required_and_observed_boolean():
    registry = ProcedureRegistry()
    off = _register(registry, "off", writes=(Effect("flag", "boolean", False),))
    plan = _plan(registry, {}, (Precondition("flag", "boolean", False),))
    run = execute_procedure_plan(registry, plan, {}, backends={
        Backend.TOOL: lambda p, s, c: BackendResult({"flag": False}),
    })
    assert run.completed and run.execution.steps[0].procedure_id == off.procedure_id


def test_cycles_terminate_and_resource_exhaustion_is_distinct_from_no_plan():
    registry = ProcedureRegistry()
    from_b = _register(registry, "a from b", (Precondition("b", "integer"),), (Effect("a", "integer"),))
    from_a = _register(registry, "b from a", (Precondition("a", "integer"),), (Effect("b", "integer"),))
    goal = (Precondition("a", "integer"),)
    blocked = _plan(registry, {}, goal)
    assert blocked.reason == "no_dependency_plan"
    loop, = blocked.frontier
    assert loop.reason == "circular_predecessor"
    assert loop.procedure_ids == (from_a.procedure_id, from_b.procedure_id)
    assert loop.obstructions[0].requirement == goal[0]
    assert blocked.shared_provider_gaps() == ()
    assert _plan(registry, {"b": 4}, goal).procedure_ids == (from_b.procedure_id,)
    assert _plan(registry, {}, goal, max_steps=1).reason == "depth_limit"
    assert _plan(registry, {}, goal, max_expansions=1).reason == "expansion_limit"


def test_already_satisfied_goal_is_rechecked_against_execution_state():
    registry = ProcedureRegistry()
    plan = _plan(registry, {"answer": 3}, (Precondition("answer", "integer"),))
    assert plan.reason == "already_satisfied"
    assert execute_procedure_plan(registry, plan, {"answer": 4}, backends={}).completed
    assert not execute_procedure_plan(registry, plan, {}, backends={}).completed


def test_owned_search_finds_a_producer_for_a_prefilled_but_unowned_dependency():
    from core.runtime.evidence_ancestry import MODEL_ROOT

    registry = ProcedureRegistry()
    measure = _register(
        registry, "read the measurement", (Precondition("record", "integer"),),
        (Effect("measurement", "integer"),),
    )
    compute = _register(
        registry, "sum two readings", (Precondition("measurement", "integer"),),
        (Effect("result", "integer"),), backend=Backend.FLOOR,
    )
    initial = {"record": 7, "measurement": 900, "result": 1800}
    goal = (Precondition("result", "integer"),)
    source = frozenset({"readings:admitted"})
    roots = {"record": source, "measurement": frozenset({MODEL_ROOT}), "result": frozenset({MODEL_ROOT})}
    plan = _plan(registry, initial, goal, state_sources=roots, require_owned_inputs=True)
    assert plan.procedure_ids == (measure.procedure_id, compute.procedure_id)
    assert _plan(registry, initial, goal).reason == "already_satisfied"
    measured = []

    def read(_procedure, state, _context):
        measured.append("measure")
        return BackendResult({"measurement": state["record"]})

    def calculate(_procedure, state, _context):
        measured.append("calculate")
        return BackendResult({"result": 2 * state["measurement"]})

    backends = {Backend.TOOL: read, Backend.FLOOR: calculate}
    no_custody = execute_procedure_plan(registry, plan, initial, backends=backends)
    assert not no_custody.completed and not measured
    result = execute_procedure_plan(registry, plan, initial, backends=backends, state_sources=roots)
    assert result.completed and measured == ["measure", "calculate"]
    assert result.execution.resulting_state["result"] == 14
    assert result.execution.state_sources["result"] == source


def test_owned_frontier_distinguishes_uncorroborated_unknown_and_refuting_inputs():
    from core.cognition.procedure_planning import plan_procedure_candidates
    from core.runtime.evidence_ancestry import MODEL_ROOT, UNKNOWN_ROOT

    registry = ProcedureRegistry()
    requirement = Precondition("cycles", "integer", 5)
    good = {"cycles": frozenset({"sensor:counter"})}

    def search(state, sources):
        return plan_procedure_candidates(
            registry, state, (requirement,), max_steps=1, max_expansions=1, max_plans=1,
            state_sources=sources, require_owned_inputs=True,
        )

    missing = search({}, good)
    assert missing.frontier[0].obstructions[0].state == "unobserved"
    assert missing.missing_observations() == (requirement,)
    for roots in (frozenset(), frozenset({MODEL_ROOT}), frozenset({UNKNOWN_ROOT})):
        unsupported = search({"cycles": 5}, {"cycles": roots})
        assert not unsupported.plans
        assert unsupported.frontier[0].obstructions[0].state == "unowned"
        assert unsupported.missing_observations() == (requirement,)
    contradiction = search({"cycles": 4}, good)
    assert contradiction.frontier[0].obstructions[0].state == "incompatible"
    assert not contradiction.missing_observations()
    observed, = search({"cycles": 5}, good).plans
    assert observed.reason == "already_satisfied"
    assert not execute_procedure_plan(registry, observed, {"cycles": 5}, backends={}).completed


def test_owned_negative_requirement_needs_an_observation_of_absence():
    registry = ProcedureRegistry()
    goal = (Precondition("object", "string", negated=True),)
    initial = {"object": None}
    assert not _plan(registry, initial, goal, require_owned_inputs=True).found
    roots = {"object": frozenset({"survey:sealed"})}
    plan = _plan(registry, initial, goal, state_sources=roots, require_owned_inputs=True)
    assert plan.reason == "already_satisfied"
    assert execute_procedure_plan(registry, plan, initial, backends={}, state_sources=roots).completed


def test_owned_procedure_chain_delegates_only_declared_inputs_and_retains_actual_writers(tmp_path):
    from core.runtime.evidence_ancestry import MODEL_ROOT

    registry = ProcedureRegistry()
    source = tmp_path / "readings.txt"
    source.write_text("4\n7\n")
    fetch = _register(registry, "read observations", (Precondition("source", "string"),),
                      (Effect("observations", "integer_sequence"),))
    summarize = _register(registry, "sum observations", (Precondition("observations", "integer_sequence"),),
                          (Effect("answer", "integer"),), backend=Backend.FLOOR)
    initial = {"source": str(source), "private": "outside the delegated task"}
    task = (Precondition("answer", "integer", 11),)
    plan = _plan(registry, initial, task)
    executed = []

    def read(procedure, state, _context):
        executed.append(procedure.procedure_id)
        assert tuple(state) == ("source",)
        assert state["source"] == str(source)
        return BackendResult({"observations": [int(line) for line in source.read_text().splitlines()]})

    def sum_values(procedure, state, _context):
        executed.append(procedure.procedure_id)
        return BackendResult({"answer": sum(state["observations"])})

    backends = {Backend.TOOL: read, Backend.FLOOR: sum_values}
    owned = {"source": frozenset({"owner-observation"}), "private": frozenset({MODEL_ROOT})}
    run = execute_procedure_plan(registry, plan, initial, backends=backends, state_sources=owned,
                                 closed_types=True, require_owned_inputs=True)
    assert run.completed and executed == [fetch.procedure_id, summarize.procedure_id]
    first, second = run.execution.steps
    assert first.state_reads == ("source",) and not first.input_writers
    assert second.state_reads == ("observations",)
    assert second.input_writers == (("observations", first.event_id),) and first.event_id
    assert run.execution.state_sources["answer"] == owned["source"]

    executed.clear()
    unowned = execute_procedure_plan(registry, plan, initial, backends=backends, require_owned_inputs=True)
    assert not unowned.completed and not executed

    def reach_for_private(_procedure, state, _context):
        state.get("private")
        pytest.fail("backend read state outside its delegation")

    backends[Backend.FLOOR] = reach_for_private
    refused = execute_procedure_plan(registry, plan, initial, backends=backends, state_sources=owned,
                                     require_owned_inputs=True)
    assert not refused.completed and "answer" not in refused.execution.resulting_state
    assert "outside the delegated contract" in refused.execution.steps[-1].error

    prefilled = {"answer": 11}
    already = _plan(registry, prefilled, task)
    assert not execute_procedure_plan(registry, already, prefilled, backends={},
                                      require_owned_inputs=True).completed


def test_a_cycle_seed_can_bypass_an_apparently_shared_missing_provider():
    registry = ProcedureRegistry()
    goal = Precondition("result", "integer")
    calibration = Precondition("calibration", "integer")
    seed = Precondition("seed", "integer")
    _register(registry, "derive by calibration", reads=(calibration,),
              writes=(Effect(goal.key, goal.kind),))
    use_seed = _register(registry, "derive by seed", reads=(seed,),
                         writes=(Effect(goal.key, goal.kind),))
    _register(registry, "recover seed from result", reads=(goal,),
              writes=(Effect(seed.key, seed.kind),))

    unresolved = _plan(registry, {}, (goal,), max_steps=4, max_expansions=10)
    assert not unresolved.found
    assert unresolved.requirements_without_provider() == (calibration,)
    assert unresolved.frontier_truncated
    assert unresolved.shared_provider_gaps() == ()

    grounded = _plan(registry, {seed.key: 7}, (goal,), max_steps=4, max_expansions=10)
    assert grounded.found and grounded.procedure_ids == (use_seed.procedure_id,)


def test_registry_refresh_supplies_recently_learned_procedures():
    registry = ProcedureRegistry()
    registry.keep_current_with(lambda: _register(registry, "new", writes=(Effect("answer", "integer"),)))
    assert _plan(registry, {}, (Precondition("answer", "integer"),)).found


def test_identity_bound_runtime_does_not_refresh_unrelated_learners():
    registry = ProcedureRegistry()
    p = _register(registry, "known", writes=(Effect("answer", "integer"),))
    registry.keep_current_with(lambda: pytest.fail("unrelated learner refresh"))
    assert _plan(registry, {}, (Precondition("answer", "integer"),), eligible=(p.procedure_id,)).found


@pytest.mark.parametrize("failure", ["partial", "exception"])
def test_unavailable_learner_does_not_establish_a_missing_provider(failure):
    now = 0.0
    registry = ProcedureRegistry(clock=lambda: now)
    answer = Precondition("answer", "integer")
    reading = Precondition("reading", "integer")
    local = _register(registry, "local", writes=(Effect("reading", "integer"),))

    def refresh():
        if now == 0.0 and failure == "exception":
            raise OSError("learner unavailable")
        return {"missing": ("learner",) if now == 0.0 else ()}

    registry.keep_current_with(refresh)
    stale = _plan(registry, {}, (answer,), eligible=(local.procedure_id,))
    assert stale.inventory_status == "stale" and stale.shared_provider_gaps() is None
    partial = _plan(registry, {}, (answer,))
    assert partial.inventory_status == "partial" and partial.shared_provider_gaps() is None
    assert _plan(registry, {}, (reading,)).found
    now = 31.0
    ready = _plan(registry, {}, (answer,))
    assert ready.inventory_status == "current" and ready.shared_provider_gaps() == (answer,)


def test_refresh_in_progress_cannot_establish_a_missing_provider():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    registry = ProcedureRegistry()
    begun, release = Event(), Event()
    answer = Precondition("answer", "integer")

    def refresh():
        begun.set()
        if release.wait(5):
            _register(registry, "imported", writes=(Effect("answer", "integer"),))

    registry.keep_current_with(refresh)
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(_plan, registry, {}, (answer,))
        try:
            assert begun.wait(5)
            partial = _plan(registry, {}, (answer,))
            assert partial.inventory_status == "refreshing" and partial.shared_provider_gaps() is None
        finally:
            release.set()
        assert pending.result(timeout=5).found


def test_inventory_change_during_planning_invalidates_missing_provider_evidence(monkeypatch):
    registry = ProcedureRegistry()
    answer = Precondition("answer", "integer")
    procedures = registry.procedures

    def concurrent_registration():
        current = procedures()
        _register(registry, "just learned", writes=(Effect("answer", "integer"),))
        return current

    with monkeypatch.context() as patch:
        patch.setattr(registry, "procedures", concurrent_registration)
        unsettled = _plan(registry, {}, (answer,))
        assert unsettled.inventory_status == "changed" and unsettled.shared_provider_gaps() is None
    assert _plan(registry, {}, (answer,)).found


def test_goal_execution_does_not_turn_completion_into_correctness_or_repeat_registration():
    registry = ProcedureRegistry()
    first = _register(registry, "source", writes=(Effect("x", "integer"),))
    last = _register(registry, "double", (Precondition("x", "integer"),), (Effect("answer", "integer"),))
    plan = _plan(registry, {}, (Precondition("answer", "integer"),))
    def backend(p, s, c):
        return BackendResult({"x": 3} if p.procedure_id == first.procedure_id else {"answer": s["x"] * 2})
    one = execute_procedure_plan(registry, plan, {}, backends={Backend.TOOL: backend})
    two = execute_procedure_plan(registry, plan, {}, backends={Backend.TOOL: backend})
    assert one.completed and two.completed
    assert two.execution.resulting_state["answer"] == 6
    assert one.execution.procedure_id == two.execution.procedure_id
    assert len(registry.procedures()) == 3
    assert registry.get(last.procedure_id).value.uses == 0


def test_failed_or_retired_plan_never_runs_or_claims_success(monkeypatch):
    registry = ProcedureRegistry()
    p = _register(registry, "run", writes=(Effect("answer", "integer"),))
    plan = _plan(registry, {}, (Precondition("answer", "integer"),))
    calls = []
    failed = replace(plan, found=False)
    assert not execute_procedure_plan(registry, failed, {}, backends={}).completed
    monkeypatch.setattr(registry, "get", lambda _: replace(p, retired=True))
    with pytest.raises(ValueError, match="no longer available"):
        execute_procedure_plan(registry, plan, {}, backends={Backend.TOOL: lambda *args: calls.append(1)})
    assert calls == []


@pytest.mark.parametrize("interned", [False, True])
def test_plan_cannot_dispatch_a_colliding_registration(interned):
    from core.reasoning.procedure_value import plan_action_key

    source, other = ProcedureRegistry(), ProcedureRegistry()
    writes = (Effect("enabled", "boolean"),)
    signature = Signature((), writes)
    goal = (Precondition("enabled", "boolean", True),)
    if interned:
        intended = source.intern("enable", "a" * 64, "enable", Backend.TOOL, signature)
        replacement = other.intern("enable", "b" * 64, "enable", Backend.TOOL, signature)
    else:
        intended = _register(source, "enable", writes=writes)
        replacement = _register(other, "disable", writes=writes)
    plan = _plan(source, {}, goal)
    assert plan.procedure_ids == (intended.procedure_id,) == (replacement.procedure_id,)
    calls = []

    def backend(procedure, state, context):
        calls.append(procedure.name)
        return BackendResult({"enabled": True})

    with pytest.raises(ValueError, match="contract changed"):
        execute_procedure_plan(other, plan, {}, backends={Backend.TOOL: backend})
    if interned:
        with pytest.raises(ValueError, match="contract changed"):
            plan_action_key(other, plan)
    assert calls == []
    assert execute_procedure_plan(source, plan, {}, backends={Backend.TOOL: backend}).completed
    assert calls == ["enable"]


def test_plan_can_reuse_the_same_executable_contract_in_another_registry():
    from core.reasoning.procedure_value import plan_action_key

    source, other = ProcedureRegistry(), ProcedureRegistry()
    signature = Signature((), (Effect("answer", "integer"),))
    for registry in (source, other):
        registry.intern("compute", "a" * 64, "compute", Backend.TOOL, signature)
    plan = _plan(source, {}, (Precondition("answer", "integer", 7),))
    assert plan_action_key(source, plan) == plan_action_key(other, plan)
    assert execute_procedure_plan(other, plan, {}, backends={
        Backend.TOOL: lambda *args: BackendResult({"answer": 7}),
    }).completed


def test_backend_failure_and_stale_state_are_not_successful_goals():
    registry = ProcedureRegistry()
    _register(registry, "run", reads=(Precondition("x", "integer"),), writes=(Effect("answer", "integer"),))
    plan = _plan(registry, {"x": 1}, (Precondition("answer", "integer"),))
    def backend(*args):
        raise RuntimeError("failed computation")
    run = execute_procedure_plan(registry, plan, {"x": 1, "answer": 99}, backends={Backend.TOOL: backend})
    assert run.requirements_met and not run.completed


@pytest.mark.parametrize("limits", [{"max_steps": -1}, {"max_steps": True}, {"max_expansions": 0}])
def test_invalid_bounds_are_not_interpreted_as_search(limits):
    with pytest.raises(ValueError):
        _plan(ProcedureRegistry(), {}, (Precondition("answer"),), **limits)


def test_empty_goal_is_not_evidence_of_task_completion():
    with pytest.raises(ValueError, match="nonempty"):
        _plan(ProcedureRegistry(), {}, ())


def test_task_goal_invariant_is_executable():
    from core.cognition.procedure_planning import _goal_bound_reuse_holds

    assert _goal_bound_reuse_holds() == ()


def test_constant_identity_preserves_list_tuple_distinctions_in_search():
    from core.cognition.procedure_planning import _canonical

    requirements = (Precondition("x", "sequence", [1]), Precondition("x", "sequence", (1,)))
    assert len(_canonical(requirements)) == 2
    registry = ProcedureRegistry()
    _register(registry, "list", writes=(Effect("x", "sequence", [1]),))
    assert not _plan(registry, {}, requirements).found


@pytest.mark.parametrize("seed", range(20))
def test_dependency_search_matches_exhaustive_constant_effect_plans(seed):
    import random
    from itertools import product

    rng = random.Random(seed)
    registry = ProcedureRegistry()
    keys = ("a", "b", "c")
    parts = []
    for index in range(5):
        reads = tuple(Precondition(key, "boolean", bool(rng.randrange(2)))
            for key in keys if rng.random() < .5)
        writes = tuple(Effect(key, "boolean", bool(rng.randrange(2)))
            for key in keys if rng.random() < .5)
        parts.append(_register(registry, str(index), reads, writes))
    state = {key: bool(rng.randrange(2)) for key in keys}
    goal = tuple(Precondition(key, "boolean", bool(rng.randrange(2))) for key in keys)
    expected = None
    for length in range(4):
        for path in product(parts, repeat=length):
            current = dict(state)
            for part in path:
                if not part.signature.matches(current):
                    break
                current.update({effect.key: effect.value for effect in part.signature.effects})
            else:
                if all(item.satisfied_by(current) for item in goal):
                    expected = length
                    break
        if expected is not None:
            break
    plan = _plan(registry, state, goal, max_steps=3, max_expansions=5000)
    assert plan.found == (expected is not None)
    if plan.found:
        assert len(plan.procedure_ids) == expected
        run = execute_procedure_plan(registry, plan, state, backends={
            Backend.TOOL: lambda p, s, c: BackendResult({e.key: e.value for e in p.signature.effects}),
        })
        assert run.completed


@pytest.mark.parametrize("origin,destination", [
    ("document:staged", "document:published"),
    ("reservation:tentative", "reservation:confirmed"),
])
def test_planning_and_binding_share_explicit_absence(origin, destination):
    from core.cognition.semantic_argument_options import EffectForecast, RequestedEffects

    registry = ProcedureRegistry()
    initial = {origin: "ref-17", destination: None}
    origin_gone = Precondition(origin, "string", negated=True)
    requirements = (origin_gone, Precondition(destination, "string", "ref-17"))
    original = Precondition(origin, "string", "ref-17")
    copy = _register(
        registry, "copy", (original,), (Effect(destination, "string", "ref-17"),), value=20,
    )
    transfer = _register(
        registry, "transfer", (original,),
        (Effect(origin, "string", absent=True), Effect(destination, "string", "ref-17")),
    )
    finish = _register(
        registry, "check downstream", requirements, (Effect("checked", "boolean", True),),
    )
    goal = RequestedEffects(required=requirements)
    assert EffectForecast(transfer.signature).satisfies(goal, initial)
    assert not EffectForecast(copy.signature, unchanged={origin}).satisfies(goal, initial)
    assert transfer.signature.apply(initial) == {origin: None, destination: "ref-17"}

    plan = plan_procedure(
        registry, initial, (Precondition("checked", "boolean", True),), max_steps=2, max_expansions=10,
    )
    assert plan.procedure_ids == (transfer.procedure_id, finish.procedure_id)
    assert not plan.value_obligations

    called = []

    def execute(procedure, state, _context):
        called.append(procedure.procedure_id)
        if procedure == transfer:
            return BackendResult({origin: None, destination: state[origin]})
        assert state[origin] is None
        return BackendResult({"checked": True})

    ran = execute_procedure_plan(registry, plan, initial, backends={Backend.TOOL: execute})
    assert ran.completed and called == list(plan.procedure_ids)

    for invalid in ({destination: "ref-17"}, {origin: False, destination: "ref-17"}):
        rejected = execute_procedure_plan(
            registry, plan, initial, backends={Backend.TOOL: lambda *_: BackendResult(invalid)},
        )
        assert not rejected.completed
        assert rejected.execution.resulting_state == initial
        assert len(rejected.execution.steps) == 1


def test_a_computed_forecast_discards_the_stale_value_without_claiming_absence():
    from core.cognition.semantic_argument_options import EffectForecast, RequestedEffects

    signature = Signature(effects=(Effect("setting"),))
    before = {"setting": "previous"}
    request = RequestedEffects(required=(Precondition("setting", "any", negated=True),))
    assert signature.apply(before) == {}
    partial = EffectForecast(signature).assess(request, before)
    assert partial.unobserved == {"setting"} and not partial.contradicted
    with pytest.raises(ValueError, match="absent effect"):
        Effect("setting", "boolean", False, absent=True)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("retained_obligations", [True, False])
def test_failed_goal_observation_stops_unrelated_later_effects(nested, retained_obligations):
    from core.runtime.evidence_ancestry import note_evidence

    registry = ProcedureRegistry()
    sensor = _register(registry, "measure", writes=(Effect("reading", "integer"), Effect("ready", "boolean", True)))
    stage = (compose(registry, (sensor,), name="use the measuring procedure") if nested else sensor)
    apply = _register(
        registry, "apply", reads=(Precondition("ready", "boolean", True),),
        writes=(Effect("completed", "integer", 1),), backend=Backend.RLC,
    )
    plan = _plan(registry, {}, (Precondition("reading", "integer", 42), Precondition("completed", "integer", 1)),
                 eligible=(stage.procedure_id, apply.procedure_id))
    assert plan.procedure_ids == (stage.procedure_id, apply.procedure_id)
    assert plan.value_obligations
    if not retained_obligations:
        plan = replace(plan, value_obligations=())
    for reading in (41, 42):
        effects = []

        def measure(p, s, c):
            note_evidence(frozenset({"independent sensor"}))
            return BackendResult({"reading": reading, "ready": True})

        def apply_effect(p, s, c):
            effects.append(True)
            return BackendResult({"completed": 1})

        result = execute_procedure_plan(
            registry, plan, {}, backends={Backend.TOOL: measure, Backend.RLC: apply_effect}, closed_types=True,
        )
        assert result.execution.resulting_state["reading"] == reading
        assert result.completed is (reading == 42)
        if reading == 41:
            assert not effects and "completed" not in result.execution.resulting_state
            assert "measured output 'reading'" in result.execution.execution.failed
        else:
            assert effects == [True]
            assert "independent sensor" in result.execution.steps[-1].evidence_roots


def test_repeated_procedure_checks_its_own_observed_value():
    registry = ProcedureRegistry()
    read = _register(registry, "read position", writes=(Effect("position", "integer"),))
    move = _register(
        registry, "move", reads=(Precondition("position", "integer", 1),),
        writes=(Effect("moved", "boolean", True),), backend=Backend.RLC,
    )
    plan = _plan(registry, {}, (Precondition("position", "integer", 2), Precondition("moved", "boolean", True)))
    assert plan.procedure_ids == (read.procedure_id, move.procedure_id, read.procedure_id)
    assert tuple(item.equals for _, item in plan.value_obligations) == (1, 2)

    result = execute_procedure_plan(registry, plan, {}, backends={
        Backend.TOOL: lambda p, state, c: BackendResult({"position": 2 if state.get("moved") else 1}),
        Backend.RLC: lambda p, s, c: BackendResult({"moved": True}),
    })
    assert result.completed


def test_independent_producers_bound_the_shortest_joint_plan_before_permuting():
    registry = ProcedureRegistry()
    required = []
    expected = set()
    for index in range(18):
        key = f"measured_quantity_{index}"
        backend = (Backend.TOOL, Backend.RLC, Backend.MACRO)[index % 3]
        producer = _register(registry, key, writes=(Effect(key, "integer", index),), backend=backend)
        required.append(Precondition(key, "integer", index))
        expected.add(producer.procedure_id)

    plan = _plan(registry, {}, required, max_steps=len(required), max_expansions=172)
    assert plan.found and set(plan.procedure_ids) == expected
    assert len(plan.procedure_ids) == len(required)

    def produce(procedure, _state, _context):
        return BackendResult({effect.key: effect.value for effect in procedure.signature.effects})

    result = execute_procedure_plan(registry, plan, {}, backends={
        backend: produce for backend in (Backend.TOOL, Backend.RLC, Backend.MACRO)
    })
    assert result.completed
    assert result.execution.resulting_state == {requirement.key: requirement.equals for requirement in required}
