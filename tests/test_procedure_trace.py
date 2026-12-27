"""Execution dataflow joins the shared event graph without correctness labels."""

from core.cognition.cognitive_event import Epistemic, EventGraph, Phase
from core.cognition.procedure import Backend, Effect, Precondition, ProcedureRegistry, Signature, compose
from core.cognition.procedure_execution import BackendResult, execute_procedure


def _step(registry, name, reads=(), writes=(Effect("answer", "integer"),)):
    return registry.register(name, Backend.TOOL, Signature(tuple(reads), tuple(writes)))


def test_goal_measurement_reaches_back_to_an_observed_cross_backend_read(monkeypatch):
    from core.cognition import cognitive_event, procedure
    from core.cognition.procedure_planning import execute_procedure_plan, plan_procedure
    from core.cognition.procedure_trace import ProcedureGoalEvidence, retained_procedure_goals
    from core.cognition.what_she_can_do import _methods
    from core.conversation.her_operational_self import _capability_record
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    registry, graph = ProcedureRegistry(), EventGraph(capacity=12)
    first = _step(registry, "collect measures", writes=(Effect("length", "integer"),))
    final = registry.register("compute capacity", Backend.FLOOR, Signature(
        (Precondition("length", "integer"),), (Effect("answer", "integer"),),
    ))
    goals = (Precondition("answer", "integer", 22),)
    plan = plan_procedure(registry, {}, goals, max_steps=2, max_expansions=16)
    assert plan.procedure_ids == (first.procedure_id, final.procedure_id)
    monkeypatch.setattr(procedure, "get_procedure_registry", lambda: registry)
    monkeypatch.setattr(cognitive_event, "get_event_graph", lambda: graph)
    with bind_shared_past_scope(SharedPastScope("here", "owner-1", "owner")):
        # The same typed goal can be satisfied without a backend reading the
        # earlier value. That run supplies no cross-backend evidence.
        for reading, compute in [(11, lambda s: 2 * s["length"]), (11, lambda _s: 22),
                                 (11, lambda s: 22 if "length" in s else 0),
                                 (10, lambda s: 2 * s["length"])]:
            execute_procedure_plan(registry, plan, {}, event_graph=graph, backends={
                Backend.TOOL: lambda _p, _s, _c: BackendResult({"length": reading}),
                Backend.FLOOR: lambda _p, s, _c: BackendResult({"answer": compute(s)}),
            })
        assert retained_procedure_goals(graph=graph) == ProcedureGoalEvidence(4, 3, 1, 0)
        description = " ".join(_capability_record({card.key: card for card in _methods()}))
        assert "3 of 4 retained procedure attempts" in description and "Of those, 1 fed" in description

        graph.record(Phase.RETRIEVE, "knowledge", "unrelated event")
        assert retained_procedure_goals(graph=graph) == ProcedureGoalEvidence(4, 2, 0, 1)

    assert retained_procedure_goals(graph=graph) is None
    with bind_shared_past_scope(SharedPastScope("here", "owner-2", "owner")):
        assert retained_procedure_goals(graph=graph) == ProcedureGoalEvidence(0, 0, 0, 0)


def test_data_dependencies_link_actual_reads_and_exclude_unused_state():
    registry, graph = ProcedureRegistry(), EventGraph()
    source = graph.record(Phase.RETRIEVE, "knowledge", "source")
    first = _step(registry, "first", (Precondition("a", "integer"),), (Effect("x", "integer"),))
    unrelated = _step(registry, "unrelated", (), (Effect("y", "integer"),))
    final = _step(registry, "final", (Precondition("x", "integer"),))
    chain = compose(registry, (first, unrelated, final))

    def backend(p, s, context):
        if p.procedure_id == first.procedure_id:
            return BackendResult({"x": s["a"] * 2})
        if p.procedure_id == unrelated.procedure_id:
            return BackendResult({"y": 19})
        return BackendResult({"answer": s["x"] + context["offset"]})

    result = execute_procedure(registry, chain.procedure_id, {"a": 4, "unused": "secret"},
        backends={Backend.TOOL: backend}, context={"offset": 3, "unused": "private"},
        event_graph=graph, parent_events=(source.seq,))
    assert result.completed and result.resulting_state["answer"] == 11
    a, b, c = (graph.get(item.event_id) for item in result.steps)
    assert c.parents == (source.seq, a.seq)
    assert b.seq not in {event.seq for event in graph.ancestors(c.seq)}
    assert {item.key for item in c.reads} == {
        "procedure:presence:procedure:state:x", "procedure:state:x", "procedure:context:offset",
    }
    assert c.produced == ("procedure:state:answer",)
    assert c.outcome == "executed" and c.detail["correctness_measured"] is False
    bundle = graph.bundle(c.seq)
    assert "secret" not in repr(bundle) and "private" not in repr(bundle)
    assert "procedure:state:unused" not in {d["key"] for d in bundle["minimal_support"]}


def test_overwritten_input_depends_on_latest_writer():
    registry, graph = ProcedureRegistry(), EventGraph()
    write = _step(registry, "write", (), (Effect("x", "integer"),))
    read = _step(registry, "read", (Precondition("x", "integer"),))
    chain = compose(registry, (write, write, read))
    result = execute_procedure(registry, chain.procedure_id, {}, event_graph=graph, backends={
        Backend.TOOL: lambda p, s, c: BackendResult(
            {"x": 3} if p.procedure_id == write.procedure_id else {"answer": s["x"]},
        ),
    })
    assert graph.get(result.steps[-1].event_id).parents == (result.steps[1].event_id,)


def test_missing_binding_and_false_value_have_distinct_observation_status():
    registry, graph = ProcedureRegistry(), EventGraph()
    procedure = _step(registry, "probe")
    def backend(p, state, context):
        assert state.get("missing") is None
        assert "flag" in state and "missing" not in state
        assert state["flag"] is False
        return BackendResult({"answer": 0})
    result = execute_procedure(registry, procedure.procedure_id, {"flag": False},
        backends={Backend.TOOL: backend}, event_graph=graph)
    deps = {d.key: d for d in graph.get(result.steps[0].event_id).reads}
    assert deps["procedure:state:missing"].status is Epistemic.OBSERVED_ABSENT
    assert deps["procedure:state:flag"].status is Epistemic.OBSERVED
    assert deps["procedure:presence:procedure:state:flag"].status is Epistemic.OBSERVED
    assert deps["procedure:presence:procedure:state:missing"].status is Epistemic.OBSERVED_ABSENT


def test_failed_backend_records_reads_but_no_successful_writes():
    registry, graph = ProcedureRegistry(), EventGraph()
    procedure = _step(registry, "fail")
    def fail(p, state, context):
        state["nested"].append(9)
        raise RuntimeError("private failure detail")
    initial = {"nested": [1]}
    result = execute_procedure(registry, procedure.procedure_id, initial,
        backends={Backend.TOOL: fail}, event_graph=graph)
    event = graph.get(result.steps[0].event_id)
    assert not result.completed and result.resulting_state == initial == {"nested": [1]}
    assert event.outcome == "failed" and not event.produced
    assert event.detail["error_type"] == "RuntimeError"
    assert "private failure detail" not in repr(event.to_dict())


def test_copying_mapping_is_conservative_without_structure_key_collision():
    registry, graph = ProcedureRegistry(), EventGraph()
    procedure = _step(registry, "copy")
    def backend(p, state, context):
        data = dict(state)
        return BackendResult({"answer": data["$keys"]})
    result = execute_procedure(registry, procedure.procedure_id, {"$keys": 3, "extra": 4},
        backends={Backend.TOOL: backend}, event_graph=graph)
    keys = {d.key for d in graph.get(result.steps[0].event_id).reads}
    assert {"procedure:state:$keys", "procedure:state:extra", "procedure:keys:procedure:state:"} <= keys


def test_trace_writer_state_does_not_cross_independent_executions():
    registry, graph = ProcedureRegistry(), EventGraph()
    procedure = _step(registry, "increment", (Precondition("answer", "integer"),))
    def backend(p, s, c):
        return BackendResult({"answer": s["answer"] + 1})
    first = execute_procedure(registry, procedure.procedure_id, {"answer": 1},
        backends={Backend.TOOL: backend}, event_graph=graph)
    second = execute_procedure(registry, procedure.procedure_id, {"answer": 8},
        backends={Backend.TOOL: backend}, event_graph=graph)
    assert first.steps[0].event_id != second.steps[0].event_id
    assert not graph.get(second.steps[0].event_id).parents


def test_failed_digest_does_not_stop_a_backend_read(monkeypatch):
    import core.cognition.procedure_trace as tracing

    registry, graph = ProcedureRegistry(), EventGraph()
    procedure = _step(registry, "read")
    def broken_digest(*args, **kwargs):
        raise ValueError("private serialization error")
    monkeypatch.setattr(tracing, "reads", broken_digest)
    result = execute_procedure(registry, procedure.procedure_id, {"x": 4},
        backends={Backend.TOOL: lambda p, s, c: BackendResult({"answer": s["x"] * 2})},
        event_graph=graph)
    assert result.completed and result.resulting_state["answer"] == 8
    assert not result.trace_complete
    assert result.steps[0].trace_errors == ("read_digest:ValueError",)
    event = graph.get(result.steps[0].event_id)
    assert event.reads[0].status is Epistemic.INACCESSIBLE
    assert "private serialization" not in repr(event.to_dict())


def test_record_failure_preserves_answer_and_removes_stale_writer(monkeypatch):
    registry, graph = ProcedureRegistry(), EventGraph()
    write = _step(registry, "write", (), (Effect("x", "integer"),))
    read = _step(registry, "read", (Precondition("x", "integer"),))
    chain = compose(registry, (write, write, read))
    record, count = graph.record, 0
    def unreliable_record(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise OSError("private storage detail")
        return record(*args, **kwargs)
    monkeypatch.setattr(graph, "record", unreliable_record)
    result = execute_procedure(registry, chain.procedure_id, {}, event_graph=graph, backends={
        Backend.TOOL: lambda p, s, c: BackendResult(
            {"x": 3} if p.procedure_id == write.procedure_id else {"answer": s["x"]},
        ),
    })
    assert result.completed and result.resulting_state["answer"] == 3
    assert not result.trace_complete
    assert result.steps[1].event_id == 0
    assert result.steps[1].trace_errors == ("event_record:OSError",)
    last = graph.get(result.steps[2].event_id)
    assert not last.parents
    assert last.detail["unrecorded_input_writers"] == ("x",)
    assert result.steps[2].trace_errors == ("upstream_event_unavailable",)


def test_backend_failure_stays_backend_failure_when_trace_also_fails(monkeypatch):
    registry, graph = ProcedureRegistry(), EventGraph()
    procedure = _step(registry, "fail")
    def fail_backend(*args):
        raise ValueError("backend failed")
    def fail_trace(*args, **kwargs):
        raise OSError("trace failed")
    monkeypatch.setattr(graph, "record", fail_trace)
    result = execute_procedure(registry, procedure.procedure_id, {}, event_graph=graph,
        backends={Backend.TOOL: fail_backend})
    assert not result.completed and not result.trace_complete
    assert result.steps[0].error == "ValueError: backend failed"
    assert result.steps[0].trace_errors == ("event_record:OSError",)


def test_missing_external_parent_is_not_complete_evidence():
    registry, graph = ProcedureRegistry(), EventGraph()
    procedure = _step(registry, "answer")
    result = execute_procedure(registry, procedure.procedure_id, {}, event_graph=graph,
        parent_events=(999,), backends={Backend.TOOL: lambda p, s, c: BackendResult({"answer": 3})})
    assert result.completed and not result.trace_complete
    assert result.steps[0].trace_errors == ("parent_event_not_retained",)


def test_broken_degradation_sink_does_not_become_an_answer_gate(monkeypatch, caplog):
    import core.cognition.procedure_trace as tracing

    registry, graph = ProcedureRegistry(), EventGraph()
    procedure = _step(registry, "answer")
    def fail(*args, **kwargs):
        raise OSError("private sink error")
    monkeypatch.setattr(graph, "record", fail)
    monkeypatch.setattr(tracing, "record_degradation", fail)
    result = execute_procedure(registry, procedure.procedure_id, {}, event_graph=graph,
        backends={Backend.TOOL: lambda p, s, c: BackendResult({"answer": 3})})
    assert result.completed and result.resulting_state["answer"] == 3
    assert not result.trace_complete
    assert "Procedure trace reporting failed: OSError" in caplog.text
    assert "private sink" not in caplog.text


def test_false_binding_invariant():
    from core.cognition.procedure_trace import _false_binding_is_observed

    assert _false_binding_is_observed() == ()


def test_capability_introspection_distinguishes_checked_and_consumed_inputs(monkeypatch):
    from core.cognition import cognitive_event, procedure
    from core.cognition.what_she_can_do import _methods, observed_connections
    from core.conversation.her_operational_self import _capability_record
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    registry, graph = ProcedureRegistry(), EventGraph(capacity=3)
    monkeypatch.setattr(procedure, "get_procedure_registry", lambda: registry)
    monkeypatch.setattr(cognitive_event, "get_event_graph", lambda: graph)
    discover = _step(registry, "discover", writes=(Effect("mass", "integer"), Effect("admitted", "boolean")))
    act = _step(registry, "act", reads=(Precondition("mass", "integer"), Precondition("admitted", "boolean")))
    chain = compose(registry, (discover, act))
    cards = {card.key: card for card in _methods()}

    def backend(p, state, context):
        if p is discover:
            return BackendResult({"mass": 3179, "admitted": True})
        return BackendResult({"answer": state["mass"] * 2})

    options = {"backends": {Backend.TOOL: backend}, "event_graph": graph}
    with bind_shared_past_scope(SharedPastScope("first-conversation", "owner-1", "owner")):
        original = execute_procedure(registry, chain.procedure_id, {}, **options)
        assert original.completed and original.resulting_state["answer"] == 6358
        # Keep the gate observation and remove the input that reaches the backend.
        removed = execute_procedure(registry, act.procedure_id, {"admitted": True}, **options)
        assert not removed.completed and "answer" not in removed.resulting_state
        observed = observed_connections(cards)
        assert observed is not None
        assert {
            item.connection.field: (item.guard_reads, item.backend_reads) for item in observed
        } == {"admitted": (1, 0), "mass": (1, 1)}
        assert "3179" not in repr(observed) and "first-conversation" not in repr(observed)
        description = " ".join(_capability_record(cards))
        assert "2 read by input checks and 1 read by executing backends" in description
        assert "Outcome verification" in description

        # Once the producer is evicted, the kept consumer cannot close the link.
        graph.record(Phase.RETRIEVE, "knowledge", "next event")
        assert graph.get(original.steps[-1].event_id) is not None
        assert observed_connections(cards) == ()
    assert observed_connections(cards) is None


def test_capability_introspection_only_observes_the_admitted_conversation_and_principal(monkeypatch):
    from core.cognition import procedure
    from core.cognition.what_she_can_do import _methods, observed_connections
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    registry, graph = ProcedureRegistry(), EventGraph()
    monkeypatch.setattr(procedure, "get_procedure_registry", lambda: registry)
    first = _step(registry, "first", writes=(Effect("x", "integer"),))
    last = _step(registry, "last", reads=(Precondition("x", "integer"),))
    chain = compose(registry, (first, last))
    cards = {card.key: card for card in _methods()}

    def backend(p, state, context):
        return BackendResult({"x": 3} if p is first else {"answer": state["x"]})

    with bind_shared_past_scope(SharedPastScope("a", "owner-1", "owner")):
        assert execute_procedure(registry, chain.procedure_id, {}, event_graph=graph,
                                 backends={Backend.TOOL: backend}).completed
        assert observed_connections(cards, event_graph=graph)
    for scope in (SharedPastScope("b", "owner-1", "owner"), SharedPastScope("a", "owner-2", "owner"),
                  SharedPastScope("a", "owner-1", "web")):
        with bind_shared_past_scope(scope):
            assert observed_connections(cards, event_graph=graph) == ()


def test_read_of_an_output_that_stopped_a_procedure_remains_visible_to_self_knowledge(monkeypatch):
    from core.cognition import procedure
    from core.cognition.what_she_can_do import _methods, observed_connections
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    registry, graph = ProcedureRegistry(), EventGraph()
    monkeypatch.setattr(procedure, "get_procedure_registry", lambda: registry)
    sample = _step(registry, "sample", writes=(Effect("reading", "integer"),))
    use = _step(registry, "use", reads=(Precondition("reading", "integer", 7),))
    chain = compose(registry, (sample, use))
    cards = {card.key: card for card in _methods()}
    invoked = []

    def backend(p, state, context):
        invoked.append(p.procedure_id)
        return BackendResult({"reading": 6})

    with bind_shared_past_scope(SharedPastScope("conversation", "owner", "owner")):
        result = execute_procedure(registry, chain.procedure_id, {}, event_graph=graph,
                                   backends={Backend.TOOL: backend})
        assert not result.completed and invoked == [sample.procedure_id]
        assert not graph.get(result.steps[-1].event_id).produced
        [observed] = observed_connections(cards, event_graph=graph)
        assert observed.connection.field == "reading"
        assert (observed.guard_reads, observed.backend_reads) == (1, 0)


def test_named_capability_reports_observed_provider_before_untried_compatible_ones(monkeypatch):
    from core.cognition import cognitive_event, procedure
    from core.cognition.what_she_can_do import _methods, connections
    from core.conversation.her_operational_self import _current_capability_evidence
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    registry, graph = ProcedureRegistry(), EventGraph()
    monkeypatch.setattr(procedure, "get_procedure_registry", lambda: registry)
    monkeypatch.setattr(cognitive_event, "get_event_graph", lambda: graph)
    parties = [_step(registry, f"survey {index}", writes=(Effect("mass", "integer"),)) for index in range(5)]
    consumer = _step(registry, "calibration", reads=(Precondition("mass", "integer"),))
    cards = {item.key: item for item in _methods()}
    last = connections(cards)[-1]
    producer = next(one for one in parties if one.name == cards[last.producer].name)
    chain = compose(registry, (producer, consumer))

    def measured(step, state, _context):
        return BackendResult({"mass": 3}) if step is producer else BackendResult({"answer": state["mass"] * 2})

    with bind_shared_past_scope(SharedPastScope("one", "owner", "owner")):
        run = execute_procedure(registry, chain.procedure_id, {}, backends={Backend.TOOL: measured}, event_graph=graph)
        assert run.completed
        description, first_link, *_ = _current_capability_evidence("What does calibration need?", cards)
        assert description.startswith("calibration")
        assert first_link.startswith(f"{producer.name} declares a result")
        assert "1 input checks and 1 backend executions" in first_link
