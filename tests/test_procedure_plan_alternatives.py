"""Alternative dependency paths remain available to whole-task learning."""

import hashlib
import itertools

import pytest

from core.cognition.outcome_ledger import OutcomeLedger
from core.cognition.procedure import Backend, Effect, Origin, Precondition, ProcedureRegistry, Signature
from core.cognition.procedure_planning import plan_procedure, plan_procedure_candidates
from core.reasoning.action_value import ActionValueModel
from core.reasoning.procedure_value import (
    execute_valued_procedure_plan,
    observe_procedure_outcome,
    search_valued_procedure_plans,
)
from tests.test_procedure_task_feedback import BACKENDS, SITUATION, _registry


def _search(registry, state, goals, **limits):
    return plan_procedure_candidates(registry, state, goals,
        max_steps=limits.pop("max_steps", 4), max_expansions=limits.pop("max_expansions", 100),
        max_plans=limits.pop("max_plans", 20), **limits)


@pytest.mark.parametrize("readers,writers", [(1, 2), (2, 1), (3, 2), (2, 3)])
def test_search_preserves_all_paths_through_identical_requirement_states(readers, writers):
    registry = ProcedureRegistry()
    before = [registry.register(f"reader-{i}", Backend.TOOL,
        Signature((Precondition("source", "integer"),), (Effect("middle", "integer"),)))
        for i in range(readers)]
    after = [registry.register(f"writer-{i}", Backend.RLC,
        Signature((Precondition("middle", "integer"),), (Effect("answer", "integer"),)),
        origin=Origin(learner="test_fixture"))
        for i in range(writers)]
    goals = (Precondition("answer", "integer", 42),)
    result = _search(registry, {"source": 1}, goals)
    expected = {(a.procedure_id, b.procedure_id) for a, b in itertools.product(before, after)}
    assert {plan.procedure_ids for plan in result.plans} == expected
    assert len(result.plans) == len(expected)
    assert result.complete and result.reason == "frontier_exhausted"
    assert all(plan.value_obligations == ((plan.procedure_ids[-1], goals[0]),) for plan in result.plans)
    legacy = plan_procedure(registry, {"source": 1}, goals, max_steps=4, max_expansions=100)
    assert legacy == result.plans[0]
    assert all(procedure.value.uses == 0 for procedure in (*before, *after))


def test_quota_and_expansion_limits_keep_candidates_but_do_not_claim_exhaustion():
    registry, _, _ = _registry()
    state, goals = {"raw": [1, 2]}, (Precondition("total", "integer"),)
    quota = _search(registry, state, goals, max_plans=1)
    assert len(quota.plans) == 1 and not quota.complete and quota.reason == "plan_limit"
    limited = _search(registry, state, goals, max_expansions=2)
    assert len(limited.plans) == 1 and not limited.complete and limited.reason == "expansion_limit"
    depth = _search(registry, state, goals, max_steps=1)
    assert not depth.plans and not depth.complete and depth.reason == "depth_limit"
    exhausted = _search(registry, state, goals, eligible=())
    assert not exhausted.plans and exhausted.complete and exhausted.reason == "no_dependency_plan"


def test_repeatable_dependencies_are_bounded_without_merging_distinct_paths():
    registry = ProcedureRegistry()
    registry.register("loop", Backend.TOOL,
        Signature((Precondition("answer", "integer"),), (Effect("answer", "integer"),)))
    result = _search(registry, {}, (Precondition("answer", "integer"),), max_steps=3)
    assert not result.plans and not result.complete and result.reason == "depth_limit"
    assert result.expanded == 3


@pytest.mark.parametrize("prefix", ["instrument", "document", "allocation"])
def test_a_failed_search_retains_the_specific_observations_that_open_an_alternative(prefix):
    registry = ProcedureRegistry()
    a, b, result = (f"{prefix}:{key}" for key in ("a", "b", "result"))
    target = (Precondition(result, "integer"),)
    ready_check = Precondition(a, "integer", 4)
    missing = Precondition(b, "integer")
    first = registry.register("direct", Backend.TOOL, Signature((ready_check,), (Effect(result, "integer"),)))
    second = registry.register("alternate", Backend.TOOL, Signature((missing,), (Effect(result, "integer"),)))

    before = _search(registry, {a: 8}, target)
    assert before.complete and not before.plans
    assert before.shared_provider_gaps() == ()
    by_path = {path.procedure_ids: path for path in before.frontier}
    assert by_path[first.procedure_id,].obstructions[0].state == "incompatible"
    assert by_path[second.procedure_id,].obstructions[0].state == "unobserved"
    assert by_path[second.procedure_id,].execution_bindings == (registry.plan_binding(second.procedure_id),)
    assert before.missing_observations() == (missing,)

    after = _search(registry, {a: 8, b: 5}, target)
    assert [plan.procedure_ids for plan in after.plans] == [(second.procedure_id,)]
    assert all(procedure.value.uses == 0 for procedure in (first, second))

    restricted = _search(registry, {a: 8}, target, max_plans=1)
    assert len(restricted.frontier) == 1 and restricted.frontier_truncated
    assert restricted.shared_provider_gaps() == ()
    depth = _search(registry, {a: 8}, target, max_steps=1)
    assert not depth.complete and all(path.reason == "depth_limit" for path in depth.frontier)


def test_an_unexplored_provider_stays_visible_at_a_depth_limit():
    registry = ProcedureRegistry()
    target = Precondition("reading", "integer", 7)
    wrong = registry.register("unrelated value", Backend.TOOL,
        Signature(effects=(Effect("reading", "integer", 9),)))
    provider = registry.register("produce a reading", Backend.TOOL,
        Signature(preconditions=(Precondition("measurement", "integer"),), effects=(Effect("reading", "integer"),)))
    limited = _search(registry, {}, (target,), max_steps=0)
    [path] = limited.frontier
    [obstruction] = path.obstructions
    assert obstruction.providers == (provider.procedure_id,)
    assert not limited.requirements_without_provider()
    excluded = _search(registry, {}, (target,), eligible=(wrong.procedure_id,))
    assert excluded.complete and excluded.requirements_without_provider() == (target,)
    assert excluded.frontier[0].obstructions[0].excluded_providers == (provider.procedure_id,)
    assert excluded.shared_provider_gaps() == ()
    preconditions = _search(registry, {}, (target,), max_expansions=1)
    assert preconditions.complete
    assert preconditions.requirements_without_provider() == (Precondition("measurement", "integer"),)


@pytest.mark.parametrize("domain", ["survey", "analysis", "budget"])
def test_missing_producer_is_shared_only_when_every_terminal_path_needs_it(domain):
    registry = ProcedureRegistry()
    required = Precondition(f"{domain}:calibration", "integer")
    sources = [Precondition(f"{domain}:measurements", "array"), Precondition(f"{domain}:samples", "mapping")]
    output = Effect(f"{domain}:answer", "integer")
    target = Precondition(output.key, output.kind)
    for index, source in enumerate(sources):
        registry.register(f"method {index}", Backend.TOOL, Signature((required, source), (output,)))

    exhausted = _search(registry, {}, (target,))
    assert exhausted.shared_provider_gaps() == (required,)
    bounded = _search(registry, {}, (target,), max_steps=1)
    assert bounded.shared_provider_gaps() is None
    omitted = _search(registry, {}, (target,), max_plans=1)
    assert omitted.complete and omitted.frontier_truncated and omitted.shared_provider_gaps() == (required,)
    single = plan_procedure(registry, {}, (target,), max_steps=4, max_expansions=100)
    assert single.frontier_truncated and single.shared_provider_gaps() == (required,)
    changed = _search(registry, {required.key: "differently typed"}, (target,))
    assert changed.shared_provider_gaps() == ()
    active = _search(registry, {required.key: 3, sources[0].key: [1, 2]}, (target,))
    assert active.plans and active.shared_provider_gaps() == ()

    registry.register("independent", Backend.TOOL, Signature((sources[0],), (output,)))
    bypass = _search(registry, {}, (target,), max_plans=1)
    assert bypass.complete and bypass.frontier_truncated and bypass.shared_provider_gaps() == ()


def test_procedure_search_knows_a_composition_exists_when_its_backend_is_unavailable():
    from core.cognition.procedure import compose
    from core.cognition.procedure_execution import BackendResult

    registry = ProcedureRegistry()
    read = registry.register("read", Backend.TOOL, Signature(effects=(Effect("sample", "integer", 2),)))
    measure = registry.register("measure", Backend.RLC,
        Signature((Precondition("sample", "integer"),), (Effect("reading", "integer", 7),)),
        origin=Origin(learner="test_fixture"))
    mixed = compose(registry, [read, measure])
    target = Precondition("reading", "integer", 7)

    def read_sample(*_args):
        return BackendResult({"sample": 2})

    async def unsupported_async_measure(*_args):
        return BackendResult({"reading": 7})

    restricted = _search(registry, {}, (target,), eligible=(mixed.procedure_id,),
                         backends={Backend.TOOL: read_sample, Backend.RLC: unsupported_async_measure})
    assert restricted.complete and not restricted.plans
    [path] = restricted.frontier
    [obstruction] = path.obstructions
    assert obstruction.unavailable_providers == (mixed.procedure_id,)
    assert not restricted.requirements_without_provider()
    assert restricted.shared_provider_gaps() == ()

    def measure_sample(*_args):
        return BackendResult({"reading": 7})

    ready = _search(registry, {}, (target,), eligible=(mixed.procedure_id,),
                    backends={Backend.TOOL: read_sample, Backend.RLC: measure_sample})
    assert [plan.procedure_ids for plan in ready.plans] == [(mixed.procedure_id,)]


def test_satisfied_goal_needs_no_ranked_action_or_execution():
    registry, _, _ = _registry()
    result = search_valued_procedure_plans(registry, {"total": 5},
        (Precondition("total", "integer", 5),), ActionValueModel(stats={}),
        max_steps=0, max_expansions=1, max_plans=1)
    assert result.search.complete and result.search.reason == "already_satisfied"
    assert len(result.search.plans) == 1 and not result.ranked


@pytest.mark.parametrize("value", [True, 0, -1, 1.5])
def test_plan_quota_is_an_explicit_positive_integer(value):
    with pytest.raises(ValueError, match="max_plans"):
        _search(ProcedureRegistry(), {}, (Precondition("answer", "integer"),), max_plans=value)


def test_external_outcomes_rerank_actual_search_alternatives_across_restart(tmp_path):
    registry, _, _ = _registry()
    ledger = OutcomeLedger(db_path=str(tmp_path / "outcomes.db"))
    goals = (Precondition("total", "integer"),)
    values = ActionValueModel(stats={})
    proposal = search_valued_procedure_plans(registry, {"raw": [2, 3]}, goals, values,
        max_steps=3, max_expansions=100, max_plans=10, situation=SITUATION)
    assert proposal.search.complete and len(proposal.ranked) == 2
    assert not ledger.pending() and not ledger.measured_action_stats()
    observed_values = []
    for selected in proposal.ranked:
        pending = execute_valued_procedure_plan(registry, selected, {"raw": [2, 3]},
            backends=BACKENDS, ledger=ledger, situation=SITUATION)
        actual = pending.result.execution.resulting_state["total"]
        assert pending.result.completed  # Type-correct execution is not correctness.
        observed = float(actual == 5)
        observed_values.append(observed)
        observe_procedure_outcome(ledger, pending, observed=observed,
            evaluator="independent_sum_fixture_v1",
            evidence_sha256=hashlib.sha256(str((actual, 5)).encode()).hexdigest())
    assert sorted(observed_values) == [0., 1.]
    restarted, _, _ = _registry(reverse=True)
    values.refresh(OutcomeLedger(db_path=ledger._db_path))
    proposal = search_valued_procedure_plans(restarted, {"raw": [7, 8, 11]}, goals, values,
        max_steps=3, max_expansions=100, max_plans=10, situation=SITUATION)
    assert proposal.ranked[0].value.value > proposal.ranked[1].value.value
    pending = execute_valued_procedure_plan(restarted, proposal.ranked[0], {"raw": [7, 8, 11]},
        backends=BACKENDS, ledger=ledger, situation=SITUATION)
    assert pending.result.execution.resulting_state["total"] == 26
    assert sum(row["n"] for row in ledger.measured_action_stats().values()) == 2
    assert len(ledger.pending()) == 1
