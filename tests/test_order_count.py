"""Exercise independent composition, checked recurrence, and ordinary ingress."""

from dataclasses import replace
from itertools import permutations
from math import factorial
from random import Random

import pytest

from core.cognition.strict_comparisons import settle_order_count
from core.reasoning.order_count import OrderCountLimit, count_orders, verifies_order_count


def test_count_replays_against_exhaustive_orders_with_renamed_and_reversed_domains():
    rng = Random(7842)
    names = ["press", "paint", "box", "test", "crate", "vent"]
    for _ in range(35):
        rng.shuffle(names)
        graph = {item: {before for before in names[:i] if rng.randrange(3) == 0} for i, item in enumerate(names)}
        oracle = sum(all(order.index(a) < order.index(b) for b, earlier in graph.items() for a in earlier)
                     for order in permutations(names))
        proof = count_orders(graph)
        assert proof.count == oracle and verifies_order_count(graph, proof)
        rename = {name: str(i) for i, name in enumerate(names)}
        transformed = {rename[node]: {rename[prior] for prior in deps} for node, deps in reversed(graph.items())}
        assert count_orders(transformed).count == oracle


def test_independent_tasks_compose_to_a_count_far_beyond_the_number_of_replayed_states():
    graph = {name: set() for index in range(20) for name in (f"setup {index}", f"finish {index}")}
    for index in range(20):
        graph[f"finish {index}"].add(f"setup {index}")
    proof = count_orders(graph, max_states=64)
    assert proof.count == factorial(40) // (2 ** 20)
    assert len(proof.steps[-1].parts) == 20 and len(proof.steps) == 42
    assert verifies_order_count(graph, proof)
    changed = {**graph, "finish 0": {"setup 0", "setup 1"}}
    assert not verifies_order_count(changed, proof)
    tampered = replace(proof, steps=(*proof.steps[:-1], replace(proof.steps[-1], count=proof.count + 1)))
    assert not verifies_order_count(graph, tampered)


def test_removing_a_forced_first_step_can_expose_independent_subproblems():
    graph = {"start": set(), **{f"job {i}": {"start"} for i in range(65)}}
    proof = count_orders(graph, max_states=70)
    assert not proof.steps[-1].parts and proof.count == factorial(65)
    assert verifies_order_count(graph, proof)
    with pytest.raises(OrderCountLimit):
        count_orders(graph, max_states=20)


def test_cycles_have_zero_valid_orders_with_the_statement_that_closes_the_cycle():
    request = {"items": ["draft", "review"], "comparisons": [
        {"lesser": "draft", "greater": "review"}, {"lesser": "review", "greater": "draft"},
    ]}
    _, answer, _, proof = settle_order_count(request)
    assert answer == "0 orders." and proof["count"] == "0"
    assert proof["cycle"] in (["draft", "review", "draft"], ["review", "draft", "review"])


@pytest.mark.usefixtures("grammars_loaded")
def test_a_whole_question_counts_both_stated_dependencies_and_independent_events():
    from core.cognition.whole_question_problem import work_whole_question
    from core.cognition.worked_apart import passes_required_replay

    text = ("The backup happened after the export. Before the cleanup, the review happened. The briefing happened. "
            "How many possible orders are there?")
    result = work_whole_question({"text": text})
    assert result[1] == "30 orders."
    proof = result[-1]["certificate"]
    assert proof["count"] == "30" and len(proof["independent_groups"]) == 3 and len(proof["premises"]) == 3
    assert passes_required_replay("whole question reasoning", {"text": text}, result)


@pytest.mark.asyncio
async def test_native_order_count_checks_before_delivery():
    import json

    from core.cognition.native_problem import work_out_native_problem

    spec = {"items": ["load", "inspect", "seal"], "comparisons": [{"lesser": "load", "greater": "seal"}]}
    result = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": "finite order count", "inputs": spec,
    }), within_s=10)
    assert result is not None and result.complete and result.receipt["worker_evidence"]["count"] == "3"
