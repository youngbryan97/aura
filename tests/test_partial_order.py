"""Verify finite order ranges against an independent exhaustive oracle."""

from itertools import permutations
from random import Random

import pytest

from core.cognition.strict_comparisons import settle_order_position
from core.reasoning.partial_order import InconsistentOrder, order_position, verifies_order


def test_rank_ranges_and_witnesses_match_all_orders_of_generated_graphs():
    rng = Random(617241)
    nodes = tuple("abcdef")
    for _ in range(45):
        hint = rng.sample(nodes, k=len(nodes))
        graph = {value: {prior for prior in hint[:i] if rng.randrange(3) == 0} for i, value in enumerate(hint)}
        legal = [order for order in permutations(nodes)
                 if all(order.index(a) < order.index(b) for b, earlier in graph.items() for a in earlier)]
        for subject in rng.sample(nodes, k=2):
            expected = {order.index(subject) + 1 for order in legal}
            ranked = order_position(graph, subject)
            assert set(range(ranked.first, ranked.last + 1)) == expected
            for rank in expected:
                witness = ranked.at(rank)
                assert witness in legal and witness[rank - 1] == subject and verifies_order(witness, graph)


def test_the_structured_solver_preserves_unconstrained_members_and_checks_cycles():
    timeline = {
        "items": ["survey", "anchor", "verify", "estimate"],
        "comparisons": [
            {"lesser": "survey", "greater": "anchor"},
            {"lesser": "anchor", "greater": "verify"},
        ],
        "item": "anchor",
    }
    evidence = settle_order_position(timeline)[-1]
    assert (evidence["first"], evidence["last"]) == (2, 3)
    assert evidence["must_precede"] == ["survey"] and evidence["must_follow"] == ["verify"]
    assert evidence["earliest_order"].index("anchor") == 1 and evidence["latest_order"].index("anchor") == 2
    timeline["comparisons"].append({"lesser": "verify", "greater": "survey"})
    cycle = settle_order_position(timeline)[-1]
    assert cycle["status"] == "unresolved" and cycle["cycle"][0] == cycle["cycle"][-1]
    with pytest.raises(InconsistentOrder):
        order_position({"lag": {"lag"}}, "lag")


@pytest.mark.asyncio
async def test_rank_query_runs_through_native_dispatch_and_rejects_a_forged_range():
    import json

    from core.cognition.native_problem import work_out_native_problem
    from core.cognition.worked_apart import passes_required_replay

    engine = "finite order position"
    inputs = {"items": ["warmup", "cast", "review"], "item": "cast",
              "comparisons": [{"lesser": "warmup", "greater": "cast"}]}
    result = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": engine, "inputs": inputs,
    }), within_s=12)
    assert result is not None and result.complete
    proof = result.receipt
    assert proof["worker_evidence"]["first"] == 2 and proof["worker_evidence"]["last"] == 3
    forged = {**proof["worker_evidence"], "first": 1}
    assert not passes_required_replay(engine, inputs, (proof["asked"], proof["answer"], proof["method"], forged))
