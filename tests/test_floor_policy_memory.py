"""The proof budget includes related policies from independently useful families."""
import hashlib
import json
import sqlite3

from core.cognition.floor_policy_memory import FloorPolicyMemory
from core.cognition.floor_problem import FloorProblemRequest, solve_floor_problem
from core.cognition.the_floor_she_stands_on import N, PLUS, SAME, TIMES, V, build, written_down


def _request(amount: int, stock: int) -> FloorProblemRequest:
    scope = ("stock",)
    legal_scope = (*scope, "add")
    zero = written_down(build(N(0)))
    return FloorProblemRequest.model_validate({
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "regime",
            "state": list(scope),
            "action": "add",
            "action_space": [amount],
            "state_space": {"stock": [stock]},
            "entry": written_down(build(SAME(V("stock"), N(stock)), scope)),
            "exit": zero,
            "bad": zero,
            "legal": written_down(build(SAME(V("add"), N(amount)), legal_scope)),
            "successor": [written_down(build(V("stock"), legal_scope))],
        },
    })


def test_one_recent_policy_family_cannot_hide_an_older_transfer(tmp_path):
    path = tmp_path / "policies.sqlite3"
    memory = FloorPolicyMemory(path)
    assert solve_floor_problem(_request(3, 0), memory=memory)["status"] == "proved"
    assert solve_floor_problem(_request(7, 0), memory=memory)["status"] == "proved"
    with sqlite3.connect(path) as database:
        newest = database.execute(
            "SELECT family, structure FROM floor_policy_candidates ORDER BY revision DESC LIMIT 1",
        ).fetchone()
    assert newest is not None
    family, structure = newest

    # At stock zero all four policies yield seven. At stock one, rebinding
    # seven to eleven still leaves an extra increment, which is illegal.
    for multiplier in range(1, 5):
        witness = PLUS(N(7), TIMES(N(multiplier), V("stock")))
        assert memory.keep(family, {
            "invariant": written_down(build(N(1))),
            "policy": written_down(build(witness, ("stock",))),
            "parameters": [7],
        }, structure=structure)

    result = solve_floor_problem(_request(11, 1), memory=FloorPolicyMemory(path))
    assert result["status"] == "proved"
    assert result["proof_source"] == "reverified_analogue"
    assert result["reuse_attempts"] == 2


def test_corrupt_rows_do_not_consume_analogue_slots(tmp_path):
    path = tmp_path / "policies.sqlite3"
    memory = FloorPolicyMemory(path)
    assert memory.keep("older", {"choice": 1}, structure="shared")
    assert memory.keep("newer", {"choice": 2}, structure="shared")
    assert memory.keep("newer", {"choice": 3}, structure="shared")
    assert memory.keep("other", {"choice": 4}, structure="different")
    assert memory.keep("target", {"choice": 5}, structure="shared")

    malformed = '{"value":'
    invalid_digest = json.dumps({"choice": 0})
    with sqlite3.connect(path) as database:
        database.executemany(
            "INSERT INTO floor_policy_candidates (family, body, digest, structure) VALUES (?, ?, ?, ?)",
            [
                ("malformed", malformed, hashlib.sha256(malformed.encode()).hexdigest(), "shared"),
                ("newer", invalid_digest, "corrupt", "shared"),
            ],
        )

    assert FloorPolicyMemory(path).analogues("target", "shared") == (
        {"choice": 3}, {"choice": 1}, {"choice": 2},
    )


def _ordered_request(order, actions=None):
    from core.cognition.the_floor_she_stands_on import BELOW, IF

    action = "allocate"
    dynamics = *order, action, "draw"
    east, north = V("east"), V("north")
    successors = {"east": east, "north": IF(BELOW(north, N(8)), north, N(8))}
    return FloorProblemRequest.model_validate({
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "regime",
            "state": list(order),
            "state_space": {"east": [0, 1], "north": [8, 9]},
            "action": action,
            "action_space": actions if actions is not None else [0, 1],
            "disturbances": {"draw": {"start": -10**31, "stop": 10**31}},
            "entry": written_down(build(N(1))),
            "exit": written_down(build(N(0))),
            "bad": written_down(build(N(0))),
            "legal": written_down(build(SAME(V(action), east), (*order, action))),
            "successor": [written_down(build(successors[name], dynamics)) for name in order],
        },
    })


def test_retained_policy_transfers_under_named_state_reordering_and_rechecks_actions(tmp_path):
    from core.cognition.floor_problem import floor_receipt_matches
    from core.cognition.floor_procedure import analyze_observed_floor_problem
    from core.cognition.procedure import ProcedureRegistry
    from core.cognition.the_floor_she_stands_on import read_back, run

    path = tmp_path / "policy.sqlite3"
    source = _ordered_request(("north", "east"))
    learned = solve_floor_problem(source, memory=FloorPolicyMemory(path))
    assert learned["status"] == "proved" and learned["retention"] == "kept", learned
    assert run(read_back(learned["policy"]), (1, 9)) == 1

    target = _ordered_request(("east", "north"))
    reused = analyze_observed_floor_problem(
        target, ProcedureRegistry(), roots=frozenset({"observed rotated regime"}), memory=FloorPolicyMemory(path),
    )
    assert reused["status"] == "proved" and reused["proof_source"] == "reverified_prior_policy", reused
    assert reused["reuse_attempts"] == 1 and floor_receipt_matches(reused, target)
    assert reused["work"] < solve_floor_problem(target)["work"]
    assert run(read_back(reused["policy"]), (9, 1)) == 1
    assert run(read_back(reused["policy"]), (8, 0)) == 0
    assert all(status == "proved" for status in reused["obligations"].values())
    again = solve_floor_problem(source, memory=FloorPolicyMemory(path))
    assert again["proof_source"] == "reverified_prior_policy" and again["policy"] == learned["policy"]

    restricted = solve_floor_problem(_ordered_request(("east", "north"), [0]), memory=FloorPolicyMemory(path))
    assert restricted["reuse_attempts"] == 1 and restricted["status"] != "proved", restricted
    assert restricted["policy"] is None


def test_a_live_order_legacy_receipt_is_promoted_before_crossing_orders(tmp_path):
    from core.cognition.floor_problem import _digest

    path = tmp_path / "policy.sqlite3"
    request = _ordered_request(("north", "east"))
    old_result = solve_floor_problem(request)
    assert old_result["status"] == "proved", old_result
    model = request.model_dump(mode="json", by_alias=True)["problem"]
    old_family = _digest({"schema": "aura.floor_policy_family.v2", "state_arity": 2, "disturbance_arity": 1,
                          "legal": model["legal"], "successor": model["successor"]})
    memory = FloorPolicyMemory(path)
    assert memory.keep(old_family, {name: old_result[name] for name in ("invariant", "policy")})
    migrated = solve_floor_problem(request, memory=memory)
    assert migrated["proof_source"] == "reverified_prior_policy" and migrated["retention"] == "kept"
    reordered = solve_floor_problem(_ordered_request(("east", "north")), memory=memory)
    assert reordered["proof_source"] == "reverified_prior_policy"
