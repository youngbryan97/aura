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
