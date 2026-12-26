from __future__ import annotations

import json
import signal
import subprocess
import sys
from copy import deepcopy

import pytest

from core.cognition.floor_classes import OpenFloorProgram
from core.cognition.floor_policy_memory import FloorPolicyMemory
from core.cognition.floor_problem import FloorProblemRequest, floor_receipt_matches, solve_floor_problem
from core.cognition.floor_procedure import (
    FLOOR_REQUEST, FLOOR_STATUS, analyze_observed_floor_problem, floor_analysis_backend, register_floor_analysis,
)
from core.cognition.procedure import Backend, ProcedureRegistry
from core.cognition.procedure_execution import execute_procedure
from core.cognition.the_floor_she_stands_on import (
    BELOW, IF, LEFTOVER, MINUS, N, OVER, PLUS, SAME, TIMES, V, build, read_back, run, written_down,
)
from core.runtime.evidence_ancestry import MODEL_ROOT
from interface.routes.chat_floor_analysis import floor_problem_from_message, read_explicit_floor_problem

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("fault", ("limit", "observation"))
def test_exact_worker_aborts_before_solving_without_a_valid_memory_budget(fault):
    child = subprocess.run(
        [sys.executable, "-c", """
import sys

from core.cognition import worked_apart
from core.runtime import resource_observation

if sys.argv[1] == 'limit':
    worked_apart.MOST_BYTES = 0
else:
    def unavailable():
        raise OSError('peak RSS unavailable')
    resource_observation.self_peak_rss_bytes = unavailable

worked_apart._hold_it(2.0)
""", fault],
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert child.returncode == 3, child.stderr


def test_exact_worker_uses_wall_time_even_when_no_cpu_is_running():
    child = subprocess.run(
        [sys.executable, "-c", """
import time

from core.cognition.worked_apart import _hold_it

_hold_it(0.2)
print('worker armed', flush=True)
time.sleep(20)
"""],
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert child.stdout.strip() == "worker armed", child.stderr
    assert child.returncode == -signal.SIGALRM


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ("failed", "partial", "duplicate", "untyped"))
async def test_exact_worker_replies_require_one_complete_result(monkeypatch, fault):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.cognition import worked_apart

    frame = worked_apart._ANSWER + '{"asked":"a problem","answer":"3","how":"by calculation"}'
    output = {
        "failed": frame,
        "partial": frame[:-1],
        "duplicate": f"{frame}\n{frame}",
        "untyped": worked_apart._ANSWER + '{"asked":"a problem","answer":3}',
    }
    result = subprocess.CompletedProcess([], -signal.SIGTERM if fault == "failed" else 0, output[fault], "")
    gateway = SimpleNamespace(run_async=AsyncMock(return_value=result))
    monkeypatch.setattr("core.runtime.subprocess_gateway.get_subprocess_gateway", lambda: gateway)
    monkeypatch.setenv("AURA_TEST_WORKER_PARENT_SECRET", "test-only")
    assert await worked_apart._run_worker("mathematics", {}, within_s=5.0) is None
    child_env = gateway.run_async.await_args.kwargs["env"]
    assert "AURA_TEST_WORKER_PARENT_SECRET" not in child_env
    from core.runtime.state_ownership import state_root

    assert child_env["AURA_STATE_ROOT"] == str(state_root())


@pytest.mark.asyncio
@pytest.mark.parametrize(("exit_code", "reason"), [
    (None, "execution_budget_exhausted"),
    (-signal.SIGALRM, "execution_budget_exhausted"),
    (3, "worker_memory_gate"),
])
async def test_exact_worker_retains_execution_budget_disposition(monkeypatch, exit_code, reason):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.cognition.worked_apart import DeferredWork, _run_worker

    run = (AsyncMock(side_effect=TimeoutError) if exit_code is None
           else AsyncMock(return_value=subprocess.CompletedProcess([], exit_code, "", "")))
    monkeypatch.setattr("core.runtime.subprocess_gateway.get_subprocess_gateway", lambda: SimpleNamespace(run_async=run))
    answer = await _run_worker("mathematics", {}, within_s=5.0)
    assert isinstance(answer, DeferredWork)
    assert answer.admission["reason"] == reason
    assert "before returning a checked result" in answer.explanation


def _regime() -> dict:
    quantity, add, consume = V("stock"), V("add"), V("consume")
    state = ("stock",)

    def term(value, names=state):
        return written_down(build(value, names))

    return {
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "regime", "state": ["stock"], "action": "add", "action_space": [0, 1],
            "disturbances": {"consume": [0, 1]},
            "entry": term(SAME(quantity, N(0))),
            "exit": term(IF(BELOW(quantity, N(10**18)), N(0), N(1))),
            "bad": term(BELOW(quantity, N(0))),
            "legal": term(BELOW(add, N(2)), (*state, "add")),
            "successor": [term(MINUS(PLUS(quantity, add), consume), (*state, "add", "consume"))],
        },
    }


def test_procedure_discovers_an_inductive_domain_without_a_state_space():
    result = analyze_observed_floor_problem(
        FloorProblemRequest.model_validate(_regime()), ProcedureRegistry(), roots=frozenset({"observed model"}),
    )
    assert result["status"] == "proved", result
    assert result["state_space_source"] == "discovered"
    assert result["state_space"] == {"stock": {"start": -1, "stop": 10**18 + 1, "step": 1}}
    assert all(status == "proved" for status in result["obligations"].values())
    assert result["excludes_a_state"] is True
    assert result["discovery_work"] < 400


@pytest.mark.asyncio
async def test_chat_derives_rank_from_exit_and_proves_progress_with_a_state_dependent_action():
    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_preflight import _read_native_chat_answer

    raw = _regime()
    stock, add, consume = V("stock"), V("add"), V("consume")
    target = 10**18
    transition = MINUS(PLUS(PLUS(stock, N(1)), IF(BELOW(stock, N(target // 2)), add, TIMES(add, N(2)))), consume)
    raw["problem"].update(seek_ranking=True, state_space={"stock": {"start": 0, "stop": target + 3}},
                          successor=[written_down(build(transition, ("stock", "add", "consume")))])
    with recording_turn("ranked-regime", phases_available=()) as turn:
        answer = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert answer is not None and answer.status == "floor_proved" and not turn.model_generation
    assert "guarantees an acceptable exit" in answer.text
    receipt = json.loads(answer.text.split("\n```json\n")[1].split("\n```")[0])
    assert receipt["guarantee"] == "eventual_acceptable_exit" and receipt["ranking_source"] == "exit_predicate"
    assert receipt["obligations"]["rank_nonnegative"] == "proved"


def test_unknown_entries_never_become_an_assumed_small_domain():
    raw = _regime()
    raw["problem"]["entry"] = written_down(build(N(1)))
    result = analyze_observed_floor_problem(
        FloorProblemRequest.model_validate(raw), ProcedureRegistry(), roots=frozenset({"observed model"}),
    )
    assert result["status"] == "unresolved"
    assert "entry predicate" in result["reason"]
    assert "policy" not in result


def test_domain_discovery_bounds_conditional_successors_only_where_their_guard_allows():
    raw = _regime()
    stock, cap = V("stock"), N(10**30)
    body = IF(BELOW(cap, stock), TIMES(stock, stock), PLUS(stock, N(1)))
    raw["problem"].update(
        exit=written_down(build(N(0))),
        bad=written_down(build(IF(BELOW(stock, N(0)), N(1), BELOW(cap, stock)), ("stock",))),
        successor=[written_down(build(IF(BELOW(stock, cap), body, cap), ("stock", "add", "consume")))],
    )
    result = analyze_observed_floor_problem(
        FloorProblemRequest.model_validate(raw), ProcedureRegistry(), roots=frozenset({"observed model"}),
    )
    assert result["status"] == "proved", result
    assert result["state_space"] == {"stock": {"start": 0, "stop": 10**30 + 1, "step": 1}}
    assert all(status == "proved" for status in result["obligations"].values())
    assert result["work"] < 2_000


def test_domain_discovery_bounds_a_coupled_integer_successor():
    raw = _regime()
    stock, limit = V("stock"), 10**20
    raw["problem"].update(
        exit=written_down(build(N(0))),
        bad=written_down(build(IF(BELOW(stock, N(0)), N(1), BELOW(N(limit), stock)), ("stock",))),
        successor=[written_down(build(TIMES(MINUS(N(limit), stock), V("consume")), ("stock", "add", "consume")))],
    )
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "proved", result
    assert result["state_space_source"] == "discovered"
    assert result["state_space"] == {"stock": {"start": 0, "stop": limit + 1, "step": 1}}
    assert result["obligations"]["preservation"] == "proved" and result["work"] < 1_000


def test_action_envelope_is_derived_without_an_action_list():
    raw = _regime()
    del raw["problem"]["action_space"]
    raw["problem"]["legal"] = written_down(build(
        IF(BELOW(V("add"), N(0)), N(0), BELOW(V("add"), N(2))), ("stock", "add"),
    ))
    result = analyze_observed_floor_problem(
        FloorProblemRequest.model_validate(raw), ProcedureRegistry(), roots=frozenset({"observed model"}),
    )
    assert result["action_space_source"] == "discovered"
    assert result["actions"] == {"start": 0, "stop": 2, "step": 1}
    assert result["status"] == "proved"


def test_action_discovery_preserves_disjoint_state_dependent_choices():
    raw = _regime()
    stock, action = V("stock"), V("add")
    distant = 10**30
    problem = raw["problem"]
    del problem["action_space"]
    problem.update(
        entry=written_down(build(IF(BELOW(stock, N(0)), N(0), BELOW(stock, N(2))), ("stock",))),
        exit=written_down(build(N(0))),
        bad=written_down(build(IF(BELOW(stock, N(0)), N(1), BELOW(N(1), stock)), ("stock",))),
        legal=written_down(build(IF(SAME(stock, N(0)), SAME(action, N(-distant)), SAME(action, N(distant))),
                                 ("stock", "add"))),
        successor=[written_down(build(stock, ("stock", "add", "consume")))],
    )
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)
    assert result["status"] == "proved", result
    assert result["action_space_source"] == "discovered"
    assert result["actions"] == {"progressions": [
        {"start": -distant, "stop": -distant + 1, "step": 1},
        {"start": distant, "stop": distant + 1, "step": 1},
    ]}
    assert result["obligations"]["legal_witness"] == "proved"
    assert result["work"] < 5_000

    # The second branch has no finite envelope. The common action is still
    # a valid witness under both branches of the actual legality predicate.
    problem["legal"] = written_down(build(IF(SAME(stock, N(0)), SAME(action, N(-distant)), N(1)),
                                         ("stock", "add")))
    guarded = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert guarded["status"] == "proved"
    assert guarded["action_space_source"] == "legality_guard" and guarded["actions"] is None
    assert run(read_back(guarded["policy"]), (1,)) == -distant


def test_a_solved_regime_is_remembered_rebound_and_checked_on_a_new_model(tmp_path):
    path = tmp_path / "policy.sqlite3"

    def solve(raw):
        return analyze_observed_floor_problem(
            FloorProblemRequest.model_validate(raw), ProcedureRegistry(), roots=frozenset({"observed model"}),
            memory=FloorPolicyMemory(path),
        )

    learned = solve(_regime())
    assert learned["proof_source"] == "synthesis" and learned["retention"] == "kept"
    # The same structural problem with a different state name and exit.
    transferred = _regime()
    transferred["problem"]["state"] = ["charge"]
    transferred["problem"]["action_space"] = {"start": 0, "stop": 2}
    transferred["problem"]["exit"] = written_down(build(IF(BELOW(V("charge"), N(10**20)), N(0), N(1)), ("charge",)))
    result = solve(transferred)
    assert result["proof_source"] == "reverified_prior_policy"
    assert result["state_space"]["charge"]["stop"] == 10**20 + 1
    assert result["status"] == "proved"

    prohibited = deepcopy(transferred)
    prohibited["problem"]["action_space"] = [0]
    changed = solve(prohibited)
    assert changed["status"] != "proved" and changed["reuse_attempts"] == 1
    assert changed["proof_source"] == "synthesis"

    transferred["problem"]["bad"] = written_down(build(BELOW(V("charge"), N(1)), ("charge",)))
    changed = solve(transferred)
    assert changed["status"] != "proved"
    assert changed["proof_source"] == "synthesis"


def test_retained_policy_completes_an_unseen_entry_with_less_machinery(tmp_path):
    model = _regime()
    problem = model["problem"]
    stage, action, demand = V("stock"), V("add"), V("consume")
    transition = IF(SAME(stage, N(0)),
                    IF(SAME(action, N(1)), N(1), IF(demand, N(-1), N(1))),
                    IF(SAME(stage, N(1)), IF(SAME(action, N(0)), N(0), N(-1)),
                       IF(SAME(stage, N(2)), N(3), N(-1))))
    problem["state_space"] = {"stock": {"start": -1, "stop": 10**25}}
    problem["exit"] = written_down(build(N(0)))
    problem["successor"] = [written_down(build(transition, ("stock", "add", "consume")))]
    memory = FloorPolicyMemory(tmp_path / "policy.sqlite3")
    learned = solve_floor_problem(FloorProblemRequest.model_validate(model), memory=memory)
    assert learned["status"] == "proved" and learned["refinements"] > 0

    problem["entry"] = written_down(build(SAME(stage, N(1)), ("stock",)))
    request = FloorProblemRequest.model_validate(model)
    warm = solve_floor_problem(request, memory=FloorPolicyMemory(tmp_path / "policy.sqlite3"))
    cold = solve_floor_problem(request)
    assert warm["status"] == cold["status"] == "proved"
    assert warm["proof_source"] == "reverified_prior_policy" and warm["work"] < cold["work"]


def test_reverified_legacy_policy_becomes_available_under_the_new_family(tmp_path):
    from core.cognition.floor_problem import _digest

    raw = _regime()
    problem = raw["problem"]
    request = FloorProblemRequest.model_validate(raw)
    learned = solve_floor_problem(request)
    assert learned["status"] == "proved"
    memory = FloorPolicyMemory(tmp_path / "policy.sqlite3")
    legacy = _digest({"schema": "aura.floor_policy_family.v1", "state_arity": 1,
                      "legal": problem["legal"], "actions": {"values": [0, 1]}, "successor": problem["successor"]})
    assert memory.keep(legacy, {name: learned[name] for name in ("invariant", "policy")})

    migrated = solve_floor_problem(request, memory=memory)
    assert migrated["proof_source"] == "reverified_prior_policy" and migrated["retention"] == "kept"
    problem["action_space"] = {"start": 0, "stop": 2}
    transferred = solve_floor_problem(FloorProblemRequest.model_validate(raw), memory=memory)
    assert transferred["proof_source"] == "reverified_prior_policy"


def test_two_durable_policies_preserve_transfer_to_distinct_regimes(tmp_path):
    path = tmp_path / "policies.sqlite3"

    def fixed_regime(stock: int):
        raw = _regime()
        problem = raw["problem"]
        x = V("stock")
        safe = SAME(x, N(stock))
        problem.update(
            state_space={"stock": [0, 1]}, entry=written_down(build(safe, ("stock",))),
            bad=written_down(build(IF(safe, N(0), N(1)), ("stock",))),
            successor=[written_down(build(x, ("stock", "add", "consume")))],
        )
        return FloorProblemRequest.model_validate(raw)

    first, second = fixed_regime(0), fixed_regime(1)
    a = solve_floor_problem(first, memory=FloorPolicyMemory(path))
    b = solve_floor_problem(second, memory=FloorPolicyMemory(path))
    assert a["status"] == b["status"] == "proved"
    assert b["proof_source"] == "synthesis" and b["reuse_attempts"] == 1
    restored = solve_floor_problem(first, memory=FloorPolicyMemory(path))
    assert restored["status"] == "proved" and restored["proof_source"] == "reverified_prior_policy"
    assert restored["reuse_attempts"] == 2
    assert 0 < restored["reuse_work"] <= first.fuel // 2


def test_a_legacy_recipe_survives_the_first_write_to_the_new_store(tmp_path):
    import hashlib
    import sqlite3

    path = tmp_path / "legacy.sqlite3"
    prior = {"invariant": 1, "policy": 2}
    body = json.dumps(prior)
    connection = sqlite3.connect(path)
    try:
        with connection:
            connection.execute("CREATE TABLE floor_policy (revision INTEGER PRIMARY KEY, family TEXT, body TEXT, digest TEXT)")
            connection.execute("INSERT INTO floor_policy VALUES (1, 'family', ?, ?)",
                               (body, hashlib.sha256(body.encode()).hexdigest()))
    finally:
        connection.close()

    newer = {"invariant": 3, "policy": 4}
    assert FloorPolicyMemory(path).candidates("family") == (prior,)
    assert FloorPolicyMemory(path).keep("family", newer)
    assert FloorPolicyMemory(path).keep("family", newer)
    assert FloorPolicyMemory(path).candidates("family") == (newer, prior)


def test_planner_cannot_promote_a_model_authored_problem_to_evidence():
    registry = ProcedureRegistry()
    procedure = register_floor_analysis(registry)
    execution = execute_procedure(
        registry, procedure.procedure_id, {FLOOR_REQUEST: _regime()},
        backends={Backend.FLOOR: floor_analysis_backend}, closed_types=True,
        state_sources={FLOOR_REQUEST: frozenset({MODEL_ROOT})},
    )
    assert not execution.completed
    assert FLOOR_STATUS not in execution.resulting_state


async def test_explicit_chat_runs_the_planned_solver_and_publishes_its_receipt():
    problem = {
        "schema": "aura.floor_problem.v1", "space": 2,
        "problem": {
            "kind": "minimax",
            "decisions": [
                {"variable": "allocation", "objective": "max", "choices": {"start": 0, "stop": 10**30}},
                {"variable": "cost", "objective": "min", "choices": {"start": 1, "stop": 10**25}},
            ],
            "payoff": written_down(build(MINUS(V("allocation"), V("cost")), ("allocation", "cost"))),
        },
    }
    reply, status = await read_explicit_floor_problem(json.dumps(problem))
    assert status == "floor_proved"
    receipt = json.loads(reply.split("```json\n", maxsplit=1)[1].rsplit("\n```", maxsplit=1)[0])
    assert receipt["value"] == 10**30 - 10**25
    assert receipt["next_action"] == ["allocation", 10**30 - 1]
    assert len(receipt["receipt_sha256"]) == 64

    invalid = deepcopy(problem)
    invalid["problem"]["payoff"]["parts"][0]["value"] = 9
    _, status = await read_explicit_floor_problem(json.dumps(invalid))
    assert status == "invalid_floor_request"
    assert await read_explicit_floor_problem("Here is its schema: " + json.dumps(problem)) is None


async def test_floor_uses_the_observed_problem_after_the_callers_model_changes():
    from core.cognition.floor_problem import floor_receipt_matches
    from core.cognition.floor_procedure import FLOOR_PROBLEM, ObservedFloorProblem
    from core.cognition.her_ways_of_thinking import integer_decision_proof
    from core.cognition.invoking_herself import Concern
    from core.reasoning.quantified_integer_problem import read_quantified_integer_problem

    admitted = FloorProblemRequest.model_validate(read_quantified_integer_problem("max x in [0, 4]: x"))
    expected = admitted.model_copy(deep=True)
    observation = ObservedFloorProblem(admitted, frozenset({"observed problem"}))
    admitted.problem.decisions[0].choices.stop = 10
    assert solve_floor_problem(admitted)["value"] == 9

    receipt = await integer_decision_proof(Concern(
        "max x in [0, 4]: x", "integer decision proof",
        problems={FLOOR_PROBLEM: {"observation": observation}},
    ))
    assert receipt is not None and receipt["value"] == 4
    assert floor_receipt_matches(receipt, expected) and not floor_receipt_matches(receipt, admitted)


async def test_native_chat_answers_a_complete_quantified_math_exercise():
    from interface.routes.chat_preflight import _read_native_chat_answer
    from core.verify.turn_receipt import recording_turn

    with recording_turn("quantified-exercise", phases_available=()) as turn:
        reply = await _read_native_chat_answer("max x ∈ [0, 4] min y in [1, 3]: x × y", None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved"
    assert "exact minimax value is 4" in reply.text
    [observed] = turn.as_dict()["floor_problem_outcomes"]
    assert turn.response_path == "floor_proved"
    assert observed["kind"] == "minimax" and observed["status"] == "proved" and observed["work"] > 0
    assert len(observed["receipt_sha256"]) == 64 and not turn.model_generation
    assert await _read_native_chat_answer("max x in [0, 4]: x + undeclared", None, floor_only=True) is None
    bounded = await _read_native_chat_answer("max x ∈ {0 ≤ x ≤ 4 ∧ x ≠ 4}: x", None, floor_only=True)
    assert bounded is not None and bounded.status == "floor_proved"
    assert bounded.text == "The exact maximum is 3 over the allowed integer choices. One choice attaining it is x = 3."
    minimum = await _read_native_chat_answer("min x in [0, 4]: x", None, floor_only=True)
    assert minimum is not None and minimum.status == "floor_proved"
    assert minimum.text == "The exact minimum is 0 over the allowed integer choices. One choice attaining it is x = 0."

    tied = await _read_native_chat_answer("max x in [0, 19]: x*(19-x)", None, floor_only=True)
    assert tied is not None and tied.status == "floor_proved"
    assert tied.text == ("The exact maximum is 90 over the allowed integer choices. "
                         "Both x = 9 and x = 10 attain it by reflection.")
    unequal = await _read_native_chat_answer("max x in [0, 19]: x*(20-x)", None, floor_only=True)
    assert unequal is not None and unequal.status == "floor_proved"
    assert unequal.text == "The exact maximum is 100 over the allowed integer choices. One choice attaining it is x = 10."


async def test_whole_value_question_reaches_the_exact_chat_owner():
    import asyncio

    from core.language.english_grammar import prewarm_english_grammar
    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_preflight import _read_native_chat_answer

    assert await asyncio.to_thread(prewarm_english_grammar)
    question = "What’s max x in [0, 20] min y in [1, 3]: x*y + 20 - x*x?"
    admitted = floor_problem_from_message(question)
    assert admitted is not None
    assert not admitted.show_receipt
    assert await read_explicit_floor_problem(question.removeprefix("What’s "), admitted) is None
    with recording_turn("whole-value-question", phases_available=()) as turn:
        reply = await _read_native_chat_answer(question, None, floor_only=True, floor_input=admitted)

    assert reply is not None and reply.status == "floor_proved"
    assert "exact minimax value is 20" in reply.text
    assert not turn.model_generation


def test_typed_divisibility_binds_every_axis_and_respects_its_exact_check_budget():
    polynomial = PLUS(MINUS(TIMES(TIMES(V("x"), V("x")), V("x")), V("x")),
                      MINUS(TIMES(TIMES(V("y"), V("y")), V("y")), V("y")))
    data = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "divisibility", "variables": ["x", "y"], "divisor": 6,
        "polynomial": written_down(build(polynomial, ("x", "y"))),
    }}
    request = FloorProblemRequest.model_validate(data)
    verified = solve_floor_problem(request)
    assert floor_receipt_matches(verified, request)
    assert verified["status"] == "proved" and verified["checked"] == 5
    assert not floor_receipt_matches(verified, request.model_copy(update={"space": 4}))
    limited = solve_floor_problem(request.model_copy(update={"space": 4}))
    assert limited["status"] == "unresolved" and limited["checked"] == 4

    data["problem"]["divisor"] = 7
    refuted = solve_floor_problem(FloorProblemRequest.model_validate(data))
    assert refuted["status"] == "refuted"
    x, y = (refuted["counterexample"][axis] for axis in ("x", "y"))
    assert (x**3 - x + y**3 - y) % 7 == refuted["remainder"] == 6

    data["problem"]["variables"] = []
    data["problem"]["polynomial"] = written_down(build(N(10)))
    constant = solve_floor_problem(FloorProblemRequest.model_validate(data))
    assert constant["status"] == "refuted" and constant["counterexample"] == {} and constant["remainder"] == 3


@pytest.mark.asyncio
async def test_fixed_divisor_proves_all_compatible_moduli_in_one_worker_turn():
    from math import gcd

    x, y = V("x"), V("y")
    polynomial = PLUS(TIMES(N(6), TIMES(x, MINUS(x, N(1)))),
                      TIMES(N(30), TIMES(y, MINUS(y, N(1)))))
    data = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "fixed_divisor", "variables": ["x", "y"],
        "polynomial": written_down(build(polynomial, ("x", "y"))),
    }}
    request = FloorProblemRequest.model_validate(data)
    proved = solve_floor_problem(request)
    assert floor_receipt_matches(proved, request)
    reference = gcd(*(6 * x * (x - 1) + 30 * y * (y - 1)
                      for x in range(-8, 9) for y in range(-8, 9)))
    assert proved["status"] == "proved" and proved["fixed_divisor"] == str(reference) == "12"
    assert proved["checked"] == 5
    assert solve_floor_problem(request.model_copy(update={"space": 1}))["status"] == "unresolved"
    reply, status = await read_explicit_floor_problem(json.dumps(data))
    assert status == "floor_proved"
    assert "greatest common divisor of all values on the integer lattice is 12" in reply

    data["problem"]["polynomial"] = written_down(build(MINUS(x, x), ("x", "y")))
    zero = solve_floor_problem(FloorProblemRequest.model_validate(data))
    assert zero["status"] == "proved" and zero["fixed_divisor"] == "0"


@pytest.mark.asyncio
async def test_independent_product_proof_does_not_materialize_the_tensor_grid():
    from math import gcd

    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.floor_polynomial_congruence import fixed_polynomial_divisor
    from core.cognition.the_floor_she_stands_on import _Meter, run

    # Two measurements per axis are both zero. The third gives the factor's GCD.
    # The direct grid would make 3**16 readings and expand 2**16 monomials.
    axes = tuple(f"axis_{index}" for index in range(16))
    factors = [TIMES(V(axis), MINUS(V(axis), N(1))) for axis in axes]
    product = factors[0]
    for factor in factors[1:]:
        product = TIMES(product, factor)
    program = OpenFloorProgram(build(product, axes), axes)
    proof = fixed_polynomial_divisor(program, meter=_Meter(100_000, integer_bits=4096), space=3)
    assert proof is not None and proof.checked == 3 and proof.divisor == 2 ** 16
    assert proof.reused_factors == 15
    modulus = 3 * 2 ** 10
    point = proof.counterexample(modulus)
    assert point is not None and run(program.code, point) % modulus != 0
    assert proof.counterexample(2 ** 16) is None
    assert fixed_polynomial_divisor(program, meter=_Meter(100_000), space=2) is None
    clipped = fixed_polynomial_divisor(program, meter=_Meter(100_000), space=5,
                                       axis_counts=(2,) + (10,) * 15)
    assert clipped is not None and clipped.divisor == 0

    data = {"schema": "aura.floor_problem.v1", "space": 3, "problem": {
        "kind": "fixed_divisor", "variables": list(axes),
        "polynomial": written_down(program.code),
    }}
    request = FloorProblemRequest.model_validate(data)
    receipt = solve_floor_problem(request)
    assert floor_receipt_matches(receipt, request)
    assert receipt["fixed_divisor"] == "65536"
    assert receipt["proof_method"] == "independent_product" and receipt["checked"] == 3
    reply, status = await read_explicit_floor_problem(json.dumps(data))
    assert status == "floor_proved" and "needed 3 evaluations" in reply

    # A direct divisibility question uses the same three measurements.
    data["problem"].update(kind="divisibility", divisor=2 ** 16)
    direct = FloorProblemRequest.model_validate(data)
    proved = solve_floor_problem(direct)
    assert floor_receipt_matches(proved, direct)
    assert proved["status"] == "proved" and proved["checked"] == 3
    assert proved["proof_method"] == "independent_product" and proved["reused_factors"] == 15
    data["problem"]["divisor"] = modulus
    counterexample = solve_floor_problem(FloorProblemRequest.model_validate(data))
    assert counterexample["status"] == "refuted"
    witness = tuple(counterexample["counterexample"][axis] for axis in reversed(axes))
    assert run(program.code, witness) % modulus == counterexample["remainder"] != 0

    # A product of two different factors needs a combined counterexample
    # even where each factor has several possible residues.
    names = ("x", "y")
    code = build(TIMES(PLUS(TIMES(N(2), V("x")), N(4)),
                       PLUS(TIMES(N(3), V("y")), N(9))), names)
    small = fixed_polynomial_divisor(OpenFloorProgram(code, names), meter=_Meter(4000))
    assert small is not None
    assert small.divisor == gcd(*((2*x + 4) * (3*y + 9) for x in range(-2, 4) for y in range(-2, 4)))
    for modulus in range(1, 31):
        witness = small.counterexample(modulus)
        assert (witness is None) == (small.divisor % modulus == 0)
        if witness is not None:
            assert run(code, witness) % modulus != 0


@pytest.mark.asyncio
async def test_fixed_divisor_follows_an_affine_lattice_with_shared_parameters():
    x, y = V("x"), V("y")
    data = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "fixed_divisor", "variables": ["x", "y"],
        "polynomial": written_down(build(TIMES(x, y), ("x", "y"))),
    }}
    ordinary = FloorProblemRequest.model_validate(data)
    assert solve_floor_problem(ordinary)["fixed_divisor"] == "1"
    data["problem"]["lattice"] = {"parameters": ["u", "v"], "coordinates": {
        "x": {"coefficients": {"u": 2, "v": 2}, "offset": 1},
        "y": {"coefficients": {"u": 4, "v": -4}, "offset": 4},
    }}
    lattice = FloorProblemRequest.model_validate(data)
    proof = solve_floor_problem(lattice)
    assert proof["fixed_divisor"] == "4"
    assert floor_receipt_matches(proof, lattice)
    assert not floor_receipt_matches(proof, ordinary)
    assert solve_floor_problem(lattice.model_copy(update={"fuel": 1}))["status"] == "unresolved"
    reply, status = await read_explicit_floor_problem(json.dumps(data))
    assert status == "floor_proved"
    assert "all values on the supplied affine lattice is 4" in reply

    data["problem"]["lattice"]["coordinates"].pop("y")
    invalid = FloorProblemRequest.model_validate(data)
    with pytest.raises(ValueError, match="map for each polynomial input"):
        solve_floor_problem(invalid)


@pytest.mark.asyncio
async def test_fixed_divisor_reuses_a_small_newton_grid_for_a_clipped_lattice():
    from math import gcd

    x, y = V("x"), V("y")
    polynomial = PLUS(TIMES(x, MINUS(x, N(1))), TIMES(N(6), TIMES(y, MINUS(y, N(1)))))
    data = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "fixed_divisor", "variables": ["x", "y"],
        "polynomial": written_down(build(polynomial, ("x", "y"))),
        "lattice": {"parameters": ["u", "v"], "counts": {"u": 2, "v": 10 ** 62},
                    "coordinates": {"x": {"coefficients": {"u": 1}, "offset": 0},
                                    "y": {"coefficients": {"v": 1}, "offset": -3}}},
    }}
    request = FloorProblemRequest.model_validate(data)
    proof = solve_floor_problem(request)
    independent = gcd(*(x * (x - 1) + 6 * y * (y - 1)
                        for x in range(2) for y in range(-3, 5)))
    assert proof["status"] == "proved" and proof["fixed_divisor"] == str(independent) == "12"
    assert proof["checked"] == 4
    assert floor_receipt_matches(proof, request)

    reply, status = await read_explicit_floor_problem(json.dumps(data))
    assert status == "floor_proved"
    assert "specified part of the affine lattice is 12" in reply

    lattice = data["problem"]["lattice"]
    lattice["counts"] = {"u": 2}
    mixed = FloorProblemRequest.model_validate(data)
    assert solve_floor_problem(mixed)["fixed_divisor"] == "12"
    assert not floor_receipt_matches(proof, mixed)

    lattice["counts"] = {"u": 2, "v": 1}
    lattice["coordinates"]["y"]["offset"] = 0
    assert solve_floor_problem(FloorProblemRequest.model_validate(data))["fixed_divisor"] == "0"

    lattice["counts"] = {"undeclared": 2}
    with pytest.raises(ValueError, match="must name a lattice parameter"):
        solve_floor_problem(FloorProblemRequest.model_validate(data))


def test_divisibility_skips_terms_that_vanish_at_a_grid_point():
    variables = tuple(f"x{axis}" for axis in range(32))
    terms = [MINUS(TIMES(TIMES(axis, axis), axis), axis) for axis in map(V, variables)]
    while len(terms) > 1:
        terms = [PLUS(left, right) for left, right in zip(terms[::2], terms[1::2], strict=True)]
    data = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "divisibility", "variables": list(variables), "divisor": 6,
        "polynomial": written_down(build(terms[0], variables)),
    }}

    request = FloorProblemRequest.model_validate(data)
    proved = solve_floor_problem(request)
    assert floor_receipt_matches(proved, request)
    assert proved["status"] == "proved"
    assert proved["checked"] == 1 + 2 * len(variables)
    assert proved["work"] < 50_000

    data["problem"]["divisor"] = 7
    request = FloorProblemRequest.model_validate(data)
    refuted = solve_floor_problem(request)
    assert floor_receipt_matches(refuted, request)
    assert refuted["status"] == "refuted"
    assert refuted["counterexample"].keys() == set(variables)
    assert sum(value**3 - value for value in refuted["counterexample"].values()) % 7 == refuted["remainder"] == 6


def test_mixed_factorials_remove_coupled_points_from_the_required_grid():
    x, y = V("x"), V("y")
    polynomial = PLUS(TIMES(TIMES(x, MINUS(x, N(1))), TIMES(y, MINUS(y, N(1)))), TIMES(N(4), TIMES(x, y)))
    data = {"schema": "aura.floor_problem.v1", "space": 8, "problem": {
        "kind": "divisibility", "variables": ["x", "y"], "divisor": 4,
        "polynomial": written_down(build(polynomial, ("x", "y"))),
    }}
    proved = solve_floor_problem(FloorProblemRequest.model_validate(data))
    assert proved["status"] == "proved" and proved["checked"] == 8
    assert all((x * (x - 1) * y * (y - 1) + 4*x*y) % 4 == 0 for x in range(-4, 4) for y in range(-4, 4))

    data["space"], data["problem"]["divisor"] = 9, 8
    refuted = solve_floor_problem(FloorProblemRequest.model_validate(data))
    assert refuted["status"] == "refuted"
    x, y = (refuted["counterexample"][name] for name in ("x", "y"))
    assert (x * (x - 1) * y * (y - 1) + 4*x*y) % 8 == refuted["remainder"] == 4



async def test_written_divisibility_proves_named_integer_axes_and_retains_a_counterexample():
    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_preflight import _read_native_chat_answer

    polynomial = "(bay^2 - bay) * (rack^2 - rack)"
    question = f"Is {polynomial} divisible by 4 for all integers bay and rack?"
    with recording_turn("two-axes-proof", phases_available=()) as turn:
        proved = await _read_native_chat_answer(question, None, floor_only=True)
    assert proved is not None and proved.status == "floor_proved"
    assert "divisible by 4 for every integer assignment" in proved.text
    observed, = turn.as_dict()["floor_problem_outcomes"]
    assert observed["kind"] == "divisibility" and not turn.model_generation

    with recording_turn("two-axes-counterexample", phases_available=()) as turn:
        refuted = await _read_native_chat_answer(
            f"8 divides {polynomial} for every integer bay and rack.", None, floor_only=True,
        )
    assert refuted is not None and refuted.status == "floor_refuted"
    assert "At bay = 2, rack = 2, it leaves a remainder of 4" in refuted.text
    assert not turn.model_generation

    for changed in (
        question.replace("bay and rack", "bay and bay"),
        question.replace("bay and rack", "bay"),
        question.replace("all integers", "positive integers"),
        question.replace("bay and rack", "bay and rack where rack > bay"),
        question + " Also describe the packing procedure.",
    ):
        assert floor_problem_from_message(changed) is None


async def test_native_chat_receives_the_divisibility_worker_receipt():
    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_preflight import _read_native_chat_answer

    with recording_turn("polynomial-property", phases_available=()) as turn:
        refuted = await _read_native_chat_answer("Is n^3 - n divisible by 7?", None, floor_only=True)
    assert refuted is not None and refuted.status == "floor_refuted"
    assert "At n = 2, it leaves a remainder of 6" in refuted.text
    [observed] = turn.as_dict()["floor_problem_outcomes"]
    assert observed["kind"] == "divisibility" and observed["status"] == "refuted" and observed["work"] > 0
    assert len(observed["receipt_sha256"]) == 64 and not turn.model_generation

    with recording_turn("integer-grid-proof", phases_available=()) as turn:
        proved = await _read_native_chat_answer("Is n^3 - n divisible by 6?", None, floor_only=True)
    assert proved is not None and proved.status == "floor_proved"
    assert "I checked 3 integer assignments." in proved.text
    assert "integer combination of those checked values" in proved.text
    assert not turn.model_generation


async def test_owner_chat_executes_an_exactly_bound_floor_instruction(monkeypatch):
    import json
    from uuid import uuid4

    from starlette.requests import Request

    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat, chat_bound_self, chat_floor_analysis, chat_registered_binding, chat_what_is_asked

    def no_model(*_args, **_kwargs):
        pytest.fail("A typed Floor request does not require model generation.")

    async def no_other_reader(*_args, **_kwargs):
        pytest.fail("A complete Floor request reached another registered reader.")

    monkeypatch.setattr(chat_what_is_asked, "her_client", no_model)
    monkeypatch.setattr(chat_bound_self, "run_bound_self_description", no_other_reader)
    monkeypatch.setattr(chat_registered_binding, "run_registered_binding", no_other_reader)
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    problem = "max x in [0, 2] min y in [0, 1]: 3*x - y"
    cases = [
        (f"Solve {problem}", "exact minimax value is 5"),
        (f"Could you solve {problem}?", "exact minimax value is 5"),
        (f"Please, solve: {problem}", "exact minimax value is 5"),
        ("What's the margin under optimal play? After seeing x, Jo picks an integer y from 0 through 1. "
         "The margin is (x-y)^2. Mei chooses an integer x from 0 to 1 to maximize the margin. "
         "Jo tries to minimize the margin.", "exact minimax value is 0"),
        ("Is n^5 - n divisible by 30 for all integers n?", "divisible by 30 for every integer assignment"),
    ]
    for question, expected in cases:
        admitted = await chat_floor_analysis.read_floor_input(question)
        assert admitted is not None and not admitted.show_receipt
        session = f"floor-command-{uuid4().hex}"
        body = chat.ChatRequest(message=question, session_id=session)
        request = Request({
            "type": "http", "method": "POST", "path": "/api/chat", "scheme": "http",
            "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
            "headers": [
                (b"host", b"127.0.0.1:8000"), (b"origin", b"http://127.0.0.1:8000"),
                (b"x-aura-surface", b"desktop-ui"), (b"x-idempotency-key", session.encode()),
            ],
        })
        answer = json.loads((await chat.api_chat(body, request, None, None)).body)
        assert answer["status"] == "floor_proved"
        assert expected in answer["response"]
        if "Jo picks" in question:
            assert answer["response"].index("Mei chooses") < answer["response"].index("Jo chooses")


async def test_floor_admission_leaves_the_event_loop_and_skips_nonformal_turns(monkeypatch):
    import threading

    from interface.routes import chat_floor_analysis

    loop_thread = threading.get_ident()
    calls = []

    def read(message):
        assert threading.get_ident() != loop_thread
        calls.append(message)
        return floor_problem_from_message(message)

    from core.cognition import floor_execution

    monkeypatch.setattr(floor_execution, "floor_problem_from_message", read)
    assert await chat_floor_analysis.read_floor_input("What did you work on today?") is None
    question = "max x in [0, 4]: x"
    packet = await chat_floor_analysis.read_floor_input(question)
    assert packet == floor_problem_from_message(question)
    assert calls == [question]


async def test_owner_chat_preserves_a_timed_out_floor_read_without_rerouting(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from core.cognition import floor_execution
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat, chat_bound_self, chat_registered_binding

    denied = AsyncMock(side_effect=AssertionError("a deferred Floor read must keep its original turn"))
    monkeypatch.setattr(chat_bound_self, "run_bound_self_description", denied)
    monkeypatch.setattr(chat_registered_binding, "run_registered_binding", denied)
    monkeypatch.setattr(chat, "read_what_this_turn_asks", denied)
    monkeypatch.setattr(floor_execution, "run_interactive_cpu", AsyncMock(side_effect=TimeoutError))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_kwargs: SimpleNamespace(verdict=Verdict.APPROVE)))

    request = SimpleNamespace(headers={"X-Idempotency-Key": f"floor-timeout-{uuid4().hex}"}, client=SimpleNamespace(host="test"))
    body = chat.ChatRequest(message="Solve max x in [0, 40]: x*(40-x)")
    answer = json.loads((await chat.api_chat(body, request, None, None)).body)
    assert answer["status"] == "floor_input_deferred"
    assert "reader ran out of time" in answer["response"]
    assert answer["delivery_state"] == "completed"
    assert answer["live_turn_contract"]["semantic_completion_satisfied"] is False
    assert answer["live_turn_contract"]["model_generation_used"] is False
    denied.assert_not_awaited()


def test_floor_answer_ownership_requires_every_part_of_the_request():
    for text in (
        'What is "max x in [0, 4]: x"?',
        "What isn't max x in [0, 4]: x?",
        "Who is max x in [0, 4]: x?",
        "Repeat max x in [0, 4]: x",
        "I saw max x in [0, 4]: x",
        "Do you solve max x in [0, 4]: x?",
        "Could I solve max x in [0, 4]: x?",
        "You could solve max x in [0, 4]: x",
        "Do not solve max x in [0, 4]: x",
        'Solve "max x in [0, 4]: x',
        "If you have time, solve max x in [0, 4]: x",
        "Solve max x in [0, 4]: x. Then read the next problem.",
        "What is max x in [0, 4]: x? Explain your approach.",
        "What is max x in [0, 4]: x and min y in [1, 3]: y?",
        "max x in [0, 4]: x # and explain the method",
        "max x in [0, 4]: x\n# Also do something else.",
        'Repeat "n^3 is divisible by 6"',
        "n^3 - n is divisible by 6 for positive n",
        "Is n^3 - n divisible by 6? Also explain my last result.",
        "Continue on.",
    ):
        assert floor_problem_from_message(text) is None, text


async def test_parsed_floor_request_cannot_be_applied_to_another_turn_message():
    text = "max x in [0, 4]: x"
    packet = floor_problem_from_message(text)
    assert packet is not None
    assert await read_explicit_floor_problem("max x in [0, 10]: x", packet) is None
    reply, status = await read_explicit_floor_problem(text, packet)
    assert status == "floor_proved" and reply == (
        "The exact maximum is 4 over the allowed integer choices. One choice attaining it is x = 4."
    )



async def test_own_time_routes_and_settles_an_exact_problem_without_language_model(monkeypatch):
    import pytest

    from core.agency.her_inquiries import Inquiry
    from interface.routes import chat_what_is_asked, her_own_time

    def no_model():
        pytest.fail("the native proof request reached the model reader")

    async def no_search(_words):
        pytest.fail("the native proof request reached external retrieval")

    monkeypatch.setattr(chat_what_is_asked, "her_client", no_model)
    monkeypatch.setattr(her_own_time, "_pages", no_search)
    text = "max x ∈ {0 ≤ x ≤ 20 ∧ x ≠ 20}: x"
    assert await her_own_time._asks(text) == "known"

    inquiry = Inquiry(text)
    checked = await her_own_time._looks(inquiry, lambda _: None)
    assert checked.got == 1.0 and inquiry.is_done
    answer = Inquiry.of(inquiry.kept()).questions[0].evidence
    assert answer is not None and answer.matches(text)
    assert answer.answer == "The exact maximum is 19 over the allowed integer choices. One choice attaining it is x = 19."
    [witness] = answer.readings
    assert witness.address == "program:floor/" + witness.digest
    assert witness.artifact["value"] == 19
    kept = inquiry.kept()
    proof = kept["questions"][0]["evidence"]
    proof["answer"] = proof["readings"][0]["excerpt"] = "A summary kept by an older renderer."
    proof["claim_value"] = "holds"
    restored = Inquiry.of(kept).questions[0].evidence
    assert restored is not None and restored.matches(text)
    assert restored.answer == restored.readings[0].excerpt == answer.answer
    assert restored.claim_value is None

    from dataclasses import replace

    assert not replace(answer, answer="The exact maximum is 20.").matches(text)
    kept["questions"][0]["evidence"]["readings"][0]["artifact"]["value"] = 20
    assert not Inquiry.of(kept).is_done
    evidence = inquiry.kept()["questions"][0]["evidence"]
    evidence["readings"][0].pop("artifact")
    from core.epistemics.checked_answer import AnswerEvidence

    assert not AnswerEvidence.of(evidence).matches(text)

    async def unavailable(_concern):
        return None

    monkeypatch.setattr("core.cognition.her_ways_of_thinking.integer_decision_proof", unavailable)
    interrupted = Inquiry(text)
    deferred = await her_own_time._looks(interrupted, lambda _: None)
    assert deferred.waiting and deferred.got == 0
    interrupted = Inquiry.of(interrupted.kept())
    assert interrupted.next() is not None and not interrupted.is_done


def test_minimax_derives_a_huge_disconnected_action_space_from_its_predicate():
    limit = 10**32
    action = V("choice")
    possible = IF(BELOW(action, N(0)), N(0),
                  IF(BELOW(N(limit), action), N(0), IF(SAME(action, N(limit // 2)), N(0), N(1))))
    raw = {"schema": "aura.floor_problem.v1", "space": 8, "problem": {
        "kind": "minimax", "decisions": [{"variable": "choice", "objective": "max",
                                           "where": written_down(build(possible, ("choice",)))}],
        "payoff": written_down(build(action, ("choice",))),
    }}
    answer = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert answer["status"] == "proved", answer
    assert answer["value"] == limit and answer["possible_sequences"] == str(limit)
    assert answer["next_action"] == ("choice", limit)
    assert answer["discovered_choices"]["choice"] == {"progressions": [
        {"start": 0, "stop": limit // 2, "step": 1},
        {"start": limit // 2 + 1, "stop": limit + 1, "step": 1},
    ]}
    raw["problem"]["decisions"] = [{"variable": "choice", "objective": "min",
                                    "choices": answer["discovered_choices"]["choice"]}]
    transferred = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert transferred["status"] == "proved" and transferred["value"] == 0
    assert transferred["possible_sequences"] == answer["possible_sequences"]



def test_the_runtime_receipt_binds_value_and_witness_to_the_same_observed_history():
    from core.cognition.floor_problem import floor_receipt_matches

    def at(value):
        return FloorProblemRequest.model_validate({
            "schema": "aura.floor_problem.v1",
            "problem": {
                "kind": "minimax",
                "decisions": [
                    {"variable": "x", "objective": "max", "choices": [1, 9]},
                    {"variable": "y", "objective": "min", "choices": [0, 2]},
                ],
                "observed_prefix": [value],
                "payoff": written_down(build(MINUS(V("x"), V("y")), ("x", "y"))),
            },
        })

    current = at(1)
    receipt = solve_floor_problem(current)
    assert receipt["status"] == "proved"
    assert receipt["observed_prefix"] == [1] and receipt["value"] == -1 and receipt["next_action"] == ("y", 2)
    assert floor_receipt_matches(receipt, current) and not floor_receipt_matches(receipt, at(9))


def test_a_related_policy_transfers_across_named_domains_and_is_checked_again(tmp_path):
    path = tmp_path / "policy.sqlite3"

    def problem(name, action, amount, *, unsafe=False):
        state = (name,)
        let_in = SAME(V(name), N(0))
        legal = SAME(V(action), N(amount))
        successor = IF(legal, V(name), N(-1))
        return FloorProblemRequest.model_validate({
            "schema": "aura.floor_problem.v1",
            "problem": {
                "kind": "regime", "state": list(state), "state_space": {name: [0, 1]},
                "action": action, "action_space": [amount], "entry": written_down(build(let_in, state)),
                "exit": written_down(build(N(0), state)),
                "bad": written_down(build(let_in if unsafe else BELOW(V(name), N(0)), state)),
                "legal": written_down(build(legal, (*state, action))),
                "successor": [written_down(build(successor, (*state, action)))],
            },
        })

    warehouse = solve_floor_problem(problem("inventory", "order", 7), memory=FloorPolicyMemory(path))
    assert warehouse["status"] == "proved" and warehouse["proof_source"] == "synthesis"

    workload = problem("queue", "allocate", 11)
    staged = solve_floor_problem(workload, memory=FloorPolicyMemory(path))
    assert staged["status"] == "proved" and staged["proof_source"] == "reverified_analogue"
    assert staged["policy"] == written_down(build(N(11), ("queue",)))
    assert staged["reuse_attempts"] == 1

    warm = solve_floor_problem(workload, memory=FloorPolicyMemory(path))
    assert warm["status"] == "proved" and warm["proof_source"] == "reverified_prior_policy"

    unsafe = solve_floor_problem(problem("queue", "allocate", 13, unsafe=True), memory=FloorPolicyMemory(path))
    assert unsafe["status"] == "refuted" and unsafe["policy"] is None
    assert unsafe["reuse_attempts"] >= 1


def test_wide_action_domain_composes_locally_verified_witnesses():
    raw = _regime()
    stock, action = V("stock"), V("add")
    problem = raw["problem"]
    problem.update(
        action_space={"start": 0, "stop": 10**30},
        state_space={"stock": {"start": 0, "stop": 10**22}},
        exit=written_down(build(N(0))),
        legal=written_down(build(
            IF(SAME(stock, N(0)), SAME(action, PLUS(stock, N(7))), SAME(action, PLUS(stock, N(11)))),
            ("stock", "add"),
        )),
        successor=[written_down(build(stock, ("stock", "add", "consume")))],
    )
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))

    assert result["status"] == "proved", result
    assert result["action_search"] == "symbolic_witnesses"
    assert result["witness_candidates"] < 10
    assert result["work"] < 5_000
    assert all(status == "proved" for status in result["obligations"].values())
    policy = read_back(result["policy"])
    assert run(policy, (0,)) == 7
    assert run(policy, (1,)) == 12
    assert run(policy, (10**22 - 1,)) == 10**22 + 10


def test_a_failed_witness_search_cannot_refute_unvisited_actions():
    raw = _regime()
    problem = raw["problem"]
    problem.update(
        action_space={"start": 0, "stop": 13 * 10**30},
        state_space={"stock": {"start": 0, "stop": 10**22}},
        exit=written_down(build(N(0))),
        legal=written_down(build(SAME(LEFTOVER(TIMES(V("add"), V("add")), N(13)), N(12)), ("stock", "add"))),
        successor=[written_down(build(V("stock"), ("stock", "add", "consume")))],
    )
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))

    assert result["status"] == "unresolved", result
    assert result["action_search"] == "symbolic_witnesses"
    assert result["obligations"]["legal_witness"] == "refuted"
    rejected = result["last_candidate_evidence"]["legal_witness"]
    assert rejected["counterexample"] == {"stock": 0}
    assert rejected["populations"]["fails"]["count"] == "1"
    assert result["policy"] is None


async def test_wide_witness_uses_safety_and_disturbance_extrema():
    raw = _regime()
    stock, action, loss = V("stock"), V("add"), V("consume")
    worst_loss = 10**17
    lower, upper = 10, 10 + worst_loss
    raw["problem"].update(
        action_space={"start": 0, "stop": 10**30},
        state_space={"stock": {"start": 0, "stop": 10**22}},
        disturbances={"consume": {"start": 0, "stop": worst_loss + 1}},
        entry=written_down(build(SAME(stock, N(lower)), ("stock",))),
        exit=written_down(build(N(0))),
        bad=written_down(build(IF(BELOW(stock, N(lower)), N(1), BELOW(N(upper), stock)), ("stock",))),
        legal=written_down(build(N(1))),
        successor=[written_down(build(MINUS(MINUS(action, stock), loss), ("stock", "add", "consume")))],
    )
    reply, status = await read_explicit_floor_problem(json.dumps(raw))
    assert status == "floor_proved"
    result = json.loads(reply.split("```json\n", maxsplit=1)[1].rsplit("\n```", maxsplit=1)[0])
    assert result["status"] == "proved", result
    assert result["action_search"] == "symbolic_witnesses"
    assert result["obligations"]["preservation"] == "proved"
    evidence = result["last_candidate_evidence"]["preservation"]
    assert evidence["populations"]["holds"]["count"] == str(10**22 * (worst_loss + 1))
    assert result["work"] < 10_000
    policy = read_back(result["policy"])
    assert run(policy, (lower,)) == lower + upper
    assert run(policy, (upper,)) == 2 * upper


def test_wide_witness_can_narrow_an_invariant_without_declaring_other_states_impossible():
    raw = _regime()
    stock, action = V("stock"), V("add")
    raw["problem"].update(
        action_space={"start": 0, "stop": 13 * 10**30},
        state_space={"stock": {"start": 0, "stop": 10**22}},
        exit=written_down(build(N(0))),
        legal=written_down(build(
            IF(SAME(stock, N(0)), SAME(action, N(123)), SAME(LEFTOVER(TIMES(action, action), N(13)), N(12))),
            ("stock", "add"),
        )),
        successor=[written_down(build(stock, ("stock", "add", "consume")))],
    )
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "proved", result
    assert result["refinements"] == 1 and result["excludes_a_state"] is True
    assert run(read_back(result["policy"]), (0,)) == 123
    assert run(read_back(result["invariant"]), (1,)) == 0


def test_wide_witness_solves_affine_congruence_on_declared_progressions():
    raw = _regime()
    action = V("add")
    start = 10**30 + 1
    raw["problem"].update(
        action_space={"progressions": [
            {"start": 0, "stop": 10**30, "step": 6},
            {"start": start, "stop": 10**31, "step": 5},
        ]},
        state_space={"stock": {"start": 0, "stop": 10**22}},
        exit=written_down(build(N(0))),
        legal=written_down(build(SAME(LEFTOVER(TIMES(N(4), action), N(18)), N(8)), ("stock", "add"))),
        successor=[written_down(build(V("stock"), ("stock", "add", "consume")))],
    )
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))

    assert result["status"] == "proved", result
    assert result["obligations"]["legal_witness"] == "proved"
    assert result["work"] < 5_000
    selected = run(read_back(result["policy"]), (0,))
    assert start <= selected < start + 9 * 5
    assert (selected - start) % 5 == 0 and (4 * selected) % 18 == 8


def test_coupled_legality_discovers_wide_actions_without_a_declared_state_or_action_space():
    raw = _regime()
    stock, action = V("stock"), V("add")
    half, gap = 10**22, 10**30
    problem = raw["problem"]
    del problem["action_space"]
    problem.update(
        exit=written_down(build(N(0))),
        bad=written_down(build(IF(BELOW(stock, N(0)), N(1), BELOW(N(2 * half - 1), stock)), ("stock",))),
        legal=written_down(build(
            IF(BELOW(stock, N(half)), SAME(action, MINUS(N(5), stock)), SAME(action, PLUS(N(gap), stock))),
            ("stock", "add"),
        )),
        successor=[written_down(build(stock, ("stock", "add", "consume")))],
    )
    answer = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert answer["status"] == "proved", answer
    assert answer["state_space_source"] == answer["action_space_source"] == "discovered"
    assert answer["actions"] == {"progressions": [
        {"start": 6 - half, "stop": 6, "step": 1},
        {"start": gap + half, "stop": gap + 2 * half, "step": 1},
    ]}
    policy = read_back(answer["policy"])
    assert run(policy, (0,)) == 5
    assert run(policy, (half - 1,)) == 6 - half
    assert run(policy, (half,)) == gap + half

    # An independently declared state envelope grounds the same projection.
    problem["state_space"] = {"stock": {"start": 0, "stop": 2 * half}}
    problem["bad"] = written_down(build(N(0)))
    declared = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert declared["status"] == "proved", declared
    assert declared["actions"] == answer["actions"]


def test_safety_and_successors_can_prove_one_policy_without_bounding_all_legal_actions():
    raw = _regime()
    stock, action, loss = V("stock"), V("add"), V("consume")
    width = 10**17
    lower, upper = 10, 10 + width
    del raw["problem"]["action_space"]
    raw["problem"].update(
        disturbances={"consume": {"start": 0, "stop": width + 1}},
        entry=written_down(build(SAME(stock, N(lower)), ("stock",))),
        exit=written_down(build(N(0))),
        bad=written_down(build(IF(BELOW(stock, N(lower)), N(1), BELOW(N(upper), stock)), ("stock",))),
        legal=written_down(build(N(1))),
        successor=[written_down(build(MINUS(MINUS(action, stock), loss), ("stock", "add", "consume")))],
    )
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)
    assert result["status"] == "proved", result
    assert result["action_space_source"] == "legality_guard" and result["actions"] is None
    assert result["state_space"] == {"stock": {"start": lower, "stop": upper + 1, "step": 1}}
    assert all(status == "proved" for status in result["obligations"].values())
    assert run(read_back(result["policy"]), (lower,)) == lower + upper

    # The same candidate state space must not stand in for a closure proof.
    raw["problem"]["successor"] = [written_down(build(PLUS(stock, N(1)), ("stock", "add", "consume")))]
    changed = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert changed["status"] == "unresolved", changed
    assert changed["policy"] is None


def test_deep_shared_policy_is_replayed_and_returned_without_expanding_its_tree(tmp_path):
    from core.cognition.floor_problem import _digest, _pack_policy_programs, _read_policy_programs
    from core.cognition.the_floor_she_stands_on import Code

    request = FloorProblemRequest.model_validate(_regime())
    problem = _regime()["problem"]
    family = _digest({
        "schema": "aura.floor_policy_family.v2",
        "state_arity": 1,
        "disturbance_arity": 1,
        "legal": problem["legal"],
        "successor": problem["successor"],
    })
    good_region = build(IF(BELOW(V("stock"), N(0)), N(0), N(1)), ("stock",))
    one = Code("a number", value=1)
    shared = one
    for _ in range(120):
        shared = Code("if", (one, shared, shared))
    programs = _pack_policy_programs(good_region, shared)
    assert len(programs["nodes"]) < 130
    path = tmp_path / "proof.sqlite3"
    assert FloorPolicyMemory(path).keep(family, {"programs": programs})
    receipt = solve_floor_problem(request, memory=FloorPolicyMemory(path))
    assert receipt["status"] == "proved", receipt
    assert receipt["proof_source"] == "reverified_prior_policy"
    assert receipt["policy"] is None
    recipe = json.loads(json.dumps({"programs": receipt["proof_programs"]}))
    _, policy = _read_policy_programs(recipe, ("stock",))
    assert run(policy.code, (0,)) == 1

    # Content integrity is not authorization. A well-formed record still
    # cannot read an input that belongs to no field in this proof.
    programs["nodes"][0] = ("the one it was given", 9, ())
    invalid_path = tmp_path / "invalid-proof.sqlite3"
    assert FloorPolicyMemory(invalid_path).keep(family, {"programs": programs})
    independently_solved = solve_floor_problem(request, memory=FloorPolicyMemory(invalid_path))
    assert independently_solved["status"] == "proved"
    assert independently_solved["proof_source"] == "synthesis"


@pytest.mark.asyncio
async def test_natural_fixed_divisor_question_binds_all_axes_and_keeps_its_proof():
    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_preflight import _read_native_chat_answer

    question = ("What is the greatest common divisor of all values of "
                "bay * rack * (bay - 1) * (rack - 1) for all integers bay and rack?")
    with recording_turn("independent-products", phases_available=()) as turn:
        reply = await _read_native_chat_answer(question, None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved"
    assert "all values on the integer lattice is 4" in reply.text
    assert "needed 3 evaluations" in reply.text
    observed, = turn.as_dict()["floor_problem_outcomes"]
    assert observed["kind"] == "fixed_divisor" and not turn.model_generation
    assert floor_problem_from_message(question.replace("all integers", "positive integers")) is None
    assert floor_problem_from_message(question.replace("bay and rack?", "bay?")) is None
    assert floor_problem_from_message(question + " Also summarize a file.") is None
    assert floor_problem_from_message(question.replace("bay and rack?", "bay AND rack?")) is not None


def test_floor_worker_plans_and_executes_a_request_bound_check(monkeypatch):
    from core.cognition import floor_procedure as floor

    registry = ProcedureRegistry()
    request = FloorProblemRequest.model_validate(_regime())
    original = floor.execute_procedure_plan
    observed = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(floor, "execute_procedure_plan", record)
    roots = frozenset({"observed transition"})
    checked = analyze_observed_floor_problem(request, registry, roots=roots)
    check, solve = floor.register_floor_procedures(registry)
    assert observed[0].plan.procedure_ids == (solve.procedure_id, check.procedure_id)
    assert observed[0].execution.state_sources[floor.FLOOR_CHECKED] == roots
    assert floor_receipt_matches(checked, request)

    other = request.model_copy(update={"space": request.space + 1})
    monkeypatch.setattr(floor, "solve_floor_problem", lambda *a, **k: checked)
    with pytest.raises(ValueError, match="does not match the admitted request"):
        analyze_observed_floor_problem(other, registry, roots=roots)
    assert floor.FLOOR_CHECKED not in observed[-1].execution.resulting_state


def test_recursively_compounded_floor_proof_keeps_an_exact_product():
    component = {
        "kind": "minimax",
        "decisions": [
            {"variable": "supplier", "objective": "max", "choices": [0, 1]},
            {"variable": "usage", "objective": "min", "choices": [0, 1]},
        ],
        "payoff": written_down(OpenFloorProgram.from_expression(
            IF(SAME(V("supplier"), N(1)), MINUS(N(3), V("usage")), V("usage")),
            ("supplier", "usage"),
        ).code),
    }
    outer_count = 10**18
    group = {"name": "allocation", "copies": 4, "game": component}
    spec = {
        "schema": "aura.floor_problem.v1",
        "fuel": 600,
        "space": 12,
        "problem": {"kind": "compound_minimax", "groups": [
            {"name": "batch", "copies": outer_count, "game": {"kind": "compound_minimax", "groups": [group]}},
            {"name": "reserve", "copies": 3, "game": component},
        ]},
    }
    request = FloorProblemRequest.model_validate(spec)
    receipt = analyze_observed_floor_problem(request, ProcedureRegistry(), roots=frozenset({"test-observation"}))
    assert floor_receipt_matches(receipt, request)
    assert receipt["status"] == "proved" and receipt["proof_scope"] == "independent_additive_product"
    count = 4 * outer_count + 3
    assert receipt["value"] == 2 * count
    assert receipt["unique_components"] == receipt["component_proofs_reused"] == 1
    assert receipt["possible_sequences"] is None
    assert receipt["possible_sequences_factors"] == [{"base": "2", "exponent": str(2 * count)}]
    assert receipt["possible_sequences_bits"] == str(2 * count + 1)
    first, second = receipt["groups"]
    assert first["path"] == ["batch", "allocation"] and second["path"] == ["reserve"]
    assert first["receipt_sha256"] == second["receipt_sha256"]
    assert first["optimal_next_action"] == ("supplier", 1)
    assert receipt["work"] < 600

    spec["problem"]["groups"][0]["copies"] = 2
    request = FloorProblemRequest.model_validate(spec)
    receipt = solve_floor_problem(request)
    assert receipt["value"] == 22
    assert receipt["possible_sequences"] == str(4**11)

    changed = deepcopy(spec)
    changed["problem"]["groups"][1]["name"] = "batch"
    with pytest.raises(ValueError, match="distinct"):
        solve_floor_problem(FloorProblemRequest.model_validate(changed))


def test_compound_transports_only_a_complete_positional_proof():
    from core.cognition.floor_execution import check_floor_result
    from core.cognition.floor_minimax import minimax
    from core.cognition.floor_problem import _Compiler, floor_proof_outcome, seal_floor_result
    from core.cognition.floor_result_text import floor_result_text

    game = {
        "kind": "minimax",
        "decisions": [
            {"variable": "batch", "objective": "max", "choices": [0, 1, 2]},
            {"variable": "rate", "objective": "min", "choices": [1, 2]},
        ],
        "payoff": written_down(build(TIMES(V("batch"), V("rate")), ("batch", "rate"))),
    }
    renamed = deepcopy(game)
    renamed["decisions"][0]["variable"] = "load"
    renamed["decisions"][1]["variable"] = "loss"
    spec = {
        "schema": "aura.floor_problem.v1", "fuel": 1200, "space": 64,
        "problem": {"kind": "compound_minimax", "groups": [
            {"name": "run", "copies": 2, "game": game},
            {"name": "other", "copies": 3, "game": renamed},
        ]},
    }
    request = FloorProblemRequest.model_validate(spec)
    receipt = solve_floor_problem(request)
    separate = solve_floor_problem(request, allow_compound_renaming=False)
    assert receipt["status"] == "proved"
    assert receipt["value"] == separate["value"] == 10
    assert receipt["possible_sequences"] == separate["possible_sequences"] == str(6**5)
    assert receipt["unique_components"] == receipt["component_proofs_reused"] == 1
    assert receipt["work"] < separate["work"]
    first, second = receipt["groups"]
    assert second["transported_from"] == {
        "receipt_sha256": first["receipt_sha256"], "names": {"batch": "load", "rate": "loss"},
    }
    assert second["optimal_next_action"] == ("load", 2)
    renamed_model = request.problem.groups[1].game
    local = request.model_copy(update={"problem": renamed_model, "fuel": second["proof_fuel"]})
    independent = seal_floor_result(local, minimax(local, renamed_model, _Compiler(), include_population_factors=True))
    assert second["receipt_sha256"] == independent["receipt_sha256"]

    message = json.dumps(spec)
    admitted = floor_problem_from_message(message)
    assert admitted is not None

    def retained(proof):
        return {
            "source_root": "test", "source_sha256": admitted.source_sha256,
            "proof_sha256": proof["receipt_sha256"], "computation_receipt": proof,
            "summary": floor_result_text(request, proof, floor_proof_outcome(request, proof)),
        }

    assert check_floor_result(retained(receipt), message, source_root="test")
    assert check_floor_result(retained(separate), message, source_root="test")
    changed = deepcopy(receipt)
    changed["groups"][1]["optimal_next_action"] = ("load", 1)
    changed.pop("receipt_sha256")
    assert not check_floor_result(retained(seal_floor_result(request, changed)), message, source_root="test")

    renamed["decisions"][0]["objective"] = "min"
    another = solve_floor_problem(FloorProblemRequest.model_validate(spec))
    assert another["unique_components"] == 2 and another["component_proofs_reused"] == 0
    assert another["value"] == 4


def test_compound_proof_withholds_the_total_if_a_component_is_undefined():
    component = {
        "kind": "minimax",
        "decisions": [{"variable": "a", "objective": "max", "choices": [0, 1]}],
        "payoff": written_down(build(OVER(N(1), V("a")), ("a",))),
    }
    request = FloorProblemRequest.model_validate({
        "schema": "aura.floor_problem.v1",
        "problem": {"kind": "compound_minimax", "groups": [{"name": "broken", "copies": 2, "game": component}]},
    })
    receipt = solve_floor_problem(request)
    assert receipt["status"] == "unresolved" and "value" not in receipt
    assert receipt["blocked_group"] == ["broken"] and receipt["groups"] == []
