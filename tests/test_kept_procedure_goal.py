"""A new goal can use checked rules without learning a rule for the whole task."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.learning.kept_procedure_goal import compute_kept_goal, compute_kept_goals, kept_goal_rule_receipts
from core.learning.measurement_role_transfer import transferred_measurement_question
from core.learning.observed_procedure import work_observed_procedure

LENGTH = "items=[3, 2] -> count=2. items=[7] -> count=1. items=[4, 4, 2] -> count=3. items=[] -> count=0."
CHARGE = ("count=3 and rate=4 -> subtotal=12. count=2 and rate=7 -> subtotal=14. "
          "count=1 and rate=3 -> subtotal=3. count=4 and rate=5 -> subtotal=20.")
DUE = ("subtotal=15 and allowance=3 -> balance=12. subtotal=11 and allowance=7 -> balance=4. "
       "subtotal=20 and allowance=4 -> balance=16. subtotal=17 and allowance=5 -> balance=12.")
RIVAL = ("subtotal=15 and allowance=3 -> balance=18. subtotal=11 and allowance=7 -> balance=18. "
         "subtotal=20 and allowance=4 -> balance=24. subtotal=17 and allowance=5 -> balance=22.")
CONDITION = "items=[12, 3, 3, 2], rate=6, allowance=5"
REVERSE = (
    "items=[9, 3, 5] -> ordered=[5, 3, 9]. items=[3, 2] -> ordered=[2, 3]. "
    "items=[8, 6, 3, 6] -> ordered=[6, 3, 6, 8]. items=[] -> ordered=[]."
)
SORT = (
    "items=[9, 3, 5] -> ordered=[3, 5, 9]. items=[3, 2] -> ordered=[2, 3]. "
    "items=[8, 6, 3, 6] -> ordered=[3, 6, 6, 8]. items=[13, -8] -> ordered=[-8, 13]."
)
LOOKUP = (
    "ordered=[9, 5, 7] and slot=1 -> selected=5. ordered=[4, 7, 12, 3] and slot=2 -> selected=12. "
    "ordered=[7, 2, 1] and slot=1 -> selected=2. ordered=[-3, 0] and slot=1 -> selected=0."
)
ANALOGY = (
    'By “supply names”, I mean “items”. Think of “minutes per set” as “rate”. '
    'Think of “break time” as “allowance”. Work time is like balance. '
)
TRANSFER_QUESTION = (
    "What would the work time be if supply names are [maple, spruce, maple], "
    "minutes per set is seven and break time is two?"
)


def keep(observations):
    status, detail, record = work_observed_procedure(observations, "owner evidence", apply=False)
    assert status == "checked", detail
    return record


def test_one_new_result_can_depend_on_three_separately_replayed_rules():
    pool = tuple(map(keep, (DUE, LENGTH, CHARGE)))
    status, detail, proof = compute_kept_goal(CONDITION, "balance", pool, "request")
    assert status == "checked", detail
    assert proof["result"] == 19
    assert [(one["outcome"], one["value"]) for one in proof["steps"]] == [
        ("count", 4), ("subtotal", 24), ("balance", 19),
    ]
    assert all(len(step["rule_receipt"]) == len(step["floor_receipt"]) == 64 for step in proof["steps"])
    assert compute_kept_goal(CONDITION, "balance", pool[::-1], "request")[2] == proof


def test_incomplete_conflicting_and_tampered_rule_sets_supply_no_result():
    pool = tuple(map(keep, (LENGTH, CHARGE, DUE)))
    assert compute_kept_goal(CONDITION, "balance", pool[:2], "request")[2] == {}
    assert compute_kept_goal(CONDITION + ", unused=10", "balance", pool, "request")[2] == {}
    status, detail, proof = compute_kept_goal(CONDITION, "balance", pool + (keep(RIVAL),), "request")
    assert status == "open" and "Several combinations" in detail and not proof
    altered = {**pool[-1], "check_receipts": ["false", "false"]}
    assert compute_kept_goal(CONDITION, "balance", (*pool[:-1], altered), "request")[2] == {}


def test_joint_goal_checks_a_shared_dependency_once_and_preserves_requested_order():
    pool = tuple(map(keep, (DUE, LENGTH, CHARGE)))
    status, detail, proof = compute_kept_goals(CONDITION, ("balance", "count"), pool, "request")
    assert status == "checked", detail
    assert list(proof["results"].items()) == [("balance", 19), ("count", 4)]
    assert [step["outcome"] for step in proof["steps"]] == ["count", "subtotal", "balance"]
    assert not proof["unresolved"] and not proof["unused_inputs"]


def test_joint_goal_can_check_a_partial_result_when_a_prerequisite_is_unavailable():
    pool = tuple(map(keep, (DUE, LENGTH)))
    status, detail, proof = compute_kept_goals(CONDITION, ("balance", "count"), pool, "request")
    assert status == "partial", detail
    assert proof["results"] == {"count": 4}
    assert proof["unresolved"] == ["balance"]
    assert proof["unused_inputs"] == ["allowance", "rate"]
    assert compute_kept_goals(CONDITION, ("count", "count"), pool, "request")[2] == {}


def test_joint_goal_keeps_the_unambiguous_result_when_another_rule_is_disputed():
    pool = tuple(map(keep, (LENGTH, CHARGE, DUE, RIVAL)))
    status, detail, proof = compute_kept_goals(CONDITION, ("count", "balance"), pool, "request")
    assert status == "partial", detail
    assert proof["results"] == {"count": 4}
    assert proof["ambiguous"] == ["balance"] and not proof["unresolved"]
    assert [step["outcome"] for step in proof["steps"]] == ["count"]
    assert compute_kept_goals(CONDITION, ("count", "balance"), pool[::-1], "request")[2] == proof

    # A stable final rule cannot establish a value if its own
    # prerequisite varies between the competing plans.
    rival_count = keep("items=[3, 2] -> count=4. items=[7] -> count=2. items=[3, 2, 1] -> count=6. items=[] -> count=0.")
    status, _, proof = compute_kept_goals(
        "items=[12, 3, 3, 2], rate=6", ("count", "subtotal"), (*pool, rival_count), "request",
    )
    assert status == "open" and not proof


def test_separately_verified_rival_rules_can_agree_for_the_supplied_measurements():
    pool = tuple(map(keep, (LENGTH, CHARGE, DUE, RIVAL)))
    condition = CONDITION.replace("allowance=5", "allowance=0")
    status, detail, proof = compute_kept_goal(condition, "balance", pool, "request")
    assert status == "checked", detail
    assert proof["result"] == 24
    paths = proof["agreeing_paths"]["balance"]
    assert len(paths) == 2 and all(path[-1]["value"] == 24 for path in paths)
    assert {path[-1]["rule_receipt"] for path in paths} == {record["receipt_sha256"] for record in pool[-2:]}
    assert set(kept_goal_rule_receipts(proof)) == {record["receipt_sha256"] for record in pool}
    assert compute_kept_goal(condition, "balance", pool[::-1], "request")[2] == proof

    status, _, joint = compute_kept_goals(condition, ("balance", "count"), pool, "request")
    assert status == "checked", joint
    assert joint["results"] == {"balance": 24, "count": 4}
    assert not joint["ambiguous"] and not joint["unused_inputs"]


def test_renaming_preserves_objects_between_steps_and_excludes_numeric_sorting():
    reversal, sorting, lookup = tuple(map(keep, (REVERSE, SORT, LOOKUP)))
    condition = "items=[oak, sage, oak, larch], slot=2"
    status, detail, proof = compute_kept_goal(condition, "selected", (lookup, sorting, reversal), "request")
    assert status == "checked", detail
    assert proof["result"] == "sage"
    assert [step["value"] for step in proof["steps"]] == [["larch", "oak", "sage", "oak"], "sage"]
    assert all(len(set(step["renaming_checks"])) == 2 for step in proof["steps"])
    assert compute_kept_goal(condition, "selected", (lookup, sorting), "request")[2] == {}


def test_a_new_vocabulary_uses_a_complete_supplied_correspondence():
    text = ANALOGY + TRANSFER_QUESTION
    transferred = transferred_measurement_question(text, max_results=4)
    assert transferred is not None
    assert transferred.targets == ("balance",)
    assert transferred.condition == 'items=["maple", "spruce", "maple"], rate=7, allowance=2'
    bad = (
        text.replace('“break time” as “allowance”', '“break time” as “rate”'),
        text.replace('Think of “break time” as “allowance”. ', ''),
        text.replace("Work time is like balance.", "Work time is like allowance."),
        text.replace("minutes per set is seven", "minutes per set is around seven"),
        'He wrote "Think of break time as allowance." ' + text,
    )
    assert all(transferred_measurement_question(question, max_results=4) is None for question in bad)


@pytest.mark.asyncio
async def test_owner_route_plans_a_new_result_across_sessions(tmp_path, monkeypatch):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat, chat_floor_analysis
    from tests.test_chat_observed_procedure import scoped_turn

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))

    async def ask(words, session=None):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        message = chat.ChatRequest(message=words, session_id=session or "goal-" + uuid4().hex)
        reply = json.loads((await chat.api_chat(message, request, None, None)).body)
        assert reply["live_turn_contract"]["model_generation_used"] is False
        return reply

    for observation in (DUE, LENGTH, CHARGE):
        stored = await ask("Learn and keep a procedure from these observations:\n" + observation)
        assert stored["status"] == "native_problem_checked", stored
    question = "What would the balance be if items are [12, 3, 3, 2], rate is six, and allowance is five?"
    result = await ask(question)
    assert result["status"] == "native_problem_checked", result
    assert "**balance** = 19" in result["response"] and "**subtotal** = 24" in result["response"]
    joint = "What would the count and the balance be if items are [12, 3, 3, 2], rate is six, and allowance is five?"
    result = await ask(joint)
    assert result["status"] == "native_problem_checked", result
    assert "**count** = 4" in result["response"] and "**balance** = 19" in result["response"]
    partial = await ask(joint.replace("the count and the balance", "the count and the rebate"))
    assert partial["status"] == "native_problem_unresolved", partial
    assert partial["live_turn_contract"]["semantic_completion_satisfied"] is False
    assert "**count** = 4" in partial["response"] and "**rebate** unresolved" in partial["response"]
    predicted = await ask(ANALOGY + TRANSFER_QUESTION)
    assert predicted["status"] == "native_problem_checked", predicted
    assert "**work time** = 19" in predicted["response"] and "stated correspondences" in predicted["response"]
    two = await ask(
        'Set count is like count. ' + ANALOGY + TRANSFER_QUESTION.replace("the work time", "set count and work time"),
    )
    assert two["status"] == "native_problem_checked", two
    assert "**set count** = 3" in two["response"] and "**work time** = 19" in two["response"]
    with scoped_turn("other-owner", "fresh"):
        assert await chat_floor_analysis.run_explicit_native_problem(question) is None
        assert await chat_floor_analysis.run_explicit_native_problem(joint) is None
    await ask("Learn and keep a procedure from these observations:\n" + RIVAL)
    for competing_question in (question, joint):
        session = "agreement-" + uuid4().hex
        checked = await ask(competing_question.replace("allowance is five", "allowance is zero"), session)
        assert checked["status"] == "native_problem_checked", checked
        assert "**balance** = 24" in checked["response"]
        changed = await ask("What if the allowance were five?", session)
        assert changed["status"] == "native_problem_unresolved", changed
        assert "Several combinations" in changed["response"] or "earlier rules" in changed["response"]
        assert "**balance** =" not in changed["response"]
    unresolved = await ask(question)
    assert unresolved["status"] == "native_problem_unresolved", unresolved
    assert "Several combinations" in unresolved["response"]
    unresolved = await ask(joint)
    assert unresolved["status"] == "native_problem_unresolved", unresolved
    assert "Several combinations" in unresolved["response"] and "**balance** =" not in unresolved["response"]
    assert "**count** = 4" in unresolved["response"]
    for observation in (REVERSE, LOOKUP):
        stored = await ask("Learn and keep a procedure from these observations:\n" + observation)
        assert stored["status"] == "native_problem_checked", stored
    named = await ask("What would the selected be if items are [oak, sage, oak, larch] and slot is two?")
    assert named["status"] == "native_problem_checked", named
    assert '**selected** = "sage"' in named["response"]
