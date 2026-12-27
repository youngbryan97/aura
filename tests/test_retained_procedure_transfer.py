"""Try prior computations under new names before fitting from scratch."""

from __future__ import annotations

import copy
import json
from unittest.mock import AsyncMock

import pytest

from core.learning.observed_procedure import (
    _digest,
    verifies_observed_procedure_source,
    work_observed_procedure,
)
from core.learning.procedure_induction import ProcedureInducer
from tests.test_chat_observed_procedure import LEARN, OBSERVATIONS, scoped_turn
from tests.test_observed_sequence_procedures import LOOKUP, REVERSE


PALINDROMES_FIRST = (
    "When the shipment codes were [2, 5, 2], the stack order was [2, 5, 2]. "
    "The stack order was [-3, -3] when shipment codes were [-3, -3]. "
    "shipment codes=[8, 4, -5] -> stack order=[-5, 4, 8]. "
    "When shipment codes were [1, 11], the stack order was [11, 1]."
)
REORDERED = (
    "When the reserve is 3 and the yield is 18, the balance is 15. "
    "The balance was -8 when the yield was -5 and the reserve was 3. "
    "reserve=12 and yield=7 -> balance=-5. "
    "When yield is 9 and reserve is -4, balance is 13."
)


def learn(text, *prior):
    status, detail, artifact = work_observed_procedure(text, "meter", apply=False, prior_artifacts=prior)
    assert status == "checked", detail
    assert verifies_observed_procedure_source(text, "meter", artifact, apply=False,
                                             retained_artifact=None, prior_artifacts=prior)
    return artifact


def test_prior_resolves_equal_training_outputs_without_refitting(monkeypatch):
    reverse = learn(REVERSE)
    status, detail, _ = work_observed_procedure(PALINDROMES_FIRST, "meter", apply=False)
    assert status == "open" and "refutes" in detail
    monkeypatch.setattr(ProcedureInducer, "induce", lambda *_: pytest.fail("unexpected refit"))
    child = learn(PALINDROMES_FIRST, reverse)
    assert child["transfer"] == {"parent": reverse["receipt_sha256"], "mapping": {"trace marks": "shipment codes"}}
    assert child["program"] == reverse["program"]
    status, _, receipt = work_observed_procedure("shipment codes=[-1, 6, 8].", "another case",
                                                 apply=True, retained_artifact=child)
    assert status == "checked" and receipt["result"] == [8, 6, -1]
    assert not receipt["input_previously_checked"]
    # An identity transformation would now pass all cases. Checking a frozen
    # transfer cannot fall through into fitting the replacement on a failure.
    identity = PALINDROMES_FIRST.replace("[-5, 4, 8]", "[8, 4, -5]").replace("[11, 1]", "[1, 11]")
    status, detail, receipt = work_observed_procedure(identity, "meter", apply=False, prior_artifacts=(reverse,))
    assert status == "open" and "refutes" in detail and "program" not in receipt


def test_retrieval_limits_are_applied_after_principal_and_integrity_checks(tmp_path):
    from core.cognition.floor_policy_memory import FloorPolicyMemory

    store = FloorPolicyMemory(tmp_path / "priors.sqlite3")
    assert store.recent(lambda *_: True) == ()
    for index in range(6):
        assert store.keep(f"own{index}", {"n": index})
    assert store.keep("own4", {"n": 44})
    for index in range(5):
        assert store.keep(f"other{index}", {"n": index * 100})
    owned = store.recent(lambda key, _: key.startswith("own"))
    assert [item["n"] for item in owned] == [44, 5, 3, 2]
    assert not store.recent(lambda *_: True, limit=0)


def test_alignment_follows_measured_dependence_and_parent_must_replay():
    parent = learn(OBSERVATIONS)
    child = learn(REORDERED, parent)
    assert child["transfer"]["mapping"] == {"hinge load": "yield", "shore offset": "reserve"}
    assert child["program"]["expression"] == "sub(in1, in0)"
    invalid = copy.deepcopy(parent)
    invalid["check_receipts"][0] = "f" * 64
    invalid["receipt_sha256"] = _digest({k: v for k, v in invalid.items() if k != "receipt_sha256"})
    assert "transfer" not in learn(REORDERED, invalid)
    for prior in ((), (invalid,)):
        assert not verifies_observed_procedure_source(REORDERED, "meter", child, apply=False,
                                                     retained_artifact=None, prior_artifacts=prior)
    child["transfer"]["mapping"] = {"hinge load": "reserve", "shore offset": "yield"}
    child["receipt_sha256"] = _digest({k: v for k, v in child.items() if k != "receipt_sha256"})
    assert not verifies_observed_procedure_source(REORDERED, "meter", child, apply=False,
                                                 retained_artifact=None, prior_artifacts=(parent,))


def test_declared_types_and_shared_roles_are_preserved():
    lookup = learn(LOOKUP)
    moved = LOOKUP.replace("pulse readings", "wave heights").replace("sample slot", "bin index")
    child = learn(moved.replace("selected pulse", "sample height"), lookup)
    assert child["transfer"]["mapping"] == {"pulse readings": "wave heights", "sample slot": "bin index"}
    parent = learn(OBSERVATIONS)
    assert "transfer" not in learn(REORDERED.replace("reserve", "hinge load"), parent)
    assert "transfer" not in learn(REORDERED, lookup)


def test_exchangeable_roles_do_not_prove_one_pairing():
    source = "a=2, b=7 -> c=9. a=3, b=-1 -> c=2. a=9, b=4 -> c=13. a=0, b=6 -> c=6."
    parent = learn(source)
    child = learn(source.translate(str.maketrans("abc", "xyz")), parent)
    assert child["transfer"] == {"parent": parent["receipt_sha256"], "mapping": None}


def test_rival_structures_get_no_recency_tiebreaker():
    from core.learning.composed_procedure import candidate_records

    reverse = learn(REVERSE)
    identity = learn("a=[2, 3] -> b=[2, 3]. a=[3, 4] -> b=[3, 4]. a=[] -> b=[]. a=[4] -> b=[4].")
    for prior in ((identity, reverse), (reverse, identity)):
        assert not candidate_records(PALINDROMES_FIRST, (*prior, *prior, *prior))
        status, detail, _ = work_observed_procedure(PALINDROMES_FIRST, "meter", apply=False, prior_artifacts=prior)
        assert status == "open" and "refutes" in detail


@pytest.mark.asyncio
async def test_owner_learns_from_other_sessions_without_access_to_foreign_procedures(tmp_path, monkeypatch):
    from interface.routes import chat_floor_analysis, chat_preflight

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())

    async def ask(owner, session, words):
        with scoped_turn(owner, session):
            result = await chat_floor_analysis.run_explicit_native_problem(words)
        return json.loads(result.body)

    prefix = LEARN.split("\n", 1)[0] + "\n"
    assert (await ask("first", "learn", prefix + REVERSE))["status"] == "native_problem_checked"
    foreign = await ask("second", "different", prefix + PALINDROMES_FIRST)
    assert foreign["status"] == "native_problem_unresolved"
    reply = await ask("first", "new", prefix + PALINDROMES_FIRST)
    assert reply["status"] == "native_problem_checked", reply
    assert "reused the computation for **reading order**" in reply["response"]
    assert "trace marks to shipment codes" in reply["response"]
    applied = await ask("first", "later", 'Apply procedure for "stack order" to shipment codes=[7, -2].')
    assert "computes [-2, 7]" in applied["response"]
