"""A named connection between checked procedures can support a third procedure."""

import json
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from core.learning.observed_procedure import (
    _digest,
    verifies_observed_procedure_source,
    work_observed_procedure,
)
from tests.test_chat_observed_procedure import scoped_turn

STAGING = (
    "crate labels=[1, 3, 6] -> staged labels=[6, 3, 1]. "
    "crate labels=[7, -2] -> staged labels=[-2, 7]. "
    "crate labels=[] -> staged labels=[]. "
    "crate labels=[8, 4, 9, 3] -> staged labels=[3, 9, 4, 8]."
)
SPLIT = (
    "staged labels=[4, 2, 6] -> dispatch labels=[2, 6]. "
    "staged labels=[11] -> dispatch labels=[]. "
    "staged labels=[7, 4, 5, -3] -> dispatch labels=[4, 5, -3]. "
    "staged labels=[-3, 6] -> dispatch labels=[6]."
)
PIPELINE = (
    "crate labels=[3, 8, 3] -> dispatch labels=[8, 3]. "
    "crate labels=[5, 4, 1, 4, 5] -> dispatch labels=[4, 1, 4, 5]. "
    "crate labels=[4, 5, 9, 6] -> dispatch labels=[9, 5, 4]. "
    "crate labels=[2, -7] -> dispatch labels=[2]."
)
COUNT = (
    "dispatch labels=[11, 4] -> parcel count=2. "
    "dispatch labels=[] -> parcel count=0. "
    "dispatch labels=[5, 1, 6] -> parcel count=3. "
    "dispatch labels=[7] -> parcel count=1."
)
TOTAL = (
    "crate labels=[-2, 1, 4] -> parcel count=2. "
    "crate labels=[2, -7, 9, 3] -> parcel count=3. "
    "crate labels=[-8, 4] -> parcel count=1. "
    "crate labels=[4] -> parcel count=0."
)


def learn(source, *prior):
    status, details, artifact = work_observed_procedure(source, "workbench", apply=False, prior_artifacts=prior)
    assert status == "checked", details
    assert verifies_observed_procedure_source(source, "workbench", artifact, apply=False, retained_artifact=None,
                                             prior_artifacts=prior)
    return artifact


def test_checked_components_are_connected_and_a_kept_composition_can_be_used_again():
    before, after = learn(STAGING), learn(SPLIT)
    assert work_observed_procedure(PIPELINE, "workbench", apply=False)[0] == "open"
    stack = learn(PIPELINE, before, after)
    assert stack["composition"] == {"upstream": before["receipt_sha256"], "downstream": after["receipt_sha256"],
                                    "intermediate": "staged labels"}
    counter = learn(COUNT)
    child = learn(TOTAL, stack, counter)
    assert child["composition"] == {"upstream": stack["receipt_sha256"], "downstream": counter["receipt_sha256"],
                                    "intermediate": "dispatch labels"}
    status, _, detail = work_observed_procedure(
        "crate labels=[5, -3, 8, 4, 0, 2]", "fresh", apply=True, retained_artifact=child,
    )
    assert status == "checked" and detail["result"] == 5 and detail["input_previously_checked"] is False


def test_replaying_a_result_requires_the_declared_parent_records():
    before, after = learn(STAGING), learn(SPLIT)
    artifact = learn(PIPELINE, before, after)
    assert not verifies_observed_procedure_source(
        PIPELINE, "workbench", artifact, apply=False, retained_artifact=None, prior_artifacts=(after,),
    )
    changed = deepcopy(artifact)
    changed["composition"]["intermediate"] = "shift labels"
    changed["receipt_sha256"] = _digest({k: v for k, v in changed.items() if k != "receipt_sha256"})
    assert not verifies_observed_procedure_source(
        PIPELINE, "workbench", changed, apply=False, retained_artifact=None, prior_artifacts=(before, after),
    )
    contradicted = PIPELINE.replace("[9, 5, 4]", "[5, 9, 6]")
    status, why, _ = work_observed_procedure(contradicted, "workbench", apply=False, prior_artifacts=(before, after))
    assert status == "open" and "refutes" in why


def test_stripping_parentage_cannot_turn_a_checked_chain_into_an_independent_fit():
    chain = learn(PIPELINE, learn(STAGING), learn(SPLIT))
    del chain["composition"]
    chain["receipt_sha256"] = _digest({k: v for k, v in chain.items() if k != "receipt_sha256"})
    assert not verifies_observed_procedure_source(
        PIPELINE, "workbench", chain, apply=False, retained_artifact=None,
    )


def test_competing_compositions_cannot_use_check_rows_to_choose_a_winner():
    sorting = (
        "crate labels=[3, 9, 2] -> staged labels=[2, 3, 9]. "
        "crate labels=[3, 8, 4, 3] -> staged labels=[3, 3, 4, 8]. "
        "crate labels=[8, 4, 9, 3] -> staged labels=[3, 4, 8, 9]. "
        "crate labels=[-2, -7, 1] -> staged labels=[-7, -2, 1]."
    )
    support = "crate labels=[4, 4, 4] -> dispatch labels=[4, 4]. crate labels=[1, 1] -> dispatch labels=[1]. "
    check = "crate labels=[4, 5, 9, 6] -> dispatch labels=[9, 5, 4]. crate labels=[2, -7] -> dispatch labels=[2]."
    reverse, order, suffix = learn(STAGING), learn(sorting), learn(SPLIT)
    selected = learn(support + check, reverse, suffix)
    assert "composition" in selected
    for priors in ((reverse, order, suffix), (order, reverse, suffix)):
        status, why, artifact = work_observed_procedure(
            support + check, "workbench", apply=False, prior_artifacts=priors,
        )
        assert status == "open" and "refutes" in why and "composition" not in artifact


def test_parent_shortlist_uses_only_roles_and_types_and_never_truncates_rivals():
    from core.learning.composed_procedure import candidate_records

    start, end = learn(STAGING), learn(SPLIT)
    others = tuple(learn(STAGING.replace("staged labels", name)) for name in ("raw", "scan", "batch", "frame"))
    records = (*others, end, start)
    shortlist = candidate_records(PIPELINE, records)
    assert shortlist == (end, start)
    assert candidate_records(PIPELINE.replace("[9, 5, 4]", "[0]"), records) == shortlist
    competing = tuple(learn(STAGING.replace("3, 6", f"3, {k}").replace("6, 3", f"{k}, 3"))
                      for k in (10, 11, 12, 13))
    assert candidate_records(PIPELINE, (*competing, end)) == ()


def test_a_failed_connection_does_not_replay_the_parents_again_for_transfer(monkeypatch):
    from core.learning import observed_procedure

    first, second = learn(STAGING), learn(SPLIT)
    restored = []
    original = observed_procedure._restore

    def counted(record):
        restored.append(record["receipt_sha256"])
        return original(record)

    monkeypatch.setattr(observed_procedure, "_restore", counted)
    status, _, _ = work_observed_procedure(COUNT, "other", apply=False, prior_artifacts=(first, second))
    assert status == "checked" and restored == [first["receipt_sha256"], second["receipt_sha256"]]


def test_the_outer_procedure_can_also_take_an_independent_input():
    area = learn(
        "width=2, height=3 -> panel area=6. width=4, height=5 -> panel area=20. "
        "width=1, height=7 -> panel area=7. width=6, height=8 -> panel area=48."
    )
    order = learn(
        "panel area=12, pieces=3 -> total area=36. panel area=5, pieces=4 -> total area=20. "
        "panel area=8, pieces=2 -> total area=16. panel area=11, pieces=3 -> total area=33."
    )
    combined = learn(
        "width=2, height=3, pieces=7 -> total area=42. width=4, height=5, pieces=2 -> total area=40. "
        "width=1, height=9, pieces=6 -> total area=54. width=3, height=1, pieces=5 -> total area=15.",
        area, order,
    )
    assert combined["composition"]["intermediate"] == "panel area"
    assert combined["examples"]["fields"] == ["height", "pieces", "width"]
    status, _, result = work_observed_procedure(
        "width=11, height=9, pieces=2", "fresh", apply=True, retained_artifact=combined,
    )
    assert status == "checked" and result["result"] == 198


@pytest.mark.asyncio
async def test_owner_chat_keeps_two_branches_and_reuses_their_result(tmp_path, monkeypatch):
    from interface.routes import chat_floor_analysis, chat_preflight
    from tests.test_procedure_connections import INSTALLATION, LOAD, METER, PAN

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    for number, source in enumerate((PAN, METER, LOAD, INSTALLATION)):
        with scoped_turn("engineer", f"observation-{number}"):
            response = await chat_floor_analysis.run_explicit_native_problem(
                "Learn and keep a procedure from these observations:\n" + source,
            )
        kept = json.loads(response.body)
        assert kept["status"] == "native_problem_checked", kept["response"]
        assert not kept["live_turn_contract"]["model_generation_used"]
    assert "3 kept procedures" in kept["response"]
    with scoped_turn("engineer", "application"):
        response = await chat_floor_analysis.run_explicit_native_problem(
            'Apply procedure for "load" to pan=-12 and meter=-5.',
        )
    assert "computes -19" in json.loads(response.body)["response"]


@pytest.mark.asyncio
async def test_ordinary_owner_chat_reuses_the_chain_and_cannot_borrow_foreign_parents(tmp_path, monkeypatch):
    from interface.routes import chat_floor_analysis, chat_preflight

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    prefix = "Learn and keep a procedure from these observations:\n"

    async def ask(owner, session, words):
        with scoped_turn(owner, session):
            result = await chat_floor_analysis.run_explicit_native_problem(words)
        payload = json.loads(result.body)
        assert not payload["live_turn_contract"]["model_generation_used"]
        return payload

    assert (await ask("north", "trial-one", prefix + STAGING))["status"] == "native_problem_checked"
    assert (await ask("north", "trial-two", prefix + SPLIT))["status"] == "native_problem_checked"
    for name in ("bend", "pitch", "gain"):
        other = f"load=3 -> {name}=6. load=5 -> {name}=10. load=9 -> {name}=18. load=7 -> {name}=14."
        assert (await ask("north", name, prefix + other))["status"] == "native_problem_checked"
    foreign = await ask("south", "separate", prefix + PIPELINE)
    assert foreign["status"] == "native_problem_unresolved"
    kept = await ask("north", "trial-combined", prefix + PIPELINE)
    assert "through the measured **staged labels**" in kept["response"]
    applied = await ask("north", "trial-reuse", 'Apply procedure for "dispatch labels" to crate labels=[4, 2, 7].')
    assert applied["status"] == "native_problem_checked" and "[2, 4]" in applied["response"]
    other = await ask("north", "trial-parent", 'Apply procedure for "dispatch labels" to staged labels=[4, 2, 7].')
    assert other["status"] == "native_problem_checked" and "[2, 7]" in other["response"]
    short = await ask("north", "trial-open", 'Apply procedure for "dispatch labels" to [4, 2, 7].')
    assert short["status"] == "native_problem_unresolved"
    import re

    reference = re.search(r"[0-9a-f]{64}", kept["response"]).group()
    applied = await ask("north", "trial-reuse-ref", f"Apply procedure {reference} to crate labels=[4, 2, 7].")
    assert applied["status"] == "native_problem_checked" and "[2, 4]" in applied["response"]
