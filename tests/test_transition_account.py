"""A narrative can compile to a finite model without treating examples as an inventory."""

import pytest

from core.cognition.finite_trace_model import FiniteTraceSpec, learn_finite_trace
from core.cognition.transition_account import read_transition_account
from core.cognition.worked_apart import passes_required_replay, settle_transition_account

ACCOUNT = (
    "At “unsealed”, the only controls were “inspect” and “discard”. "
    "From “unsealed”, I selected “inspect” and reached “ready”. "
    "At “ready” I could only “file”. "
    "When I chose “discard” at “unsealed”, I reached “lost”. "
    "At “lost” the trial ended. "
    "At “ready” I tried “file” and got to “archived”. "
    "At “archived” there were no controls. "
    "How can I guarantee reaching “archived” from “unsealed” given these trials?"
)


def test_the_account_leads_to_the_checked_multi_action_policy():
    given = read_transition_account(ACCOUNT)
    assert given is not None
    spec = FiniteTraceSpec.model_validate(given)
    assert [row.actions for row in spec.action_inventories] == [["inspect", "discard"], ["file"]]
    assert spec.states["archived"].terminal == 1 and spec.states["lost"].terminal == -1
    proof = learn_finite_trace(spec, retain_outcomes=False)
    assert proof["status"] == "proved"
    assert proof["declared_state_actions"] == proof["observed_state_actions"] == 3
    assert read_transition_account(ACCOUNT.replace("unsealed", "unsealed. A")) is not None


def test_the_worker_replays_the_original_trial_account_before_accepting_a_result():
    given = {"text": ACCOUNT}
    proof = settle_transition_account(given)
    assert "model guarantees" in proof[1] and "repeating a choice" in proof[2]
    assert passes_required_replay("finite transition account", given, proof)
    assert not passes_required_replay("finite transition account", given, (proof[0], "A substituted result", *proof[2:]))
    assert not passes_required_replay("finite transition account", {"text": ACCOUNT.replace("file", "sign")}, proof)


@pytest.mark.parametrize(("changed", "reason"), [
    (ACCOUNT.replace("At “ready” I could only “file”. ", ""), "missing_action_inventories"),
    (ACCOUNT.replace("When I chose “discard” at “unsealed”, I reached “lost”. ", ""), "missing"),
    (ACCOUNT.replace("At “lost” the trial ended.",
                     "At “lost” the trial ended. At “unsealed”, I tried “inspect” and reached “lost”."), "conflicts"),
    (ACCOUNT.replace("At “lost” the trial ended.",
                     "At “lost” the trial ended. At “unsealed”, the only controls were “inspect”."), "conflicting_action_inventories"),
])
def test_a_real_gap_in_the_trials_is_never_promoted_to_a_solved_world(changed, reason):
    given = read_transition_account(changed)
    assert given is not None
    proof = learn_finite_trace(FiniteTraceSpec.model_validate(given), retain_outcomes=False)
    assert proof["status"] != "proved" and proof[reason]


def test_declared_choices_of_the_environment_are_verified_after_all_outcomes_are_seen():
    changed = ACCOUNT.replace(
        "At “lost” the trial ended.",
        "At “lost” the trial ended. "
        "At “unsealed”, “inspect” can only reach “ready” or “lost”. "
        "At “unsealed”, “discard” can only reach “lost”. "
        "At “ready”, “file” can only reach “archived”. ",
    )
    incomplete = learn_finite_trace(FiniteTraceSpec.model_validate(read_transition_account(changed)),
                                    retain_outcomes=False)
    assert incomplete["status"] != "proved" and incomplete["missing_outcomes"]
    completed = changed + " From “unsealed” I tried “inspect” and reached “lost”."
    result = learn_finite_trace(FiniteTraceSpec.model_validate(read_transition_account(completed)), retain_outcomes=False)
    assert result["status"] == "proved" and result["environment_choices"]
    answer = settle_transition_account({"text": completed})
    assert "No policy guarantees" in answer[1] and "listed outcomes are exhaustive" in answer[2]
    assert "aura-policy" not in answer[2]


@pytest.mark.parametrize("foreign", [
    ACCOUNT + " Apply this to the open page.",
    ACCOUNT.replace("How can I guarantee", "How could I maybe try"),
    ACCOUNT.replace("the only controls were", "I saw"),
    "My coworker wrote, “" + ACCOUNT + "”",
])
def test_an_unread_extra_request_cannot_share_the_evidence_path(foreign):
    assert read_transition_account(foreign) is None


@pytest.mark.parametrize("words", [
    'At “front” I tried “commit” and reached “shipped”.',
    'At “draft” I tried “review” and reached “shipped”.',
    'I think I got to “shipped”.', 'They told me “shipped”.',
    'I got to “shipped”. Now submit it.', 'Only “shipped”.', 'I reached “shipped” or “closed”.',
])
def test_a_guess_or_an_unrelated_trial_never_supplies_a_missing_result(words):
    from core.cognition.transition_account import trial_reply

    assert trial_reply(words, {"kind": "observe", "state": "draft", "action": "commit"}) is None


def test_new_evidence_can_disprove_the_nominal_outcome_inventory():
    from core.cognition.transition_account import trial_reply

    source = ACCOUNT + (
        ' At “unsealed”, “inspect” can only reach “ready” or “lost”.'
        ' At “unsealed”, “discard” can only reach “lost”.'
        ' At “ready”, “file” can only reach “archived”.'
    )
    gap = settle_transition_account({"text": source})[3]["next_observation"]
    assert gap["kind"] == "observe_outcome"
    reply = trial_reply("It took me to “returned”.", gap)
    assert reply
    evidence = settle_transition_account({"text": source + " " + reply})[3]
    assert evidence["status"] == "unresolved" and evidence["conflicting_outcome_inventories"]


def test_a_new_inventory_closes_a_named_unknown_without_renaming_the_place():
    from core.cognition.transition_account import trial_reply

    gap = {"kind": "observe_actions", "state": 'slot 2" wide'}
    assert trial_reply('Only "a" or "b".', gap) == 'At “slot 2" wide” the only controls were "a" or "b".'
    assert trial_reply('At "slot" the trial ended.', gap) is None
    assert trial_reply('Only "a".', {"kind": "reconcile_actions", "state": "slot"}) is None
