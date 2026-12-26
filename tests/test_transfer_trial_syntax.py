"""A syntax learned on one problem can be checked against another vocabulary."""

from itertools import permutations

import pytest

from core.cognition.transition_account import decode_account
from core.cognition.worked_apart import passes_required_replay, settle_transition_account
from tests.test_constrained_wording import report


def new_account(order=(2, 0, 1)):
    first = ("front desk", "ask", "waiting room")
    second = ("waiting room", "check in", "inside")

    def phrase(event):
        return "welp, {} offa {} w/ {}".format(*(event[i] for i in order))

    return (
        'At “front desk” I could only “ask”. At “waiting room” I could only “check in”. '
        'At “inside” the trial ended. '
        f'At “front desk” I tried “ask” and reached “waiting room” ({phrase(first)}). '
        f'{phrase(second)}. Can I guarantee reaching “inside” from “front desk”?'
    )


@pytest.mark.parametrize("order", permutations(range(3)))
def test_transfer_takes_only_the_order_and_checks_every_slot_in_the_new_world(order):
    source, target = report(order), new_account(order)
    assert decode_account(target) is None
    given = {"text": target, "wording_source": source}
    result = settle_transition_account(given)
    _, answer, method, receipt = result
    assert receipt["status"] == "proved" and "guarantees reaching" in answer
    assert 'An optimal first action is "ask".' in method
    assert "checked" in method and "earlier" in method
    assert "arm" not in method and "stored" not in method
    assert receipt["observed_state_actions"] == receipt["declared_state_actions"] == 2
    assert passes_required_replay("finite transition account", given, result)
    changed = {**given, "wording_source": source.replace("captured", "second take")}
    assert not passes_required_replay("finite transition account", changed, result)
    assert not passes_required_replay("finite transition account", {"text": target}, result)


@pytest.mark.parametrize(("old", "new"), [
    ("waiting room offa front desk", "front desk offa waiting room"),
    ("w/ ask).", "w/ check in)."),
    ("w/ check in.", "w/ ask."),
    ("inside offa", "stored offa"),
    ("inside offa", "inside never offa"),
    ("welp, inside", "nope, inside"),
    ("w/ check in.", "w/ check in and submit."),
    (" (welp, waiting room offa front desk w/ ask)", ""),
    ("At “waiting room” I could only “check in”. ", ""),
    ("welp, inside offa waiting room w/ check in. ", ""),
])
def test_a_changed_relation_or_missing_local_evidence_never_borrows_a_policy(old, new):
    text = new_account()
    assert old in text
    result = settle_transition_account({"text": text.replace(old, new), "wording_source": report()})
    assert result[3]["status"] == "unresolved"


def test_a_fresh_counterexample_overrules_the_previous_world():
    target = new_account().replace("welp, inside offa", "welp, outside offa")
    target = 'At “outside” the trial ended. ' + target
    given = {"text": target, "wording_source": report()}
    result = settle_transition_account(given)
    assert "No policy guarantees" in result[1]
    assert passes_required_replay("finite transition account", given, result)


def test_an_ambiguous_source_or_a_different_checked_order_cannot_teach_the_target():
    for source in (report((1, 2, 0)), report().replace("w/ mute", "w/ take"), new_account()):
        result = settle_transition_account({"text": new_account(), "wording_source": source})
        assert result[3]["status"] == "unresolved"
