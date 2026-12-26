"""Independent outcome inventories may constrain a reading without proving the observation."""
from itertools import permutations

import pytest

from core.cognition.transition_account import decode_account
from core.cognition.worked_apart import passes_required_replay, settle_transition_account

SETUP = (
    'At “hall” I could only “turn”. At “yard” I could only “turn”. '
    'At “desk” I could only “turn”. At “gate” the trial ended. '
)
LIMITS = (
    'At “hall” “turn” can only lead to “yard”. '
    'At “yard” “turn” can only lead to “desk”. '
    'At “desk” “turn” can only lead to “gate”. '
)
TRIALS = [("hall", "turn", "yard"), ("yard", "turn", "desk"), ("desk", "turn", "gate")]
QUESTION = 'Can I guarantee reaching “gate” from “hall”?'


def account(order=(2, 0, 1), limits=LIMITS, trials=TRIALS):
    notes = ". ".join("welp, {} offa {} w/ {}".format(*(event[i] for i in order)) for event in trials)
    return SETUP + limits + "My trial notes: " + notes + ". " + QUESTION


@pytest.mark.parametrize("order", permutations(range(3)))
def test_outcome_inventory_can_exclude_a_reversed_reading_before_the_held_out_trial(order):
    assert decode_account(account(order, limits="")) is None
    text = account(order)
    result = settle_transition_account({"text": text})
    assert result[3]["status"] == "proved" and "guarantees reaching" in result[1]
    assert "outcome limits" in result[2] and "remaining entries" in result[2]
    assert passes_required_replay("finite transition account", {"text": text}, result)


def test_only_a_declared_pair_can_exclude_a_candidate_and_the_third_row_stays_held_out():
    # The forward order obeys the known case. The reversed order uses
    # two cases for which no outcomes were listed.
    text = account(limits='At “hall” “turn” can only lead to “yard”. ')
    assert decode_account(text) is None
    assert decode_account(account(trials=[*TRIALS[:2], ("desk", "turn", "yard")])) is None
    assert decode_account(account(limits=LIMITS + 'At “yard” “turn” can only lead to “hall”. ')) is None


def test_one_known_case_leaves_unreported_cases_open():
    text = account(limits='At “yard” “turn” can only lead to “desk”. ')
    spec, _ = decode_account(text)
    assert [(row.before, row.action, row.after) for row in spec.observations] == TRIALS
    result = settle_transition_account({"text": text})
    assert result[3]["status"] == "unresolved"
    assert result[3]["next_observation"]["kind"] == "observe_outcome_inventory"


def test_a_listed_outcome_that_was_never_observed_keeps_the_policy_open():
    text = account(limits=LIMITS.replace(
        'can only lead to “gate”.', 'can only lead to “gate” or “hall”.',
    ))
    spec, _ = decode_account(text)
    assert len(spec.observations) == 3
    result = settle_transition_account({"text": text})
    assert result[3]["status"] == "unresolved"
    assert result[3]["next_observation"]["kind"] == "observe_outcome"
    assert "hall" in result[2]
