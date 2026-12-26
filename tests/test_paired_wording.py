"""A speaker can supply the wording of a relation along with the trials themselves."""

from itertools import permutations

import pytest

from core.cognition.transition_account import decode_account
from core.cognition.worked_apart import passes_required_replay, settle_transition_account
from core.learning.paired_wording import learn_wording

NOTES = (
    'At “draft”, the only controls were “review” and “cancel”. '
    'At “draft” I tried “review” and reached “read” (read off draft via review). '
    'At “read” I tried “sign” and reached “marked” (marked off read via sign). '
    'At “draft” I tried “cancel” and reached “lost” (lost off draft via cancel). '
    'archived off marked via file. '
    'At “read”, the only controls were “sign”. At “marked”, the only controls were “file”. '
    'At “lost” the trial ended. At “archived” the trial ended. '
    'Can I guarantee reaching “archived” from “draft”?'
)


@pytest.mark.parametrize("order", permutations(range(3)))
def test_new_phrasing_and_role_permutations_transfer_to_an_unpaired_event(order):
    examples = [
        ("draft", "review", "read"), ("read", "sign", "marked"),
        ("draft", "cancel", "lost"), ("marked", "file", "archived"),
    ]
    source = NOTES
    for before, action, after in examples:
        values = before, action, after
        speaker = "welp, {} ~ {} w/ {}".format(*(values[i] for i in order))
        source = source.replace(f"{after} off {before} via {action}", speaker)
    spec, detail = decode_account(source)
    event = spec.observations[-1]
    assert (event.before, event.action, event.after) == examples[-1]
    assert "checked it on another" in detail
    worked = settle_transition_account({"text": source})
    assert worked[3]["status"] == "proved" and "aura-policy" in worked[2]
    assert detail in worked[2] and passes_required_replay("finite transition account", {"text": source}, worked)
    assert not passes_required_replay("finite transition account", {"text": source.replace("archived", "stored")}, worked)


@pytest.mark.parametrize("changed", [
    NOTES.replace("lost off draft via cancel", "draft off lost via cancel"),
    NOTES.replace("archived off", "archived never off"),
    NOTES.replace("archived off", "madeup off"),
    NOTES.replace("archived off marked via file", "archived off marked via sign"),
    NOTES.replace(" (lost off draft via cancel)", ""),
    NOTES.replace(" (marked off read via sign)", ""),
    NOTES.replace("archived off marked via file", "archived off marked via file and click it"),
    NOTES.replace("archived off marked via file", "“archived off marked via file”"),
])
def test_a_changed_relation_or_an_absent_witness_cannot_supply_a_guarantee(changed):
    reading = decode_account(changed)
    if reading is not None:
        assert settle_transition_account({"text": changed})[3]["status"] == "unresolved"


def test_the_holdout_cannot_break_a_tie_or_supply_a_missing_role():
    tied = [(("x", "x"), "x vs x"), (("y", "y"), "y vs y"), (("u", "v"), "u vs v")]
    with pytest.raises(ValueError, match="unique"):
        learn_wording(("buyer", "seller"), tied)
    with pytest.raises(ValueError):
        learn_wording(("buyer", "seller"), [tied[0], tied[0], tied[-1]])
    with pytest.raises(ValueError):
        learn_wording(("buyer", "seller"), [(("x", "z"), "x vs z"), (("y", "z"), "y vs z"), tied[-1]])


def test_a_different_relation_and_multiword_values_use_the_same_induction():
    phrasing = learn_wording(("sender", "recipient"), [
        (("a", "b"), "“b” got it off “a”"),
        (("c", "d"), "“d” got it off “c”"),
        (("g", "j"), "“j” got it off “g”"),
    ])
    assert phrasing.read('“North Yard” got it off “South Yard”') == {
        "sender": "South Yard", "recipient": "North Yard",
    }
    for changed in ("a got it off b", "“a” didn't get it off “b”", "“a” got it off “b” too"):
        with pytest.raises(ValueError):
            phrasing.read(changed)


def test_only_an_independent_inventory_can_supply_a_compound_name():
    text = NOTES.replace("marked", "second round").replace("file", "put away")
    assert decode_account(text)[0].observations[-1].action == "put away"
    assert decode_account(text.replace("At “second round”, the only controls were “put away”. ", "")) is None
    # The question cannot be used to supply a missing name for a trial.
    text = NOTES.replace("from “draft”?", "from “absent”?").replace("archived off marked", "absent off marked")
    assert decode_account(text) is None
