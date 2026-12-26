"""Align overlapping accounts independently of the question, word order and record order."""

from itertools import permutations

import pytest

from core.cognition.transition_account import decode_account
from core.cognition.worked_apart import passes_required_replay, settle_transition_account
from core.learning.parallel_wording import align_observations

INVENTORY = (
    'At “draft”, the only controls were “review” and “cancel”. '
    'At “read” the only controls were “sign”. '
    'At “marked” I could only “file”. '
    'At “lost” the trial ended. At “archived” the trial ended. '
)
WITNESSES = (
    'At “draft” I tried “review” and reached “read”. '
    'At “read” I tried “sign” and reached “marked”. '
    'At “draft” I tried “cancel” and reached “lost”. '
)
QUESTION = 'Can I guarantee reaching “archived” from “draft”?'
EVENTS = [("draft", "review", "read"), ("read", "sign", "marked"),
          ("draft", "cancel", "lost"), ("marked", "file", "archived")]
DOMAINS = {name: {row[i] for row in EVENTS} for i, name in enumerate(("before", "action", "after"))}


def note(event, order=(2, 0, 1)):
    return "welp, {} offa {} w/ {}".format(*(event[i] for i in order))


def account(records):
    return QUESTION + " " + INVENTORY + ". ".join(records) + ". " + WITNESSES


@pytest.mark.parametrize("order", permutations(range(3)))
def test_recover_unpaired_shorthand_when_new_trial_comes_first(order):
    records = [note(EVENTS[i], order) for i in (3, 2, 0, 1)]
    aligned = align_observations(DOMAINS, EVENTS[:3], records)
    assert aligned.matches == ((0, 2), (1, 3), (2, 1))
    assert aligned.observations[0] == EVENTS[3]
    text = account(records)
    spec, method = decode_account(text)
    assert len(spec.observations) == 4
    assert spec.observations[-1].model_dump() == dict(zip(DOMAINS, EVENTS[3], strict=True))
    assert "matched 3" in method and "held apart" in method
    result = settle_transition_account({"text": text})
    assert result[3]["status"] == "proved" and "guarantees reaching" in result[1]
    assert "aura-policy" in result[2] and passes_required_replay("finite transition account", {"text": text}, result)
    other = text.replace("reaching “archived”", "reaching “lost”")
    assert decode_account(other)[0].observations == spec.observations
    assert not passes_required_replay("finite transition account", {"text": other}, result)


def test_record_order_is_free_but_the_check_is_fixed():
    for order in permutations(range(4)):
        reading = align_observations(DOMAINS, EVENTS[:3], [note(EVENTS[i]) for i in order])
        assert reading.matches[-1] == (2, order.index(2))
        assert reading.observations == tuple(EVENTS[i] for i in order)


@pytest.mark.parametrize("replacement", [
    "welp, draft offa lost w/ cancel", "welp, lost offa draft w/ review",
    "welp, lost never offa draft w/ cancel", "welp, read offa draft w/ review",
    "welp, lost offa draft w/ cancel and send it", "welp, lost offa draft w/ unknown",
])
def test_changed_or_missing_independent_record_leaves_question_open(replacement):
    assert decode_account(account([note(EVENTS[3]), replacement, note(EVENTS[0]), note(EVENTS[1])])) is None


@pytest.mark.parametrize("extra", [
    "welp, file offa marked w/ archived", "welp, archived never offa marked w/ file",
    "welp, archived offa marked w/ file then delete it", "welp, newplace offa marked w/ file",
])
def test_malformed_or_out_of_domain_record_cannot_unlock_an_outcome(extra):
    assert decode_account(account([*map(note, EVENTS[:3]), extra])) is None


@pytest.mark.parametrize("phrase", [
    'At “{}” I never tried “{}” and reached “{}”',
    'At “{}” I might try “{}” and reach “{}”',
    'As a joke, “{}” with “{}” goes to “{}”',
    'If “{}” takes “{}” it lands in “{}”',
])
def test_uniformly_unasserted_records_cannot_fill_a_missing_transition(phrase):
    text = account([phrase.format(*event) for event in EVENTS])
    assert decode_account(text) is None


def test_observed_actions_can_name_a_record_without_closing_its_inventory():
    text = account(list(map(note, EVENTS))).replace('At “read” the only controls were “sign”. ', '')
    spec, _ = decode_account(text)
    assert "read" not in {row.state for row in spec.action_inventories}
    result = settle_transition_account({"text": text})
    assert result[3]["status"] != "proved"
    assert result[3]["next_observation"]["state"] == "read"


@pytest.mark.parametrize("quoted", [False, True])
def test_separate_roles_and_multiword_labels_use_the_same_alignment(quoted):
    people = {"from": {"South Yard", "Oak", "Mill"}, "to": {"North Yard", "High", "Depot"}}
    receipts = [("South Yard", "North Yard"), ("Oak", "High"), ("Mill", "Depot")]
    words = ['“High” got it off “Oak”', '“North Yard” got it off “Mill”',
             '“Depot” got it off “Mill”', '“North Yard” got it off “South Yard”']
    if not quoted:
        words = [row.replace("“", "").replace("”", "") for row in words]
    result = align_observations(people, receipts, words)
    assert result.observations[1] == ("Mill", "North Yard")
    with pytest.raises(ValueError):
        align_observations(people, receipts, words + [words[0]])


def test_an_ambiguous_pair_cannot_be_chosen_to_make_a_mapping_unique():
    people = {"sender": set("abcdefgh"), "receiver": set("abcdefgh")}
    with pytest.raises(ValueError, match="indistinguishable"):
        align_observations(people, [("a", "b"), ("b", "a"), ("c", "d"), ("e", "f")],
                           ["a -> b", "c -> d", "e -> f", "g -> h"])


MEASUREMENTS = (
    "feed=5, drift=7 -> surplus=-2. "
    "feed=-3, drift=9 -> surplus=-12. "
    "feed=7, drift=3 -> surplus=4. "
)
SHORT_MEASUREMENTS = (
    "(4 in the tin off 7 with 3 skimmed). "
    "(-2 in the tin off 5 with 7 skimmed). "
    "(-12 in the tin off -3 with 9 skimmed). "
    "(six in the tin off one with minus five skimmed). "
    "(eight in the tin off 10 with two skimmed)."
)
NEW_MEASUREMENT = "(_ in the tin off minus four with six skimmed)"


@pytest.mark.parametrize("separator", [",", ";"])
def test_separate_measurement_records_can_teach_and_reopen_a_calculation(separator):
    import json

    from core.cognition.observation_prediction import predict_from_observations
    from core.learning.observed_procedure import (
        verifies_observed_procedure_source,
        work_observed_procedure,
    )

    text = MEASUREMENTS.replace(",", separator) + SHORT_MEASUREMENTS
    query = text + " " + NEW_MEASUREMENT + "?"
    result = predict_from_observations({"text": query})
    assert result[3]["status"] == "proved" and result[3]["result"] == -10, result
    assert passes_required_replay("prediction from observations", {"text": query}, result)
    assert [query[a:b] for a, b in result[3]["reading"]["learned_layout"]["witnesses"]] == [
        f"feed=7{separator} drift=3 -> surplus=4",
        f"feed=5{separator} drift=7 -> surplus=-2",
        f"feed=-3{separator} drift=9 -> surplus=-12",
    ]
    status, why, artifact = work_observed_procedure(text, "measurement records", apply=False)
    assert status == "checked", why
    assert verifies_observed_procedure_source(text, "measurement records", artifact, apply=False, retained_artifact=None)
    kept = json.loads(json.dumps(artifact))
    status, why, computed = work_observed_procedure(NEW_MEASUREMENT, "new record", apply=True, retained_artifact=kept)
    assert status == "checked" and computed["result"] == -10, why
    assert len(kept["examples"]["checks"]) == 2
    assert kept["examples"]["notation"]["check_index"] == 0


@pytest.mark.parametrize("change", [
    ("feed=-3, drift=9 -> surplus=-12", "feed=1, drift=-5 -> surplus=6"),
    ("feed=7, drift=3 -> surplus=4", "feed=7, drift=4 -> surplus=3"),
    ("feed=7, drift=3 -> surplus=4", "feed=7, drift=3 -> balance=4"),
    ("feed=7, drift=3 -> surplus=4", "feed=5, drift=7 -> surplus=-2"),
    ("-12 in the tin off -3", "-3 in the tin off -12"),
])
def test_conflicting_measurement_accounts_and_checks_cannot_teach_a_mapping(change):
    from core.learning.observed_procedure import read_procedure_examples

    text = (MEASUREMENTS + SHORT_MEASUREMENTS).replace(*change)
    with pytest.raises(ValueError):
        read_procedure_examples(text)


def test_paired_records_still_accept_semicolons_between_inputs():
    from core.learning.observed_procedure import read_procedure_examples

    source = (
        "feed=7; drift=3 -> surplus=4 (4 | 7 | 3). "
        "feed=5; drift=7 -> surplus=-2 (-2 | 5 | 7). "
        "(-12 | -3 | 9). (6 | 1 | -5)."
    )
    examples, reading = read_procedure_examples(source)
    assert reading["learned_layout"]["roles"] == {"1": "surplus", "2": "feed", "3": "drift"}
    assert [row["output"] for row in examples["checks"]] == [-12, 6]


@pytest.mark.parametrize("order", permutations(range(3)))
def test_a_shorthand_reordering_cannot_promote_the_reference_check(order):
    from core.learning.observed_procedure import read_procedure_examples

    description = "a=2, b=2 -> c=4. a=3, b=3 -> c=6. a=4, b=1 -> c=5. "
    records = ("(4 off 2 with 2). ", "(6 off 3 with 3). ", "(5 off 4 with 1). ")
    source = description + "".join(records[i] for i in order) + "(10 off 2 with 8). (9 off 5 with 4)."
    with pytest.raises(ValueError, match="unique"):
        read_procedure_examples(source)
