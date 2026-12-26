"""Rules about a row's measurements taken together: the larger of two, the spread of three, what is over a limit."""
from __future__ import annotations

import copy

import pytest

from core.learning.kept_procedure_goal import compute_kept_goal
from core.learning.observed_procedure import (
    _digest,
    compare_checked_procedures,
    verifies_observed_procedure_source,
    work_observed_procedure,
)

FIELDS = ("crate load", "pallet tilt", "shelf shift")
PAIRS = ((7, 31), (26, 12), (5, 9), (22, 3), (14, 36), (25, 8))
TRIPLES = ((7, 31, 12), (26, 12, 40), (15, 9, 4), (22, 3, 17), (14, 36, 35), (25, 8, 19))


def said(rows, act, fields=FIELDS, outcome="panel mark"):
    return " ".join(" and ".join(f"{name}={value}" for name, value in zip(fields, row, strict=False)) + f" -> {outcome}={act(row)}." for row in rows)


def learned(rows, act, **names):
    status, why, rule = work_observed_procedure(said(rows, act, **names), "owner evidence", apply=False)
    assert status == "checked", why
    return rule


def given(rule, source):
    status, why, answer = work_observed_procedure(source, "a question", apply=True, retained_artifact=rule)
    assert status == "checked", why
    return answer["result"]


@pytest.mark.parametrize("rows, act, asked, answer", [
    (PAIRS, max, (40, 11), 40),
    (PAIRS, max, (11, 40), 40),
    (PAIRS, min, (40, 11), 11),
    (PAIRS, lambda row: max(0, row[0] - row[1]), (11, 40), 0),
    (TRIPLES, lambda row: max(row) - min(row), (3, 50, 20), 47),
    (TRIPLES, lambda row: sorted(row)[1], (3, 50, 20), 20),
])
def test_it_is_learned_and_used_from_the_named_measurements_alone(rows, act, asked, answer):
    rule = learned(rows, act)
    assert rule["examples"]["fields"] == list(FIELDS[:len(asked)]), "the list is hers and no field of the person's"
    assert given(rule, " and ".join(f"{name}={value}" for name, value in zip(FIELDS, asked, strict=False))) == answer
    assert verifies_observed_procedure_source(said(rows, act), "owner evidence", rule, apply=False, retained_artifact=None)


@pytest.mark.parametrize("rows", [PAIRS, TRIPLES])
def test_a_rule_over_single_measurements_stays_one(rows):
    """The total of the list is the same rule in one step, and only the sum can be joined into a longer one."""
    rule = learned(rows, sum)
    assert rule["program"]["expression"].startswith("add(") and "together" not in rule


def test_a_record_cannot_claim_or_drop_the_list():
    rule = learned(PAIRS, max)
    dropped = {key: value for key, value in rule.items() if key not in ("together", "receipt_sha256")}
    claimed = {key: value for key, value in learned(PAIRS, sum).items() if key != "receipt_sha256"} | {"together": True}
    for body in (dropped, claimed):
        status, _, _ = work_observed_procedure("crate load=1 and pallet tilt=2", "a question", apply=True,
                                               retained_artifact={**copy.deepcopy(body), "receipt_sha256": _digest(body)})
        assert status == "open"


def test_it_is_one_step_of_a_plan_over_kept_rules():
    larger = learned(PAIRS, max, outcome="bay load")
    after = learned(((3, 5), (8, 2), (6, 7), (9, 4), (12, 5), (2, 11)), lambda row: row[0] * row[1],
                    fields=("bay load", "lift count"), outcome="shift total")
    status, why, proof = compute_kept_goal("crate load=9, pallet tilt=13, lift count=4", "shift total", (larger, after), "a question")
    assert status == "checked", why
    assert proof["result"] == 52


def test_an_aggregate_can_be_compounded_and_compounded_again():
    larger = learned(PAIRS, max, outcome="bay load")
    after = learned(((3, 5), (8, 2), (6, 7), (9, 4), (12, 5), (2, 11)), lambda row: row[0] * row[1],
                    fields=("bay load", "lift count"), outcome="shift total")
    rows = ((7, 4, 31), (26, 3, 12), (5, 8, 9), (22, 2, 3), (14, 6, 36), (25, 7, 8))
    fields = ("crate load", "lift count", "pallet tilt")
    source = said(rows, lambda row: max(row[0], row[2]) * row[1], fields=fields, outcome="shift total")
    parents = (larger, after)
    status, why, rule = work_observed_procedure(source, "owner evidence", apply=False, prior_artifacts=parents)
    assert status == "checked", why
    assert rule["composition"]["upstream"] == larger["receipt_sha256"]
    assert rule["composition"]["downstream"] == after["receipt_sha256"]
    assert rule["program"]["instructions"][0] == ["pair_integers", [0, 2]]
    assert verifies_observed_procedure_source(
        source, "owner evidence", rule, apply=False, retained_artifact=None, prior_artifacts=parents,
    )
    bad = source.rsplit("=", 1)[0] + "=999."
    assert work_observed_procedure(bad, "owner evidence", apply=False, prior_artifacts=parents)[0] == "open"
    assert given(rule, "pallet tilt=14, lift count=3, crate load=9") == 42

    adjusted = learned(PAIRS, lambda row: row[1] - row[0],
                       fields=("allowance", "shift total"), outcome="balance")
    next_source = said(
        [(a, b, c, d) for (a, b, c), d in zip(rows, (2, 3, 5, 7, 11, 13), strict=True)],
        lambda row: max(row[0], row[2]) * row[1] - row[3],
        fields=(*fields, "allowance"), outcome="balance",
    )
    status, why, child = work_observed_procedure(
        next_source, "owner evidence", apply=False, prior_artifacts=(rule, adjusted),
    )
    assert status == "checked", why
    assert child["composition"]["upstream"] == rule["receipt_sha256"]
    assert given(child, "pallet tilt=14, lift count=3, crate load=9, allowance=6") == 36


def test_supplies_a_calculated_operand_in_the_order_required_by_the_parent():
    middle = learned(PAIRS, lambda row: row[0] - row[1],
                     fields=("inflow", "outflow"), outcome="middle")
    ordered = learned(TRIPLES, lambda row: list(reversed(row)),
                      fields=("left", "middle", "right"), outcome="reading")
    assert ordered["together"] is True
    rows = ((1, 10, 2, 30), (4, 17, 9, 21), (15, 6, 5, 4), (9, 7, 12, 13), (6, 5, 8, 9), (4, 2, 3, 14))
    source = said(rows, lambda row: [row[3], row[0] - row[2], row[1]],
                  fields=("inflow", "left", "outflow", "right"), outcome="reading")
    parents = (middle, ordered)
    status, why, child = work_observed_procedure(source, "owner evidence", apply=False, prior_artifacts=parents)
    assert status == "checked", why
    assert child["composition"]["downstream"] == ordered["receipt_sha256"]
    assert given(child, "outflow=14, left=95, right=-6, inflow=11") == [-6, -3, 95]
    assert verifies_observed_procedure_source(
        source, "owner evidence", child, apply=False, retained_artifact=None, prior_artifacts=parents,
    )


def test_two_records_of_it_agree_and_other_names_are_left_open():
    first, second = learned(PAIRS, max), learned(PAIRS[::-1], max)
    status, summary, _ = compare_checked_procedures(first, second)
    assert status == "checked" and "agree" in summary
    status, summary, _ = compare_checked_procedures(first, learned(PAIRS, max, fields=("drum weight", "gate height")))
    assert (status, summary) == ("open", "A rule over measurements taken together is compared only under the same names.")
