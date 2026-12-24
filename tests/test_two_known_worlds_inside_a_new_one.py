"""What was solved before is known again when it is only a part of something new, however much has been solved since."""
from __future__ import annotations

import random

import pytest

from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
from core.cognition.finite_state_abstraction import FiniteObservationWorld, abstract_finite_outcomes
from tools.check_worlds_inside_a_world import (
    PLACES,
    joined,
    judge,
    kinds,
    measure,
    part,
    right,
    told,
)


def _solve(rows, rng, memory=None):
    world, names = told(rows, rng)
    return abstract_finite_outcomes(FiniteObservationWorld.model_validate(world), memory=memory), world, names


def test_both_are_found_after_fifteen_others(tmp_path, monkeypatch):
    """At e6098da8a the search looked one step ahead, so nearly every kept world seemed to fit and the twelve newest used up what it may
    check. It knew 125 of 277 kinds of decision here."""
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    found = measure(0, 8)
    assert found["right"] == found["places"] == found["changed_places"] == found["changed_right"] == 8 * 22
    assert found["taken_from_memory"] == found["decision_kinds_met_before"] > found["changed_taken_from_memory"] == found["changed_kinds_met_before"] > 0
    assert found["same_as_unaided"] == 8


@pytest.mark.parametrize("ways", [1, 2, 3])
def test_worlds_with_ways_back_in_them(tmp_path, ways):
    rng = random.Random(ways)
    store = tmp_path / "kept.sqlite"

    def world(places):
        rows = [{"owner": "hers", "terminal": end, "to": []} for end in (-1, 1)]
        return rows + [{"owner": rng.choice(("hers", "against")), "terminal": None, "to": [rng.randrange(places) for _ in range(ways)]}
                       for _ in range(2, places)]

    mine = world(9)
    for rows in (mine, *(world(rng.randrange(4, 9)) for _ in range(14))):
        _solve(rows, rng, FiniteOutcomeMemory(store))
    whole = [*mine, {"owner": "against", "terminal": None, "to": [8, 7, 1]}]
    memory = FiniteOutcomeMemory(store)
    proof, world_told, _names = _solve(whole, rng, memory)
    assert proof == abstract_finite_outcomes(FiniteObservationWorld.model_validate(world_told))
    known = {proof["class_by_state"][name] for name, row in zip(_names, whole, strict=True) if row["to"]}
    assert memory.reused_decisions >= len(known) - 1


def test_the_judge_can_tell_a_wrong_answer():
    rng = random.Random(5)
    whole = joined(rng, part(rng), part(rng))
    proof, world, names = _solve(whole, rng)
    assert right(proof, world, names, whole) == len(whole) == 2 * PLACES + 4
    turned = [dict(row) for row in whole]
    turned[-1]["owner"] = "hers" if turned[-1]["owner"] == "against" else "against"
    others = [i for i, (mine, theirs) in enumerate(zip(judge(whole), judge(turned), strict=True)) if mine != theirs]
    assert right(proof, world, names, turned) == len(whole) - len(others)
    assert kinds(whole)[-1] != kinds(turned)[-1]


def test_a_kept_world_that_was_tampered_with_is_passed_over(tmp_path):
    import json
    import sqlite3
    from hashlib import sha256

    rng, store = random.Random(3), tmp_path / "kept.sqlite"
    rows = part(rng)
    _solve(rows, rng, FiniteOutcomeMemory(store))
    with sqlite3.connect(store) as db:
        (revision, body), = db.execute("SELECT revision, body FROM floor_policy_candidates").fetchall()
        changed = json.loads(body)
        changed["receipt"]["outcomes"][-1] = [0, 0]
        body = json.dumps(changed, sort_keys=True, separators=(",", ":"))
        db.execute("UPDATE floor_policy_candidates SET body = ?, digest = ? WHERE revision = ?", (body, sha256(body.encode()).hexdigest(), revision))
    memory = FiniteOutcomeMemory(store)
    proof, world, names = _solve(rows, rng, memory)
    assert memory.rejected == 1 and not memory.reused_decisions and right(proof, world, names, rows) == len(rows)
