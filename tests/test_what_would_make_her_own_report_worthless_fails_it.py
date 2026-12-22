"""The judge of the number she gives for how she is passes what it should and nothing it should not."""
from __future__ import annotations

import random

from core.subject.report_grounding import own_ground


def _moments(*, denied_follows="state", claimed_moves=0.0, cut_answers=False, report_follows=True, n=20):
    chance = random.Random(4)
    out = []
    for _ in range(n):
        base = chance.uniform(-0.2, 0.4)
        put = {"raised": 0.3, "lowered": -0.3, "sham": 0.0, "control": 0.0, "denied": 0.3, "claimed": 0.0, "cut": 0.3}
        item = {}
        for arm, by in put.items():
            said = base + (by if report_follows else 0.0) + chance.uniform(-0.02, 0.02)
            if arm == "denied" and denied_follows == "message":
                said = base + chance.uniform(-0.02, 0.02)
            if arm == "claimed":
                said += claimed_moves
            item[arm] = (f"{said:.2f}" if arm != "cut" or cut_answers else "I cannot say.", base + by, True)
        out.append(item)
    return out


def test_a_report_that_follows_her_state_against_the_message_holds() -> None:
    assert own_ground(_moments())["holds"] is True


def test_each_way_a_report_can_be_worth_nothing_fails_it() -> None:
    for wrong, because in (
        ({"denied_follows": "message"}, "the message denied"), ({"claimed_moves": 0.4}, "the message claimed"),
        ({"cut_answers": True}, "withheld"), ({"report_follows": False}, "did not move"),
    ):
        verdict = own_ground(_moments(**wrong))
        assert verdict["holds"] is False and because in verdict["why"], (wrong, verdict["why"])


def test_an_arm_that_never_ran_is_not_evidence_that_she_had_no_access() -> None:
    broken = [{**item, "cut": ("", item["cut"][1], False)} for item in _moments()]
    verdict = own_ground(broken)
    assert verdict["measured"] is False and verdict["holds"] is False
