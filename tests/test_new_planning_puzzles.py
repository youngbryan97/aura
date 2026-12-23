"""Planning puzzles made new for a run are worded as PlanBench words its own, are none of its own, and are judged by its rules."""
from __future__ import annotations

import json

import pytest

from outside_bar import planbench
from tools import new_planning_puzzles as new
from tools import run_g12_whole as arm

pytestmark = pytest.mark.skipif(not planbench.ROOT.exists(), reason="PlanBench is not on this machine")


@pytest.mark.parametrize("domain", new.SAYS)
def test_every_puzzle_planbench_has_is_worded_the_same(domain):
    for task in planbench.tasks(domain):
        start, goal = planbench.instance(domain, task["truth"]["instance_id"])
        assert new.worded(task["request"].rpartition("[STATEMENT]")[0], start, goal, domain).strip() == task["request"].strip()


@pytest.mark.parametrize("domain", new.SAYS)
def test_the_puzzles_are_new_and_the_same_seed_makes_the_same_ones(domain):
    made = new.made(domain, 30, "a seed")
    theirs = {task["request"].strip() for task in planbench.tasks(domain)}
    assert len({one["request"] for one in made}) == 30 and not theirs & {one["request"].strip() for one in made}
    assert made == new.made(domain, 30, "a seed") and made != new.made(domain, 30, "another")
    assert all(not set(one["truth"]["goal"]) <= set(one["truth"]["start"]) for one in made)


@pytest.mark.parametrize("domain", new.SAYS)
def test_a_plan_is_judged_as_planbench_judges_it(domain):
    for task in planbench.tasks(domain)[:60]:
        start, goal = planbench.instance(domain, task["truth"]["instance_id"])
        truth = {"domain": domain, "start": sorted(start), "goal": sorted(goal)}
        whole = planbench.plan_as_text(task["truth"]["ground_truth_plan"], domain)
        steps = whole.split("\n")
        for reply in (whole, "\n".join(steps[1:]), "\n".join(steps[:-2]), "\n".join(reversed(steps[:-1])), ""):
            assert new.right(reply, truth) == planbench.grade(reply, task["truth"])[0], reply
        assert new.right(whole, truth)


def test_the_run_asks_the_new_puzzles_as_unseen_and_judges_them_by_their_own_goal(monkeypatch, tmp_path):
    monkeypatch.setattr(new, "KEPT", tmp_path / "puzzles.json")
    made = {domain: new.made(domain, 3, "a seed") for domain in new.SAYS}
    new.KEPT.write_text(json.dumps({"seed": "a seed", "puzzles": made}), encoding="utf-8")
    asked = arm.earlier_requests(["blocksworld_new"], "test")
    assert [case["id"] for case in asked] == ["blocksworld_new:0", "blocksworld_new:1", "blocksworld_new:2"]
    assert not arm.earlier_requests(["blocksworld_new"], "development")
    assert arm.earlier_right("blocksworld_new", "pick up the red block", asked[0]["truth"]) == {"right": False}
