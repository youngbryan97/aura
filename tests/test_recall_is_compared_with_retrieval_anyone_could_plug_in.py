"""Her memory's recall is compared with retrieval anyone could plug in, on chatter that resembles the fact
(tools/capability_ablation.py). Until 1 December 2026 every fact was followed by the same five lines about the weather
and a lightbulb, which any ranker tells from the fact, and there was no off-the-shelf retrieval arm to beat."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import capability_ablation as ablation  # noqa: E402


def test_each_fact_has_a_lure_of_its_kind_nearer_the_question_with_another_answer():
    for task in ablation.battery(40):
        lure = task.turns[1 + len(task.turns[1:-1]) // 2]
        assert lure not in ablation.battery(40, lures=False)[0].turns
        assert task.answer_key.lower() not in lure.lower(), (task.task_id, lure)
        assert task.turns.index(lure) > 0                                    # after the fact, nearer the question


def test_without_lures_the_battery_is_the_one_before():
    assert all(len(set(t.turns[1:-1]) & {
        "Anyway, the weather has been strange this week.", "I might reorganise the kitchen shelves.",
        "There is a queue at the post office again.", "The bins go out tomorrow, I think.",
        "I still have not replaced that lightbulb."}) == len(set(t.turns[1:-1])) for t in ablation.battery(10, lures=False))


def test_bm25_reaches_a_fact_by_the_words_it_shares_with_the_question_and_keeps_to_the_budget():
    tasks = ablation.battery(40)
    reached = [t.task_id for t in tasks if t.turns[0] in ablation.bm25_ranked(t.turns[:-1], t.turns[-1], 12)]
    assert all(len(ablation.bm25_ranked(t.turns[:-1], t.turns[-1], 12)) == 12 for t in tasks)
    # 39 of 40 on 1 December 2026. "I work as a hydrologist" shares no word with "What is my job?": retrieval by words
    # does not reach a fact said in other words.
    assert len(reached) >= 39 and "job" not in reached, sorted({t.task_id for t in tasks} - set(reached))


def test_a_turn_that_shares_no_word_with_the_question_is_not_retrieved_for_where_it_stands():
    history = ["The fact, first of all.", "chatter one", "chatter two", "chatter three"]
    assert ablation.bm25_ranked(history, "Nothing in common?", 2) == ["chatter three", "chatter two"]
    assert ablation.bm25_ranked([], "anything", 3) == []


def test_the_retrieval_arm_is_held_to_the_same_budget_as_every_other():
    budgets = ablation.budgets(max_output_tokens=64, max_wall_clock_s=60.0, model_id="m")
    assert ablation.BM25 in ablation.CONDITIONS and {b.condition for b in budgets} == set(ablation.CONDITIONS)
    assert ablation.check_budget_parity(budgets).to_dict()
