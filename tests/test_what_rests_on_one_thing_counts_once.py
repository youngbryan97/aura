"""What her faculties say is weighed as evidence: by how much better than chance each has been, once for each thing it
rests on, and by the model that said it.

Summed by the share of its views each had had borne out, three views from one source outvoted a better one, and a
decision came out as a majority would have it. A review of her code by ChatGPT that Bryan passed on (29 November 2026)
said to hold it to the best faculty alone and to a majority, and this does, by the code that decides.
"""
from __future__ import annotations

import ast
import asyncio
import random
import re
from pathlib import Path

import pytest
from scipy.special import digamma

from core.cognition import a_decision_asked_of_her_mind as mind
from core.cognition.a_decision_asked_of_her_mind import HER_MODEL, Answer, Asked, Heard, counts_for

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
KIND = "a test of what rests on what"


def _says(faculty: str, option: str, *sources: str, support: float = 1.0) -> Answer:
    return Answer(faculty, {option: support}, rests_on=frozenset(sources), record=faculty)


def _weighed(answers: list[Answer], record: dict[str, tuple[int, int]], *, options=("a", "b"), one_right: bool = True):
    kept = {KIND: {"faculties": {name: list(held) for name, held in record.items()}}}
    return mind._weighed(Asked(KIND, options, one_right=one_right), answers, kept)


# ── how much a view counts ──────────────────────────────────────────────────


@pytest.mark.parametrize(("right", "said"), [(5, 7), (17, 20), (90, 100), (500, 500), (3, 40)])
def test_it_counts_as_the_odds_that_it_is_right_are_known_to_be(right, said):
    """With chance next to nothing, what is taken of a faculty beforehand says nothing, and the mean is known exactly."""
    import math

    among = 10**9
    assert counts_for(right, said, among) - math.log(among - 1) == pytest.approx(digamma(right + 1) - digamma(said - right + 1), abs=2e-3)


def test_one_with_no_record_is_heard_and_one_no_better_than_chance_hardly_is():
    assert counts_for(0, 0, 2) == pytest.approx(1.386294, abs=1e-4)
    weights = [counts_for(right, 20, 2) for right in range(21)]
    assert weights == sorted(weights) and weights[0] > 0.0, "it is never less than nothing"
    assert counts_for(10, 20, 2) < counts_for(0, 0, 2) / 3 < counts_for(18, 20, 2) / 3
    assert counts_for(1000, 2000, 2) < 0.05
    # Right four times in ten is worse than chance between two, and much better than chance among ten.
    assert counts_for(4, 10, 2) < 0.5 and counts_for(4, 10, 10) > 1.5


def test_how_many_options_there_are_is_chance_only_where_one_of_them_is_right():
    record, answers = {"it": (4, 10)}, [_says("it", "a")]
    options = tuple("abcdefghij")
    assert _weighed(answers, record, options=options)[2]["a"] == pytest.approx(counts_for(4, 10, 10))
    assert _weighed(answers, record, options=options, one_right=False)[2]["a"] == pytest.approx(counts_for(4, 10, 2))


# ── what rests on one thing ─────────────────────────────────────────────────

RECORD = {"good": (17, 20), "first": (14, 20), "second": (14, 20), "third": (13, 20)}


def test_several_that_rest_on_one_thing_are_heard_once():
    copies = [_says(name, "b", "one source") for name in ("first", "second", "third")]
    assert _weighed([_says("good", "a"), *copies], RECORD)[0] == "a"
    assert _weighed([_says("good", "a"), *(_says(one.faculty, "b") for one in copies)], RECORD)[0] == "b", "three apart are three"
    assert _weighed(copies, RECORD)[2]["b"] == pytest.approx(counts_for(14, 20, 2)), "as much as the most borne out of them"


def test_where_they_differ_they_count_for_the_mean_of_what_they_say():
    both = [_says("first", "a", "one source", support=1.0), _says("second", "a", "one source", support=-0.5)]
    assert _weighed(both, RECORD)[2]["a"] == pytest.approx(counts_for(14, 20, 2) * 0.25)
    # One with no view of an option takes nothing from what another says of it.
    assert _weighed([both[0], _says("second", "b", "one source")], RECORD)[2]["a"] == pytest.approx(counts_for(14, 20, 2))


def test_two_that_share_nothing_are_together_where_another_rests_on_both():
    first, second, both = _says("first", "a", "x"), _says("second", "a", "y"), _says("third", "a", "x", "y")
    for order in ([first, second, both], [both, second, first], [first, both, second]):
        assert len(mind._resting_together(order)) == 1
    assert len(mind._resting_together([first, second])) == 2
    assert len(mind._resting_together([_says("first", "a"), _says("second", "a")])) == 2, "with nothing said they are apart"


def test_what_is_ruled_out_is_out_whatever_it_rests_on():
    assert _weighed([_says("first", "a", "one source"), Answer("second", {}, frozenset({"a"}), rests_on=frozenset({"one source"}))], RECORD)[2] == {"b": 0.0}


# ── which of her faculties do ───────────────────────────────────────────────


def _asks_her_model(node: ast.AST) -> bool:
    return any(isinstance(one, ast.Call) and getattr(one.func, "id", getattr(one.func, "attr", "")) in {"ask_her_model", "_her_understanding"}
               for one in ast.walk(node))


def test_everything_that_answers_by_asking_her_model_says_so():
    found, seen, written = {}, 0, 0
    for path in sorted((ROOT / "core").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "@answers(" not in text:
            continue
        written += len(re.findall(r"^\s*@answers\(", text, re.MULTILINE))
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for mark in node.decorator_list:
                    if isinstance(mark, ast.Call) and getattr(mark.func, "id", "") == "answers":
                        seen += 1
                        said = next((ast.unparse(k.value) for k in mark.keywords if k.arg == "rests_on"), "")
                        found[f"{path.stem}.{node.name}"] = (_asks_her_model(node), "HER_MODEL" in said)
    # Each that is written was looked at, however few there come to be: each time her model is taken out of a decision
    # there is one fewer. This asked for at least 16 until two were taken out on 30 November and 1 December 2026.
    assert seen == written > 0
    assert [name for name, (asks, says) in found.items() if asks and not says] == []
    assert "how_she_goes_about_it.planned" not in found
    assert not any(name.startswith("asking_her_sources.") for name in found)


def test_what_was_registered_is_what_each_answer_carries(monkeypatch):
    monkeypatch.setattr(mind, "_which_model", lambda: "a model")
    monkeypatch.setattr(mind, "_ANSWERERS", {})
    monkeypatch.setattr(mind, "_RESTS_ON", {})
    mind.answers("its own", kinds=(KIND,))(lambda asked: Answer("its own", {"a": 0.5}))
    mind.answers("her model's", kinds=(KIND,), rests_on=(HER_MODEL,))(lambda asked: Answer("her model's", {"a": 0.5}))
    heard = {one.faculty: one for one in asyncio.run(mind.ask_her_mind(Asked(KIND, ("a", "b"), asks_her_sources=False))).answers}
    assert (heard["its own"].rests_on, heard["its own"].record) == (frozenset(), "its own")
    assert (heard["her model's"].rests_on, heard["her model's"].record) == (frozenset({HER_MODEL}), "her model's, by a model")


# ── which model said it ─────────────────────────────────────────────────────


@pytest.fixture
def kept(monkeypatch):
    import core.runtime.what_she_learned as learned

    held: dict = {}

    def change(name, how, then=None):
        changed = how(held)
        if changed is not None and then is not None:
            then()

    monkeypatch.setattr(learned, "change", change)
    monkeypatch.setattr(learned, "recall", lambda name: held)
    monkeypatch.setattr(mind, "_publish", lambda *_: None)
    return held


def test_another_model_starts_from_none_of_what_the_one_before_was_worth(kept, monkeypatch):
    monkeypatch.setattr(mind, "_ANSWERERS", {})
    monkeypatch.setattr(mind, "_RESTS_ON", {})
    mind.answers("her model's", kinds=(KIND,), rests_on=(HER_MODEL,))(lambda asked: Answer("her model's", {"a": 1.0}))
    mind.answers("her own", kinds=(KIND,))(lambda asked: Answer("her own", {"a": 1.0}))
    now = ["the first"]
    monkeypatch.setattr(mind, "_which_model", lambda: now[0])

    def ask() -> Heard:
        return asyncio.run(mind.ask_her_mind(Asked(KIND, ("a", "b"), asks_her_sources=False)))

    before = [ask() for _ in range(4)]
    for heard in before[:3]:
        mind.came_of_it(heard, "a", True)
    assert mind.worth_of(KIND, "her model's") == mind.worth_of(KIND, "her own") == pytest.approx(4 / 5)
    now[0] = "the second"
    assert mind.worth_of(KIND, "her model's") == 0.5 and mind.worth_of(KIND, "her own") == pytest.approx(4 / 5)
    # What comes of what the first said is told of the first, though the second is hers by then.
    mind.came_of_it(before[3], "a", False)
    assert kept[KIND]["faculties"] == {"her model's, by the first": [3, 4], "her own": [3, 4]}
    assert ask().standing["a"] == pytest.approx(counts_for(3, 4, 2)), "what a model has been worth is known, and decides nothing"
    now[0] = "the first"
    assert mind.worth_of(KIND, "her model's") == pytest.approx(4 / 6), "and what the first was worth is still known"


def test_where_which_model_it_is_cannot_be_told_it_is_not_taken_for_one_that_can(monkeypatch):
    monkeypatch.setattr(mind, "_which_model", lambda: "")
    assert mind._record_of("it", frozenset({HER_MODEL})) == "it, by a model not known" and mind._record_of("it", frozenset()) == "it"


def test_an_objective_tells_of_the_model_that_spoke_for_it(kept, monkeypatch):
    from types import SimpleNamespace

    from core.agency import bettering_herself as better

    chosen = Heard(Asked(better.WHICH, ("act:a", "act:b")), [Answer("what she was told", {"act:a": 1.0}, rests_on=frozenset({HER_MODEL}),
                                                                   record="what she was told, by the first")], "act:a", "")
    project = SimpleNamespace(measured={"key": "act:a", "heard": better._heard_as_kept(chosen)})
    monkeypatch.setattr(mind, "_which_model", lambda: "the second")
    better._told_what_came_of_it(project, True)
    assert kept[better.WHICH]["faculties"] == {"what she was told, by the first": [1, 1]}


# ── by the code that decides ────────────────────────────────────────────────

#: How often each faculty is right, which of them copy one source, and how many options there are.
WORLDS = {
    "one good, three copies of a poor one": ([0.85, 0.6, 0.6, 0.6], [0, 1, 1, 1], 2),
    "one good, two poor, all apart": ([0.9, 0.6, 0.6], [0, 1, 2], 2),
    "three alike, all apart": ([0.7, 0.7, 0.7], [0, 1, 2], 2),
    "ten options: one good, three copies": ([0.7, 0.35, 0.35, 0.35], [0, 1, 1, 1], 10),
    "ten options: four middling, all apart": ([0.4] * 4, [0, 1, 2, 3], 10),
}


def _decides(kept: dict, pick: random.Random, rates: list[float], sources: list[int], among: int, times: int) -> tuple[float, float, float]:
    """How often what her mind chose was right over the second half, and what the best alone and a majority would have
    chosen over the same decisions."""
    kept.clear()
    options, best, hers, alone, most = tuple(f"o{i}" for i in range(among)), rates.index(max(rates)), 0, 0, 0
    for at in range(times):
        right, said = pick.choice(options), {}
        for rate, source in zip(rates, sources, strict=True):
            if source not in said:
                said[source] = right if pick.random() < rate else pick.choice([one for one in options if one != right])
        asked = Asked(KIND, options, one_right=True)
        heard = [Answer(f"f{i}", {said[source]: 1.0}, rests_on=frozenset({f"s{source}"}), record=f"f{i}") for i, source in enumerate(sources)]
        chosen, _why, standing = mind._weighed(asked, heard, kept)
        if chosen is None:
            chosen = pick.choice([one for one in options if standing[one] == max(standing.values())])
        # This simulation has an exact oracle for the selected trial. A
        # successful trial establishes the answer to its closed question.
        adjudication = (mind.DecisionAdjudication(asked.id, right, "simulation oracle", f"trial {at}")
                        if chosen == right else None)
        mind.came_of_it(Heard(asked, heard, chosen, ""), chosen, chosen == right, adjudication=adjudication)
        if at >= times // 2:
            votes = [said[source] for source in sources]
            hers += chosen == right
            alone += said[sources[best]] == right
            most += pick.choice([one for one in set(votes) if votes.count(one) == max(map(votes.count, votes))]) == right
    half = times - times // 2
    return hers / half, alone / half, most / half


@pytest.mark.parametrize("world", WORLDS)
def test_it_does_as_well_as_the_best_alone_and_as_a_majority_whichever_is_better(kept, world):
    pick = random.Random(world)
    runs = [_decides(kept, pick, *WORLDS[world], 400) for _ in range(12)]
    hers, alone, most = (sum(column) / len(runs) for column in zip(*runs, strict=True))
    # Over 2,400 decisions, one that is right half the time is within two in a hundred of that, twice in three.
    assert hers >= max(alone, most) - 0.03, (hers, alone, most)
