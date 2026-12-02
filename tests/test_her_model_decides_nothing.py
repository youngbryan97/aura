"""Her model decides nothing: it starts, stops and chooses no act of hers.

Bryan, 30 November 2026: "The model shouldnt be directing any of this. And it shouldn't be the authority or deciding
factor. As a consultant, yes. But the entire purpose is for the model to be used as a semantic and vocal organ. Not as
the mind." Until then it named what her mind turned to wherever the rest of it left that open. It could stop her using
a skill her mind had chosen, and it wrote the steps of her promises. What it said of a fault decided whether her repair
went on.
"""
from __future__ import annotations

import ast
import asyncio
import random
from pathlib import Path

import pytest

from core.cognition import a_decision_asked_of_her_mind as mind
from core.cognition.a_decision_asked_of_her_mind import (
    HER_MODEL,
    Answer,
    Asked,
    answers,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
KIND = "a test of what her model decides"


@pytest.fixture
def alone(monkeypatch):
    """No faculty but those a test registers, and nothing learned of any."""
    monkeypatch.setattr(mind, "_ANSWERERS", {})
    monkeypatch.setattr(mind, "_RESTS_ON", {})
    monkeypatch.setattr(mind, "_READS_WORDS", set())
    monkeypatch.setattr(mind, "_kept", lambda: {})
    monkeypatch.setattr(mind, "_publish", lambda *_how: None)


def _a_view(pick: random.Random, options: tuple[str, ...], name: str, *rests_on: str) -> Answer:
    said = {option: round(pick.uniform(-1.0, 1.0), 2) for option in options if pick.random() < 0.6}
    out = frozenset(option for option in options if pick.random() < 0.15)
    return Answer(name, said, out, rests_on=frozenset(rests_on), record=name)


@pytest.mark.parametrize("one_right", [True, False])
def test_whatever_her_model_says_a_decision_comes_to_what_it_would_without_it(one_right):
    pick, came_to = random.Random(30), {"chosen": 0, "left open": 0}
    for _ in range(4000):
        options = tuple("abcde")[:pick.randint(1, 5)]
        asked = Asked(KIND, options, one_right=one_right)
        hers = [_a_view(pick, options, f"hers {n}", *(["shared"] if pick.random() < 0.3 else [])) for n in range(pick.randint(0, 3))]
        models = [_a_view(pick, options, f"model {n}", HER_MODEL, *(["shared"] if pick.random() < 0.5 else []))
                  for n in range(pick.randint(1, 3))]
        kept = {KIND: {"faculties": {one.record: [pick.randint(0, 50), 50] for one in (*hers, *models) if pick.random() < 0.8}}}
        everything = [*hers, *models]
        pick.shuffle(everything)
        without, with_it = mind._weighed(asked, hers, kept), mind._weighed(asked, everything, kept)
        assert with_it[:2] == without[:2] and with_it[2] == pytest.approx(without[2])
        came_to["chosen" if without[0] is not None else "left open"] += 1
    assert min(came_to.values()) > 400, "both were tried, many times"


@pytest.mark.parametrize("costly", [True, False])
def test_where_only_her_model_speaks_nothing_is_chosen_and_it_is_heard_and_scored(alone, monkeypatch, costly):
    answers("her model", kinds=(KIND,), costly=costly, rests_on=(HER_MODEL,))(
        lambda asked: Answer("her model", {"a": 1.0}, frozenset({"b"})))
    asked = Asked(KIND, ("a", "b"), asks_her_sources=False)
    heard = asyncio.run(mind.ask_her_mind(asked))
    assert heard.chosen is None and set(heard.standing) == {"a", "b"}, "what it rules out is not ruled out"
    (said,) = heard.answers
    assert said.favours == {"a": 1.0} and not said.decides

    import core.runtime.what_she_learned as learned

    held: dict = {}
    monkeypatch.setattr(learned, "change", lambda _name, how, then=None: how(held))
    mind.came_of_it(heard, "a", True)
    assert next(iter(held[KIND]["faculties"].values())) == [1, 1], "what it said is still held against what came of it"


def test_it_is_not_what_breaks_a_tie_or_stops_what_the_rest_came_to(alone):
    answers("one", kinds=(KIND,))(lambda asked: Answer("one", {"a": 1.0}))
    answers("two", kinds=(KIND,))(lambda asked: Answer("two", {"b": 1.0}) if asked.key == "level" else None)
    answers("her model", kinds=(KIND,), rests_on=(HER_MODEL,))(lambda asked: Answer("her model", {"a": -1.0, "b": 1.0}, frozenset({"a"})))
    assert asyncio.run(mind.ask_her_mind(Asked(KIND, ("a", "b"), key="level", asks_her_sources=False))).chosen is None
    assert asyncio.run(mind.ask_her_mind(Asked(KIND, ("a", "b"), asks_her_sources=False))).chosen == "a"


def test_a_semantic_label_does_not_allow_a_model_vote(alone):
    def reads(**how):
        answers("her model", kinds=(KIND,), rests_on=(HER_MODEL,), **how)(lambda asked: Answer("her model", {"a": 1.0}, reads_words=True))
        return asyncio.run(mind.ask_her_mind(Asked(KIND, ("a", "b"), asks_her_sources=False))).chosen

    assert reads() is None, "an answer cannot say it of itself"
    assert reads(reads_words=True) is None
    assert reads() is None


def test_a_facultys_conditional_model_reading_preserves_its_provenance(alone):
    @answers("a faculty with two sources", kinds=(KIND,), rests_on=("instrument",))
    def measured(asked):
        sources = frozenset({HER_MODEL}) if asked.key == "instrument unavailable" else frozenset()
        return Answer("a faculty with two sources", {"a": 1.0}, frozenset({"b"}), rests_on=sources)

    used_instrument = asyncio.run(mind.ask_her_mind(Asked(KIND, ("a", "b"), asks_her_sources=False)))
    assert used_instrument.chosen == "a"
    fallback = asyncio.run(mind.ask_her_mind(Asked(
        KIND, ("a", "b"), key="instrument unavailable", asks_her_sources=False,
    )))
    assert fallback.chosen is None and set(fallback.standing) == {"a", "b"}
    assert fallback.answers[0].rests_on == {"instrument", HER_MODEL}


# ── in her code ─────────────────────────────────────────────────────────────

#: Each place her model's reading of words has a part in a decision, and how what comes of it is found out. There is none.
#: Which label on a window sets something was the last, and bd99b2ddf took her model out of it.
READS_WORDS: dict[str, str] = {}


def _marks(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for mark in node.decorator_list:
                if isinstance(mark, ast.Call) and getattr(mark.func, "id", getattr(mark.func, "attr", "")) == "answers":
                    yield node, {one.arg: ast.unparse(one.value) for one in mark.keywords}


def test_each_place_its_reading_of_words_is_weighed_is_named_here_with_how_it_is_found_out():
    found = {f"{path.relative_to(ROOT)}::{node.name}" for path in sorted((ROOT / "core").rglob("*.py"))
             if "answers(" in path.read_text(encoding="utf-8")
             for node, said in _marks(path) if said.get("reads_words", "False") != "False"}
    assert found == set(READS_WORDS) and all(READS_WORDS.values())


def test_invoking_a_skill_never_asks_her_model_to_select_or_fill_it():
    path = ROOT / "core/cognition/invoking_herself.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    asks = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and "ask_her_model" in ast.unparse(node.func)]
    assert not asks
    assert not any("HER_MODEL" in said.get("rests_on", "") for _node, said in _marks(path))


@pytest.mark.parametrize("module", [
    "core/cognition/what_fits.py", "core/understanding/steps_of_a_promise.py", "core/self_modification/where_a_fault_lies.py",
    "core/self_modification/what_a_refusal_rests_on.py", "core/self_modification/what_gets_past_a_check.py",
    "core/agency/bettering_herself.py",
])
def test_what_says_what_is_next_or_where_a_fault_lies_reaches_for_no_model(module):
    tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
    used = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    used |= {one.name for node in ast.walk(tree) if isinstance(node, ast.Import) for one in node.names}
    assert not [name for name in used if name.startswith(("core.brain.llm", "core.brain.inference_gate", "core.rebuilding.her_model",
                                                          "core.understanding.her_model_between_turns", "core.brain.her_unprompted_turn"))]
