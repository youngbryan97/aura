"""What rules an option out is known, what came of a decision is counted once, and one task is not another of its sort.

Nothing any faculty says brings back what is ruled out. So a guess that rules something out is a guess nothing can
answer. Each of these was pointed out in a review of her code by ChatGPT that Bryan passed on (29 November 2026), and
checked in the code before it was changed.
"""
from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.agency import holding_her_place as place
from core.agency import in_the_middle_of_something as middle
from core.agency.what_she_does_next import CameOf
from core.cognition import a_decision_asked_of_her_mind as mind
from core.cognition import how_she_goes_about_it as planning
from core.cognition import invoking_herself as invoking
from core.cognition.a_decision_asked_of_her_mind import Answer, Asked, Heard
from core.cognition.invoking_herself import Concern

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
MIND = "core/cognition/a_decision_asked_of_her_mind.py"
PLAYING = "core/agency/playing_pieces_by_kind.py"
#: Each function that can rule an option out, and how what it says is known. One that is added here says how.
KNOWN = {
    (MIND, "_one"): "it passes on what a faculty said, and adds nothing",
    ("core/agency/bettering_herself.py", "_told_what_came_of_it"): "it reads back what was said, to tell how it came out",
    ("core/making/which_kind.py", "_as_named"): "the request names the kind as what it asks to be made",
    (PLAYING, "_the_window"): "the window shows how the game ended",
    (PLAYING, "_the_offers"): "the game offers a move, so it has not ended",
}


def _rules_out(text: str) -> set[str]:
    """The functions in ``text``, each the innermost there is, that make an Answer that can rule something out."""
    tree = ast.parse(text)
    names = {"Answer"} | {alias.asname for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                          for alias in node.names if alias.name == "Answer" and alias.asname}
    found: set[str] = set()

    def look(node: ast.AST, inside: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inside = node.name
        if isinstance(node, ast.Call):
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            # A faculty, what it favours, and then what it rules out. What is unpacked can hold any of them.
            if called in names and (len(node.args) > 2 or any(isinstance(one, ast.Starred) for one in node.args)
                                    or any(keyword.arg in {"rules_out", None} for keyword in node.keywords)):
                found.add(inside)
        for child in ast.iter_child_nodes(node):
            look(child, inside)

    look(tree, "")
    return found


def test_each_place_that_rules_something_out_is_one_that_knows_it():
    found = {(str(path.relative_to(ROOT)), name) for top in ("core", "interface", "skills", "executors", "llm", "security")
             for path in sorted((ROOT / top).rglob("*.py"))
             for text in [path.read_text(encoding="utf-8")] if "Answer" in text and "a_decision_asked_of_her_mind" in text
             or str(path.relative_to(ROOT)) == MIND for name in _rules_out(text)}
    assert found == set(KNOWN), "a place that rules an option out says here how it is known"


@pytest.mark.parametrize(("call", "ruled"), [
    ("Answer('it', {'a': -1.0}, because='slow before')", False),
    ("Answer('it', {'a': -1.0})", False),
    ("Answer('it', rules_out=frozenset({'a'}))", True),
    ("Answer('it', {}, frozenset({'a'}))", True),
    ("Said('it', {}, frozenset({'a'}))", True),
    ("mind.Answer('it', rules_out=out)", True),
    ("Answer('it', **more)", True),
    ("Answer(*said)", True),
])
def test_a_place_that_rules_something_out_is_found_however_it_is_written(call, ruled):
    text = ("from core.cognition.a_decision_asked_of_her_mind import Answer as Said\n"
            f"def register():\n    def it(asked):\n        return {call}\n    return it\n")
    assert _rules_out(text) == ({"it"} if ruled else set())


# ── counted once ────────────────────────────────────────────────────────────


@pytest.fixture
def kept(monkeypatch):
    """Her record of decisions, read and written by the function that keeps it, with the file it is kept in stood in for."""
    import core.runtime.what_she_learned as learned

    held: dict = {}
    grounded: list = []
    keeps = SimpleNamespace(held=held, grounded=grounded, written=True)

    def remember(name, what):
        if keeps.written:
            held.clear()
            held.update(json.loads(json.dumps(what)))
        return keeps.written

    monkeypatch.setattr(learned, "recall", lambda name: json.loads(json.dumps(held)))
    monkeypatch.setattr(learned, "remember", remember)
    monkeypatch.setattr(mind, "_told_to_her_grounding", lambda asked, option, good: grounded.append((option, good)))
    return keeps


def _heard(**how) -> Heard:
    return Heard(Asked(kind="a test", options=("a", "b"), key="here", **how), [Answer("one", {"a": 1.0}), Answer("other", {"b": -1.0})], "a", "")


def test_what_came_of_a_decision_is_counted_once_however_often_it_is_told(kept, monkeypatch):
    published = []
    monkeypatch.setattr(mind, "_publish", lambda _topic, outcome, _reason: published.append(outcome))
    heard = _heard()
    for good in (True, True, False):
        mind.came_of_it(heard, "a", good)
    assert kept.held["a test"]["faculties"] == {"one": [1, 1]} and kept.held["a test"]["situations"]["here"] == {"a": [1, 1]}
    assert kept.grounded == [("a", True)], "nothing else is told it twice"
    # After a restart it is the same decision by its id, and nothing more.
    mind.came_of_it(_heard(id=heard.asked.id), "a", True)
    assert kept.held["a test"]["faculties"] == {"one": [1, 1]}
    assert [outcome["good"] for outcome in published] == [True]


def test_another_decision_and_another_option_of_the_same_one_are_counted(kept):
    heard = _heard()
    mind.came_of_it(heard, "a", True)
    mind.came_of_it(heard, "b", False)
    mind.came_of_it(_heard(), "a", True)
    assert kept.held["a test"]["faculties"] == {"one": [2, 2], "other": [1, 1]}


def test_an_outcome_only_updates_predictions_for_the_observed_option(kept):
    asked = Asked(kind="a test", options=("a", "b"), key="here", one_right=True)
    heard = Heard(asked, [Answer("other option", {"b": 1.0}), Answer("exclusion", rules_out=frozenset({"b"})),
                          Answer("observed option", {"a": 1.0})], "a", "")
    mind.came_of_it(heard, "a", True)
    mind.came_of_it(heard, "b", False)
    assert kept.held["a test"]["faculties"] == {"observed option": [1, 1], "other option": [0, 1]}


def test_only_a_bound_adjudication_grades_alternatives(kept):
    asked = Asked(kind="a test", options=("a", "b"), key="here", one_right=True)
    heard = Heard(asked, [Answer("other option", {"b": 1.0})], "a", "")
    elsewhere = mind.DecisionAdjudication("other decision", "a", "test oracle", "answer proof")
    with pytest.raises(ValueError, match="exact decision"):
        mind.came_of_it(heard, "a", True, adjudication=elsewhere)
    assert kept.held == {}

    proof = mind.DecisionAdjudication(asked.id, "a", "test oracle", "answer proof")
    mind.came_of_it(heard, "a", True, adjudication=proof)
    mind.came_of_it(heard, "a", True, adjudication=proof)
    assert kept.held["a test"]["faculties"] == {"other option": [0, 1]}
    assert kept.held["a test"]["adjudications"][asked.id] == {
        "option": "a", "source": "test oracle", "receipt": "answer proof",
    }


def test_what_was_not_kept_is_told_to_nothing_else_and_can_be_told_again(kept, monkeypatch):
    published = []
    monkeypatch.setattr(mind, "_publish", lambda _topic, outcome, _reason: published.append(outcome))
    heard = _heard()
    kept.written = False
    mind.came_of_it(heard, "a", True)
    assert kept.held == {} and kept.grounded == [] and published == []
    kept.written = True
    mind.came_of_it(heard, "a", True)
    assert kept.held["a test"]["faculties"] == {"one": [1, 1]} and kept.grounded == [("a", True)]
    assert [outcome["good"] for outcome in published] == [True]


@pytest.mark.asyncio
async def test_outcome_committed_off_loop_is_published_on_the_callers_loop(kept, monkeypatch):
    delivered = asyncio.Event()
    caller_loop = asyncio.get_running_loop()
    observed = []

    def receive(_topic, payload, _reason):
        observed.append((asyncio.get_running_loop(), payload["good"], bool(kept.held)))
        delivered.set()

    monkeypatch.setattr(mind, "_publish", receive)
    with pytest.raises(TypeError, match="boolean"):
        mind.came_of_it(_heard(), "a", "true")
    mind.came_of_it(_heard(), "a", True)
    await asyncio.wait_for(delivered.wait(), timeout=1.0)
    assert observed == [(caller_loop, True, True)]


def test_what_follows_a_change_is_done_with_nothing_held_and_never_undoes_it(kept, monkeypatch):
    from core.runtime.atomic_writer import a_file_lock_is_in_use

    held_then = []

    def fails(asked, option, good):
        held_then.append(a_file_lock_is_in_use())
        raise RuntimeError("it is not running")

    monkeypatch.setattr(mind, "_told_to_her_grounding", fails)
    mind.came_of_it(_heard(), "a", True)
    assert held_then == [False], "another change can be made while it runs"
    assert kept.held["a test"]["faculties"] == {"one": [1, 1]}


def test_turning_to_a_way_and_what_came_of_a_pause_are_each_counted_once(kept, monkeypatch):
    noted, learned_of = [], []
    monkeypatch.setattr(invoking, "_note_came", lambda task, way, good: noted.append((task, way, good)))
    monkeypatch.setattr(middle, "_learned", lambda chosen, came, cost_s: learned_of.append(came.got))
    turned = invoking.Invoked(Concern("x", "a surprise", "a task"), "a", None, 1.0, _heard())
    paused = middle.Paused("a task", middle.TURN_TO, "a", invoked=turned, chosen=object())
    for got in (1.0, 0.0, 1.0):
        asyncio.run(middle.came_of_it(paused, CameOf(got=got)))
    invoking.came_of(turned, False)
    assert noted == [("a task", "a", True)] and learned_of == [1.0]
    assert kept.held["a test"]["faculties"] == {"one": [1, 1]}


def test_what_was_told_is_remembered_up_to_a_limit(kept, monkeypatch):
    monkeypatch.setattr(mind, "TOLD", 3)
    for _ in range(5):
        mind.came_of_it(_heard(), "a", True)
    assert len(kept.held["a test"]["told"]) == 3 and kept.held["a test"]["faculties"] == {"one": [5, 5]}


def test_an_objective_tells_of_the_decision_that_chose_it_and_not_of_another(kept):
    from core.agency import bettering_herself as better

    chosen = Heard(Asked(kind=better.WHICH, options=("act:a", "act:b")), [Answer("one", {"act:a": 1.0})], "act:a", "")
    project = SimpleNamespace(measured={"key": "act:a", "heard": better._heard_as_kept(chosen)})
    for _ in range(3):
        better._told_what_came_of_it(project, True)
    assert kept.held[better.WHICH]["faculties"] == {"one": [1, 1]}
    assert kept.held[better.WHICH]["told"] == [f"{chosen.asked.id}|act:a"]


# ── one of its sort ─────────────────────────────────────────────────────────


@pytest.fixture
def fresh(tmp_path):
    planning.reset_for_test()
    middle.reset_for_test()
    place.reset_for_test(tmp_path / "set_aside.json")
    yield
    planning.reset_for_test()
    middle.reset_for_test()
    place.reset_for_test()


def test_her_plan_of_one_project_is_not_her_plan_of_another(fresh, monkeypatch):
    async def used(_concern):
        return "done"

    async def considered(concern, _offered):
        way = invoking.AWay("a way", "for it", used)
        asked = mind.Asked(invoking.KIND, (way.name,))
        return way, mind.Heard(asked, [], way.name, "")

    monkeypatch.setattr(planning, "considered", considered)
    monkeypatch.setattr(planning, "_publish", lambda plan: None)
    for which in ("the bridge", "the clock"):
        asyncio.run(planning.think_over(Concern(which, "how it stands", "a project", instance=which)))
    assert [planning.plan_of("a project", which).after for which in ("the bridge", "the clock")] == ["the bridge", "the clock"]
    assert planning.plan_of("a project") is None
    asyncio.run(middle.ended("a project", None, instance="the bridge"))
    assert planning.plan_of("a project", "the bridge") is None and planning.plan_of("a project", "the clock").after == "the clock"


def test_what_she_learns_is_of_the_sort_and_not_of_the_one():
    def key(instance):
        return invoking._asked_of(Concern("x", "a surprise", "a project", instance=instance), []).key

    assert key("the bridge") == key("the clock") == "a project|a surprise"


def test_two_of_a_sort_put_down_are_each_come_back_to_by_their_own_way_and_across_a_restart(fresh, tmp_path):
    took_up = []

    def way(name):
        async def take_up(where):
            took_up.append((name, where.instance, where.next))
            return CameOf(got=1.0)
        return take_up

    for which in ("the bridge", "the clock"):
        place.set_aside_for_later(place.HerPlace("a project", next=f"go on with {which}", instance=which))
        place.ways_of_taking_up("a project", way(which), instance=which)
    offered = place.put_down_for_later()
    assert [option.id for option in offered] == ["come_back:a project:the bridge", "come_back:a project:the clock"]
    asyncio.run(offered[1].does())
    assert took_up == [("the clock", "the clock", "go on with the clock")]
    assert [option.id for option in place.put_down_for_later()] == ["come_back:a project:the bridge"]

    # After a restart nothing is bound to the one that is left, and the way for its sort takes up that one and no other.
    place.reset_for_test(tmp_path / "set_aside.json")
    assert place.put_down_for_later() == []
    place.ways_of_taking_up("a project", way("its sort"))
    asyncio.run(place.put_down_for_later()[0].does())
    assert took_up[-1] == ("its sort", "the bridge", "go on with the bridge") and place.put_down_for_later() == []


def test_a_place_kept_before_there_were_instances_is_still_hers(fresh, tmp_path):
    (tmp_path / "set_aside.json").write_text('{"later": [{"task": "a game", "next": "move", "since": 1.0, "later": true}]}', encoding="utf-8")
    place.reset_for_test(tmp_path / "set_aside.json")
    place.ways_of_taking_up("a game", lambda where: None)
    assert [option.id for option in place.put_down_for_later()] == ["come_back:a game"]
    assert place.taken_up_again("a game").next == "move"
