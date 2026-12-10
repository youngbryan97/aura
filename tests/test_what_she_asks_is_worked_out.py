"""What she asks her sources is worked out by the system from what is in front of her, each question with what it is for
(core/making/inquiry.py), and a picture is painted from what it shows of itself (core/making/pictures.py its_own).

Bryan, 30 November 2026, of a search for a fox game that was the whole request pasted in: "not breaking the request down into
parts. asking for bits of code. reasking at moments where she gets stuck ... this needs to be actually system engineered ... and
they absolutely shouldnt be authorities".
"""
from __future__ import annotations

import pytest

from core.language.english_grammar import prewarm_english_grammar
from core.making.design import Design, Picture, Rule
from core.making.inquiry import (
    INTENTS,
    Question,
    by_intent,
    of_a_break,
    of_a_request,
    of_a_rule,
    of_its_calls,
    searched_as,
)
from core.making.pictures import its_own


@pytest.fixture(scope="module", autouse=True)
def _grammar():
    prewarm_english_grammar()


def test_a_request_is_broken_into_what_is_asked_of_the_thing_and_never_pasted_whole():
    asked = "Could you make me a game where a fox runs through a forest, collecting acorns and jumping over logs?"
    got = [q.asked for q in of_a_request(asked)]
    assert asked not in got and all(q.startswith("how to ") and q.endswith("in a JavaScript game") for q in got), got
    said = " ".join(got)
    assert "fox run through a forest" in said and "collect acorns" in said and "jump over logs" in said, got


def test_what_a_person_says_of_themselves_is_why_they_ask_and_is_not_built():
    got = of_a_request("I keep losing track of which plants I have watered. Could you build me an app that reminds me?")
    assert got and not any("losing track" in q.asked or "watered" in q.asked for q in got), [q.asked for q in got]


def test_a_rule_is_asked_as_how_its_doing_is_built_and_where_it_is_done_well():
    jump = of_a_rule("The fox jumps over fallen logs when Space is pressed", kind="game")
    assert jump[0].intent == "how to build it" and jump[0].asked.startswith("how to make a fox jump over fallen logs")
    assert jump[1].intent == "examples" and jump[1].sources == ("web",)
    sort = of_a_rule("The list is sorted by name", kind="app")
    assert sort[0].asked == "how to sort a list by name in a JavaScript app", sort[0].asked
    taking = of_a_rule("Collecting an acorn adds 10 points", kind="game")
    assert "when collecting an acorn" in taking[0].asked, taking[0].asked


def test_a_break_is_read_from_the_engines_own_words_and_her_model_is_asked_only_what_it_is():
    got = of_a_break("TypeError: s.logs.forEachh is not a function; at update", function="update")
    assert [q.intent for q in got] == ["what broke", "what broke", "how a call is used"]
    assert "is not a function" in got[0].search and got[0].sources == ("web", "library", "her model")
    assert got[1].sources == ("her model",) and "in update" in got[1].asked
    assert "s.logs.forEachh" in got[2].asked and "her model" not in got[2].sources
    assert of_a_break("expected 3 apples, got 2") == [], "a failed expectation is no break, and nothing is asked of it as one"


def test_the_calls_asked_about_are_the_languages_and_never_its_own():
    code = "update(s, e) { const n = Math.min(s.a, 3); s.list.push(n); this.draw(s); g.fillRect(0, 0, 1, 1); s.items = s.items.filter(x => x.ok).sort(by); }"
    got = [q.asked for q in of_its_calls(code, ours=["by"])]
    assert any("Math.min" in q for q in got) and not any("this.draw" in q or "g.fillRect" in q for q in got), got
    assert len(got) <= 3


def test_questions_are_told_in_the_order_of_their_intent_and_each_once():
    qs = [Question("examples", "b", "b"), Question("what broke", "a", "a"), Question("examples", "b", "b"), Question("how to build it", "c", "c")]
    assert [q.asked for q in by_intent(qs)] == ["a", "c", "b"]
    assert set(q.intent for q in qs) <= set(INTENTS)


def test_what_is_searched_is_short_and_says_what_it_is_written_in():
    got = searched_as("how to make a fox jump over fallen logs when space is pressed in a game seen from the side", "JavaScript")
    assert len(got.split()) <= 13 and got.endswith("JavaScript")


@pytest.mark.parametrize(("kind", "how", "pieces", "genre"), [
    ("app", {"used": "keeping things and what is so of each"}, ["records"], "app for keeping things and what is so of each"),
    ("app", {"used": "something else"}, ["engine"], ""),
    ("game", {"played": "onward along land, seen from the side"}, ["world"], "game played onward along land, seen from the side"),
    ("game", {"played": "with pieces on a board of squares, in turns"}, ["game"], "game played with pieces on a board of squares, in turns"),
], ids=["records", "engine", "side", "board"])
def test_what_is_asked_of_her_sources_names_the_kind_of_program_as_its_kit_has_it(tmp_path, kind, how, pieces, genre):
    from core.making import maker
    from core.understanding.workbench import Work

    async def ask(*_a, **_k):
        raise AssertionError("nothing is asked of her model")

    made = maker._Maker("a cycling log", ask=ask, write=ask, work=Work("w", "a cycling log"), folder=tmp_path, browser=None)
    made.design = Design(name="Log", kind=kind, about="rides", rules=[Rule(says="rides")], pieces=pieces, course={"kinds": []}, **how,
                         pictures=[Picture(name="icon", kind="icon", shows="a wheel")])
    assert made._genre() == genre
    if genre:
        asked = of_a_rule("Adding a ride shows it in the list", kind=kind, genre=made._genre())[0].asked
        assert asked.endswith(f"in a JavaScript {genre}") and "side-scrolling" not in asked, asked


def _harbour() -> Design:
    return Design(name="Keeper", kind="game", about="A keeper guides boats home.", rules=[Rule(says="the beam lights the boats")],
                  pictures=[Picture(name="icon", kind="icon", shows="a lighthouse"),
                            Picture(name="harbour", kind="backdrop", shows="A safe harbour with a wooden dock, calm water, and a few moored boats. It is illuminated by warm lights."),
                            Picture(name="beam", kind="thing", shows="A cone of bright yellow light, emanating from the lighthouse. It is semi-transparent."),
                            Picture(name="puddle", kind="thing", shows="A small, blue puddle. It is slightly transparent. When the boat crosses it, it splashes."),
                            Picture(name="boat", kind="thing", shows="A small sailboat with a blue sail."),
                            Picture(name="lighthouse", kind="thing", shows="A tall, white lighthouse.")])


def test_a_picture_is_painted_from_what_it_shows_of_itself_and_not_of_the_others():
    design = _harbour()
    by_name = {p.name: p for p in design.pictures}
    assert its_own(by_name["harbour"], design) == "A safe harbour with a wooden dock, calm water. It is illuminated by warm lights."
    assert its_own(by_name["beam"], design) == "A cone of bright yellow light. It is semi-transparent."
    assert its_own(by_name["puddle"], design) == "A small, blue puddle. It is slightly transparent."
    assert its_own(by_name["boat"], design) == "A small sailboat with a blue sail.", "what names no other thing is as it was"
