"""A game of figures and things is read from what was asked and held at once until what happens settles it, and her model
fills in none of it (core/making/what_a_game_is_made_of.py).

Bryan, 1 December 2026: her model reads words and gives words, and does not fill in what something is given. And 3 December:
"Why explode? Why not have it represent all the states it symbolically represents simultaneously? ... As reality moves
forward, the impossible ones die". Her encoder and her entailment reader are stood in for here, so that what is held is what
is tested; how well they read is measured on requests written apart from them. 4 December 2026, on 16 written before the
reader of who is played and the large parse were built in, and run once: who is played 16 of 16; how the player moves 15 of
16 within the family its design chose, 12 of 16 without it; things 28 of 30 found, 27 of 30 read right.
"""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

from core.language.english_grammar import prewarm_english_grammar
from core.making import maker
from core.making import what_a_game_is_made_of as made_of
from core.making.design import Design, Picture, Rule
from core.making.kits import CATCHING, KITS, ONWARD
from core.understanding.workbench import Work
from tests.test_making_programs import _in_a_browser

_FOX = "Could you make me a game where a fox runs through an autumn forest, collecting acorns and jumping over fallen logs?"


@pytest.fixture(scope="module", autouse=True)
def _grammar():
    prewarm_english_grammar()


@pytest.fixture
def stand_ins(monkeypatch):
    """Her encoder and her entailment reader, stood in for: the encoder favours the choice named in ``favour`` for each set
    of choices, and the entailment reader bears out a sentence where the words beside each other in ``follows`` are in it."""
    from core.cognition import what_a_sentence_asks
    from core.epistemics import what_her_record_refutes

    favour: dict[str, str] = {}
    follows: list[tuple[str, str]] = []

    def nearness_to(texts, choices):
        names = list(choices)
        row = [0.9 if name in favour.values() else 0.5 for name in names]
        return np.array([row for _t in texts[:-1]] + [[0.5] * len(names)] if texts[-1] == made_of._NOTHING_OF_THEM else [row for _t in texts])

    def how_far_each_follows(premise, hypotheses):
        return [0.9 if any(a in h.lower() and b in h.lower() for a, b in follows) else -0.5 for h in hypotheses]

    monkeypatch.setattr(what_a_sentence_asks, "nearness_to", nearness_to)
    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", how_far_each_follows)
    return favour, follows


def test_what_was_asked_is_read_for_who_is_played_how_it_goes_and_what_it_meets():
    reading = made_of.read(_FOX)
    assert reading is not None and reading.player == "fox" and reading.going == "runs through an autumn forest"
    met = {t.picture: t.on_the_way for t in reading.things}
    assert met == {"forest": True, "acorn": False, "log": False}, "the forest is reached by its going, and may be where it happens"
    assert [t.doing for t in reading.things if t.picture != "forest"] == ["collecting something", "jumping over something"], \
        "what is met is read by what is done with it, named as something"


def test_who_is_played_is_read_by_entailment_and_what_is_said_of_their_name_is_theirs(stand_ins):
    _favour, follows = stand_ins
    follows += [("kid", "controls")]
    reading = made_of.read("A game where a kid on a skateboard rolls through a city jumping over cones and collecting stickers")
    assert reading.player == "kid", "who is played is the thing the player is read to control, whoever the parse says does what"
    assert {"cone", "sticker"} <= {t.picture for t in reading.things}, "what is done on the kid's skateboard is done by the kid"
    follows[:] = []
    assert made_of.read("A game where you move a paddle left and right to catch falling eggs").going.endswith("left and right"), \
        "how it goes keeps what the parser hung on what is moved, where it is no doing"


def test_every_way_is_held_at_once_and_the_engines_rules_kill_what_cannot_be(stand_ins):
    favour, follows = stand_ins
    favour.update(moves="runs onward")
    follows += [("fox", "controls"), ("forest", "takes place"), ("acorns", "collects"), ("logs", "avoid")]
    reading = made_of.read(_FOX)
    ways = made_of.held(reading, ONWARD)
    assert ways.could_be("moves") == {"runs onward"}, "the family its design was put on the kit for binds how the player moves"
    log = next(i for i, t in enumerate(reading.things) if t.picture == "log")
    assert ways.why_not_these({"moves": "runs onward", "jumps": "no", f"is{log}": "a thing", f"role{log}": "landing"}), \
        "landing on what harms needs a jump"
    game, way = made_of.course_of(reading, ways)
    assert game.player.picture == "fox" and game.player.moves == "runs onward" and game.player.jump > 0
    assert {t.picture: (t.harms, t.worth > 0) for t in game.things} == {"acorn": (False, True), "log": (True, False)}
    assert "forest" not in {t.picture for t in game.things} and game.world.length > 0, "where it happens is no thing in it"


def test_a_game_naming_many_things_is_held_exactly_in_little_and_a_game_is_built(stand_ins):
    """LIVE 5 December 2026 a request naming seven things split into blocks that took 23 GB. Each thing is held apart around
    how the player moves and whether it jumps, so every way is weighed exactly, in weights that grow as the things are added."""
    favour, follows = stand_ins
    follows += [("fox", "controls"), ("forest", "takes place"), ("acorns", "collects"), ("logs", "avoid")]
    favour.update(moves="runs onward")
    things = [made_of.AThing(name=f"thing{i}", picture=f"thing{i}", doing="collecting something" if i % 2 else "avoiding something",
                             moving="falls from the sky") for i in range(7)]
    many = made_of.Reading(asked=_FOX, player="fox", going="runs through the forest", doings=["collecting", "jumping"], things=things)
    ways = made_of.held(many)
    each = len(made_of.ROLES) * (len(made_of.MOTIONS) + 2)
    assert ways.exact() and ways.off_by_at_most() == 0
    assert ways.written() <= len(made_of.MOVES) * 2 * (1 + 7 * 2 * each), "seven things are held in a few thousand weights"
    game, _way = made_of.course_of(many, ways)
    assert game is not None and len(game.things) >= 1, "the likeliest way builds a game"


def test_a_way_that_could_not_be_begun_dies_and_the_next_likeliest_is_built(stand_ins):
    favour, follows = stand_ins
    follows += [("fox", "controls"), ("forest", "takes place"), ("acorns", "collects"), ("logs", "avoid")]
    reading = made_of.read(_FOX)
    ways = made_of.held(reading)
    first, way = made_of.course_of(reading, ways)
    made_of.ruled_out(ways, way, "the world engine could not begin it")
    second, again = made_of.course_of(reading, ways)
    assert again != way and ways.why_not_these(way) == ["the world engine could not begin it"]


def test_a_game_of_figures_and_things_is_built_from_what_was_asked_and_her_model_fills_in_none_of_it(tmp_path, stand_ins):
    favour, follows = stand_ins
    favour.update(moves="left and right")
    follows += [("stars", "collects"), ("rocks", "avoid")]

    async def ask(prompt, schema, n, **_how):
        raise AssertionError(f"her model is asked to fill in {schema.__name__}")

    design = Design(name="Star Catch", kind="game", about="Catch the falling stars.", played=CATCHING, rules=[Rule(says="stars are caught")],
                    pictures=[Picture(name="icon", kind="icon", shows="a star")])

    async def run(browser):
        made = maker._Maker("Make a game where I catch falling stars in a basket and dodge the rocks", ask=ask, write=None,
                            work=Work("w", "stars"), folder=tmp_path, browser=browser)
        return made, await made._on_a_kit(design, KITS[CATCHING])

    made, got = _in_a_browser(run)
    assert got.pieces == ["world"] and got.course["player"]["moves"] in {"left and right", "follows the pointer"}
    things = {t["picture"]: t for t in got.course["things"]}
    assert things["star"]["comes"] == "from above" and not things["star"]["harms"] and things["rock"]["harms"]
    assert got.course["player"]["picture"] in {"basket", "player"}, "played by whoever asks: what they catch with, or no one named, never what they catch"
    assert any("Read from what was asked" in row.get("words", "") for row in made.work.seen()["happened"])


def test_what_does_not_read_as_figures_and_things_is_made_as_before(tmp_path, stand_ins):
    async def ask(prompt, schema, n, **_how):
        raise AssertionError("her model is asked to fill in a game")

    made = maker._Maker("A spreadsheet of my bills.", ask=ask, write=None, work=Work("w", "x"), folder=tmp_path, browser=object())
    design = Design(name="Bills", kind="game", about="x", played=ONWARD)
    assert asyncio.run(made._on_the_world(design, KITS[ONWARD])) is design


def test_a_game_on_a_board_is_read_by_entailment_and_her_model_fills_in_none_of_it(stand_ins):
    _favour, follows = stand_ins
    follows += [("opponent", "plays"), ("5", "in a row"), ("animals", "show")]
    got, bears = made_of.board_course_of("a five in a row game on a grid against a rival")
    assert got.game == "line" and got.line == 5 and not got.drop and got.faces == [], "counters show their side, and no face"
    follows[:] = [("matching pairs", "turns over"), ("farm animals", "show")]
    got, bears = made_of.board_course_of("A memory game where you flip cards to find matching pairs of farm animals")
    assert got.game == "pairs" and got.faces == ["animal"] and max(bears, key=bears.get) == "pairs"


def test_a_doing_said_after_where_it_happens_is_read_as_a_doing():
    """LIVE 7 December 2026 "runs through a garden collecting strawberries" was parsed by spaCy as "a garden collecting
    strawberries", and the game was made with nothing to collect. Stanza's parse, read as spaCy labels it, reads it right."""
    from core.language.universal_dependencies import parse

    if not parse("Open it."):
        pytest.skip("no parse by Universal Dependencies here")
    reading = made_of.read("Make me a game where a little hedgehog runs through a garden collecting strawberries and dodging the slugs.")
    assert reading is not None and reading.player == "hedgehog"
    assert {"strawberries", "slugs"} <= {t.name.lower() for t in reading.things}
    assert made_of.read("A game where you move a paddle left and right to catch falling eggs").going.endswith("left and right")
