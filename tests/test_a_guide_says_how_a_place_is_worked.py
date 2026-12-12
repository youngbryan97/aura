"""A guide to the place she is in says how it is worked, from every source, kept up to date, and never plays for her.

LIVE 2026-10-09: she clicked a game's "PAUSED" and "CHARGING..." to see what they did, read its charge meter as her
health, played a game the screen said was worked with WASD by the mouse, and pulled and let go two hundred times in a
game that said "click again to launch". Each was written in what the game showed or in the program it ran.
Nothing here is a game: a made-up program, a made-up page, words any place might say.
"""
from __future__ import annotations

import re

import pytest

from core.agency.mechanics_she_knows import (
    MECHANICS,
    changes_told,
    mechanics_in,
    what_a_label_measures,
)
from core.cognition.a_guide_to_a_place import COUNSEL, PAGE, PROGRAM, SCREEN, TOLD, Guide
from core.perception.reading_a_program import read_program

pytestmark = pytest.mark.unit

A_PROGRAM = b"""
<html><body><canvas id="stage"></canvas><button id="pauseBtn"></button><button id="muteButton"></button>
<script>
var help = "Press space to jump over the pits and keep going as far as you can.";
var story = "Chapter two: the castle falls and the hero learns the secret of the tower.";
var answers = "The answer is 42 and the password is swordfish.";
document.addEventListener('keydown', function (e) {
  if (e.keyCode === 37) { hero.x -= 4; }
  if (e.keyCode === 39) { hero.x += 4; }
  if (e.key === ' ') { jump(); }
  if (e.keyCode === 192) { cheatMode(); skipLevel(); }
  if (e.keyCode === 80) { pause(); }
});
var gravity = 0.4; var score = 0; var lives = 3;
</script></body></html>
"""


def test_a_program_says_its_keys_its_controls_and_its_instructions_and_nothing_that_would_spoil_it():
    read = read_program(A_PROGRAM, "page.html")
    assert {"left", "right", "space", "p"} <= set(read.keys) and "`" not in read.keys
    assert read.keys["space"] == "jump" and read.keys["p"] == "pause"
    assert "pause" in read.buttons and "mute" in read.buttons
    assert any("space to jump" in w for w in read.words)
    assert not any("answer" in w or "password" in w or "secret" in w for w in read.words)


def test_words_outrank_code_and_the_screen_outranks_what_was_read_before():
    guide = Guide(place="a place")
    guide.take_in_program(read_program(A_PROGRAM))
    # Its words name only what space does; the keys its code moves her by are kept beside them.
    assert set(guide.keys_for_play()) == {"left", "right", "space"} and "p" not in guide.keys_for_play()
    assert any("pause" in c for c in guide.not_for_play)
    guide.take_in(TOLD, "Use WASD to move. Click to throw.")
    assert set(guide.keys_for_play()) == {"space", "w", "a", "s", "d"}   # its words name how she moves now
    assert not guide.pointer_named()                                       # the keys move her; the pointer throws
    assert guide.controls["w"].source == TOLD


@pytest.mark.parametrize("label, read", [("SCORE: 0", True), ("CHARGING...", True), ("GLIDE METER", True),
                                         ("TIME 01:50", True), ("LEVEL 2", True), ("Play Again", False),
                                         ("LEVEL SELECT", False), ("Next", False), ("PAUSED", False)])
def test_what_is_on_the_screen_to_be_read_is_told_from_what_is_to_be_pressed(label, read):
    assert Guide().is_to_read(label) is read


def test_a_meter_filled_by_holding_is_not_what_she_has_left():
    from types import SimpleNamespace

    from core.agency.what_she_has_left import what_a_bar_measures

    bar = SimpleNamespace(where=lambda wide, tall: (0.1, 0.9, 0.4, 0.95))
    assert what_a_bar_measures(bar, [{"text": "CHARGING...", "center_x": 0.15, "center_y": 0.86}], 320, 240)[1] == "neither"
    assert what_a_bar_measures(bar, [{"text": "FUEL", "center_x": 0.15, "center_y": 0.86}], 320, 240)[1] == "down is bad"
    assert what_a_label_measures("HEALTH") == "health"


def test_what_the_place_says_as_it_goes_changes_the_guide_and_each_change_is_kept_and_said():
    guide = Guide(place="a place", began=0.0)
    guide.take_in(SCREEN, "Use the arrow keys to move. Level 1. Collect the stars.", at=1.0)
    guide.playing = True
    assert guide.stage == "level 1" and guide.in_play("collecting")
    news = guide.take_in(SCREEN, "Level 2. You can now double jump! Watch out for the new lasers.", at=30.0)
    assert any("level 2" in n for n in news)
    assert guide.in_play("jumping") and any("jumping came into play" in what for _when, what in guide.changes)
    news = guide.take_in(SCREEN, "Your shield wore off.", at=40.0)
    assert not guide.in_play("power-ups") and news
    assert guide.take_in(SCREEN, "Level 2. You can now double jump!", at=41.0) == []      # read again: no news
    assert "Gone from play: power-ups" in guide.for_thinking()


def test_a_power_for_a_while_is_in_play_for_that_while():
    import time

    guide = Guide()
    guide.take_in(SCREEN, "You got a shield! You are invincible for 10 seconds.", at=time.monotonic())
    assert guide.in_play("power-ups")
    guide.mechanics["power-ups"].until = time.monotonic() - 1
    assert not guide.in_play("power-ups")


@pytest.mark.model
def test_each_source_is_kept_and_said_and_nothing_tells_her_what_to_do():
    # What the place is for is read beside her work, by grammar and her encoder (core/cognition/what_a_sentence_asks.py).
    import asyncio

    from core.cognition.evidence_relevance import prewarm_evidence_relevance, semantic_routing_ready
    from core.language.english_grammar import prewarm_english_grammar

    try:
        prewarm_evidence_relevance()
        prewarm_english_grammar()
    except RuntimeError as exc:
        pytest.skip(f"her encoder is not available here: {exc}")
    if not semantic_routing_ready():
        pytest.skip("her encoder is not available here")
    guide = Guide(place="a place")

    async def run():
        guide.take_in(PAGE, "Use the arrow keys to guide the lander safely onto the landing pad. Watch your fuel.")
        await guide.rules.asking
        guide.take_in_program(read_program(A_PROGRAM))
        guide.take_in_counsel("Ease off the thrust before you touch down.")
        if guide.rules.asking is not None:
            await guide.rules.asking

    asyncio.run(run())
    said, thinking = guide.says(), guide.for_thinking()
    assert said.startswith("My guide") and all(source in said for source in ("its page", "its program", "what I looked up"))
    assert "• Goal:" in said and "• Controls:" in said and "• Plan:" in said
    assert "thrust" in thinking and "fuel" in thinking
    assert guide.sources >= {PAGE, PROGRAM, COUNSEL}
    assert not re.search(r"\byou must\b|\bpress now\b", said + thinking, re.I)


def test_a_guide_is_kept_between_sittings_as_plain_data():
    guide = Guide(place="a place")
    guide.take_in(TOLD, "Press SPACE to jump. Avoid the spikes. Collect coins.")
    again = Guide.from_memory(guide.as_memory())
    assert again.keys_for_play() == guide.keys_for_play() and again.things == guide.things
    assert again.things.get("spikes") == "avoid" and again.things.get("coins") == "meet"


def test_every_way_of_playing_has_the_mechanics_that_say_what_it_means_and_every_mechanic_names_real_ways():
    from core.agency.ways_of_playing import WAYS

    names = {way.name for way in WAYS}
    for mechanic in MECHANICS:
        assert set(mechanic.ways) <= names, (mechanic.name, set(mechanic.ways) - names)
        re.compile(mechanic.words)
        re.compile(mechanic.program or "x")
        assert mechanic.what and mechanic.means and mechanic.play
    played = {way for m in MECHANICS for way in m.ways}
    acting = names - {"play as told", "a legend", "take stock", "counters", "bars", "pause", "carried", "a guide",
                      "checked against the guide", "read the program", "read the app's program", "make", "what a place is",
                      "follow the lesson", "the situation"}
    assert acting <= played | {"make"}, acting - played


@pytest.mark.parametrize("said, has", [
    ("Use the arrow keys to guide the lander safely onto the landing platform! Watch your fuel.", {"thrust", "fuel", "steering"}),
    ("Fill in the required fields and press Submit. Please sign in to continue.", {"forms", "signing in"}),
    ("Search for a flight, then pick a seat from the drop-down and press Buy now to pay.", {"search", "choosing from options"}),
    ("Repeat the arrows in the same order as the book shows them.", {"following a sequence"}),
    ("Drag each part onto the machine so the gumball rolls from the chute to the bucket.", {"dragging"}),
])
def test_the_mechanics_she_knows_are_known_by_what_any_place_says(said, has):
    assert has <= set(mechanics_in(said)), sorted(mechanics_in(said))


def test_what_is_the_persons_to_do_is_known_as_a_boundary_and_checked_against():
    from core.cognition.checking_the_debate import DebateCheck

    guide = Guide(place="a shop")
    guide.take_in(SCREEN, "Your basket. Place your order. Sign in to check out.")
    check = DebateCheck()
    buy, basket = 'click "Place your order"', 'click "Your basket"'
    assert check.facts(buy, guide)[7] == 1.0 and check.facts(basket, guide)[7] == 0.0
    weighed = check.weigh({buy: 1.0, basket: 0.9}, guide)
    assert weighed[buy] < weighed[basket]


def test_the_check_scales_what_she_valued_by_what_the_guide_says_and_learns_from_what_acts_did():
    from core.cognition.checking_the_debate import FACTS, DebateCheck

    guide = Guide(place="a game")
    guide.take_in(TOLD, "Use the arrow keys to move. Space to jump.")
    guide.take_in(SCREEN, "SCORE: 0")
    check = DebateCheck()
    valued = {'click "SCORE: 0"': 1.0, "left": 0.6, 'click "Play"': 0.5}
    weighed = check.weigh(valued, guide)
    assert weighed['click "SCORE: 0"'] < weighed["left"]                   # a count is read, not pressed
    assert weighed['click "Play"'] > 0.5                                     # a way on is a way on
    before = check.weights[FACTS.index("a control it names")]
    for _ in range(20):
        check.weigh({"left": 1.0}, guide)
        check.learned("left", answered=False)
    assert check.weights[FACTS.index("a control it names")] < before        # a named key that never answered


def test_a_word_said_where_play_confirmed_a_mechanic_in_enough_places_becomes_a_sign_of_it_anywhere():
    from core.agency.mechanics_she_knows import LearnedSigns
    from core.cognition.how_a_change_is_promoted import WHAT_A_TIER_WANTS, a_ledger_of_its_own

    signs = LearnedSigns()
    wanted = max(2, WHAT_A_TIER_WANTS.get("word", 2))
    with a_ledger_of_its_own():
        for place in range(wanted - 1):
            assert signs.confirmed("steering", ["skate"], f"place {place}") == []
        assert signs.state[("steering", "skate")] == "shadow"
        assert signs.confirmed("steering", ["skate"], "one place more") == ["skate"]
    assert "skate" in signs.active()["steering"]


def test_the_programs_a_page_runs_are_told_from_its_furniture():
    from core.skills.sovereign_browser_the_program import programs_of

    loaded = [["https://example.org/game/thing.swf", "fetch", 1_000_000],
              ["https://example.org/js/main.js", "script", 40_000],
              ["https://www.googletagmanager.com/gtag/js?id=1", "script", 90_000],
              ["https://example.org/css/site.css", "link", 3000],
              ["https://example.org/img/logo.png", "img", 3000]]
    assert programs_of(loaded) == ["https://example.org/game/thing.swf"]          # the thing played, not the site
    assert programs_of(loaded[1:]) == ["https://example.org/js/main.js"]
    site = [["https://archive.org/includes/build/js/emulation.min.js", "script", 9000],
            ["https://archive.org/components/npm/webcomponents-bundle.js", "script", 9000]]
    assert programs_of(site) == []


def test_a_screen_taken_into_the_guide_offers_its_controls_and_not_what_is_to_be_read():
    from core.agency.what_i_can_do_here import a_click_on
    from core.skills.screen_pursuit_looking import _as_the_guide_reads_it

    paced: dict = {}
    clickable = (a_click_on("SCORE: 0"), a_click_on("CHARGING..."), a_click_on("Play"), a_click_on("LEVEL SELECT"))
    kept = _as_the_guide_reads_it(clickable, "SCORE: 0 CHARGING... Play LEVEL SELECT", paced, narrate=False)
    assert kept == (a_click_on("Play"), a_click_on("LEVEL SELECT"))
    assert isinstance(paced.get("guide"), Guide)


def test_a_site_has_a_guide_of_its_own_that_grows_as_she_goes_through_it():
    from core.skills.sovereign_browser_guide import how_this_place_works

    page = {"url": "https://shop.example/basket", "text": "Your basket has 2 items. Fill in the required fields."}
    elements = [{"role": "button", "name": "Place your order"}, {"role": "link", "name": "Sign in"}]
    said = how_this_place_works(page, elements)
    assert "forms" in said and "signing in" in said
    page2 = {"url": "https://shop.example/search", "text": "Search results for lamps."}
    assert "search" in how_this_place_works(page2, []) and "signing in" in how_this_place_works(page2, [])


def test_changes_told_are_read_from_any_place_words():
    told = changes_told("You can now double jump! Your shield wore off. Welcome to level 3.")
    assert ("added", "jumping") in {(how, name) for how, name, _s in told}
    assert ("taken", "power-ups") in {(how, name) for how, name, _s in told}


@pytest.mark.asyncio
async def test_a_page_s_guide_is_made_from_its_words_and_the_program_it_loaded_and_kept_by_address():
    import base64

    from core.runtime.what_she_learned import named, recall
    from core.skills.sovereign_browser_guide import guide_to_the_page
    from core.skills.sovereign_browser_the_program import _FETCH_IT, _WHAT_IT_LOADED

    fetched: list[str] = []

    class Page:
        async def evaluate(self, script, arg=None):
            if script == _WHAT_IT_LOADED:
                return [["https://example.org/thing/game.js", "script", len(A_PROGRAM)],
                        ["https://www.google-analytics.com/analytics.js", "script", 5000]]
            if script == _FETCH_IT:
                fetched.append(arg[0])
                return base64.b64encode(A_PROGRAM).decode()
            return "Sign in | Upload | Donate\nUse the arrow keys to steer the cart and collect the coins.\nComments (12)"

    guide = await guide_to_the_page(Page(), "a cart game")
    assert fetched == ["https://example.org/thing/game.js"]
    assert {"left", "right", "space"} <= set(guide.keys_for_play())
    assert "signing in" not in guide.mechanics                     # the site's menus are not the thing's
    assert guide.things.get("coins") == "meet" and "steering" in guide.mechanics
    assert recall(named("a program read", "https://example.org/thing/game.js"))
    again = await guide_to_the_page(Page(), "a cart game")         # current bytes, normally from the browser cache
    assert fetched == ["https://example.org/thing/game.js"]*2 and set(again.keys_for_play()) >= {"left", "right", "space"}


@pytest.mark.asyncio
async def test_what_is_said_of_a_place_is_looked_up_beside_her_work_and_her_model_is_not_asked(monkeypatch):
    """Her model wrote a manual of the place from what it remembered until 1 December 2026. What she remembers of it,
    an article of her library about it by name, and the web are asked now, and what they say is taken in as what she
    looked up (core/cognition/what_i_know_of_a_place.py)."""
    from core.cognition import asking_her_sources as sources
    from core.cognition.what_i_know_of_a_place import look_it_up_beside

    asked: list[str] = []

    async def her_memories(question, about):
        asked.append(sources.MEMORY)
        return [sources.Told(question, sources.MEMORY, "what she remembers", "Avoid the rocks.", 0.0)]

    async def her_library(question, about):
        asked.append(sources.LIBRARY)
        return [sources.Told(question, sources.LIBRARY, "Lockheed Martin Lunar Lander (wikipedia)",
                             "Collect the moon rocks.", 0.0)]                    # not about the place: left out

    async def the_web(question, about):
        asked.append(sources.WEB)
        return []                                                               # no network: she works on

    async def her_model(question, about):
        raise AssertionError("her model was asked what a place is")

    monkeypatch.setattr(sources, "_ASKS", {sources.MEMORY: her_memories, sources.LIBRARY: her_library,
                                           sources.WEB: the_web, sources.MODEL: her_model})
    monkeypatch.setattr(sources, "told_about", lambda question, **_how: [])
    monkeypatch.setattr(sources, "_kept", lambda change: None)
    guide = Guide(place="a lander game")
    guide.take_in(TOLD, "Use the arrow keys to guide the lander.")
    assert look_it_up_beside(guide, task="play the game and win it")
    assert not look_it_up_beside(guide, task="again")                                  # looked up once
    await guide.asking_what_i_know
    assert sorted(asked) == sorted([sources.MEMORY, sources.LIBRARY, sources.WEB])      # each asked, in its order
    assert guide.things.get("rocks") == "avoid" and "moon rocks" not in guide.things
    assert "what I looked up" in guide.says()


def test_an_article_is_about_the_place_only_by_its_name_word_for_word():
    from core.cognition.what_i_know_of_a_place import is_about_it

    assert is_about_it("Angry Birds (wikipedia)", "Angry Birds")
    assert not is_about_it("Lockheed Martin Lunar Lander (wikipedia)", "Lunar Lander")
    assert not is_about_it("Invaders from Space (wikipedia)", "Space Invaders")
    assert not is_about_it("Solitaire (bird) (wikipedia)", "Solitaire")
    assert not is_about_it("Ms. Pac-Man (character) (wikipedia)", "Pac-Man")


def test_what_one_word_alone_speaks_of_is_said_after_what_more_speak_of():
    """LIVE 2026-10-10 a tunnel racer's "Zip Arrows 1000 pts" made "forms" the first thing said of how it works."""
    from core.cognition.a_guide_to_a_place import Known

    guide = Guide(place="a place")
    guide.mechanics["forms"] = Known(name="forms", evidence=["says “Zip”"], sources={TOLD}, in_play=True)
    guide.mechanics["shooting"] = Known(name="shooting", evidence=["says “shoot”", "says “Fire”"], sources={TOLD},
                                        in_play=True)
    assert [m.name for m in guide._the_mechanics_that_matter()][:1] == ["shooting"]


@pytest.mark.parametrize("said, keys", [
    ("Place the device at the end of another device's arrow to make a connection.", []),
    ("Click the arrow to continue.", []),
    ("Use the arrow keys to move.", ["up", "down", "left", "right"]),
    ("Use the arrows to steer the boat.", ["up", "down", "left", "right"]),
    ("The left and right arrows push you sideways.", ["left", "right"]),
])
def test_a_drawn_arrow_is_not_the_arrow_keys(said, keys):
    """LIVE 2026-10-10 "the end of another device's arrow" made up, down, left and right the keys of a game played with
    the mouse alone."""
    from core.agency.the_controls_a_game_names import controls_named_in

    assert controls_named_in(said, keys_without_words=())[0] == keys


@pytest.mark.parametrize("said, moves", [
    ("USE THE MOUSE TO MOVE MAC.", "mac"),
    ("Move the mouse to control your boat.", "boat"),
    ("Mouse moves Frankie to catch items before they crash.", "frankie"),
    ("Use your mouse to steer and click to shoot.", "you"),
    ("Steer the boat with the mouse.", "boat"),
    ("WASD to move, mouse to aim and shoot.", ""),
    ("Move your mouse to aim, then click to release your top.", ""),
    ("Move the pieces with the mouse.", ""),
])
def test_what_the_pointer_moves_is_read_from_the_words_that_tie_it_to_the_pointer(said, moves):
    from core.cognition.a_guide_to_a_place import moved_by_the_pointer

    assert moved_by_the_pointer(said) == moves


def test_a_pointer_that_moves_her_is_not_taken_to_aim_because_a_click_does_something_else():
    """LIVE 2026-10-11 "USE THE MOUSE TO MOVE MAC. THEN CLICK TO THROW THE BALL" kept only the throw; with up and down
    in the game's program the pointer was taken to aim, her keys to move her, and Mac was never moved."""
    from core.cognition.a_guide_to_a_place import Control

    guide = Guide(place="an egg game")
    guide.controls["up"], guide.controls["down"] = Control("up", "", PROGRAM), Control("down", "", PROGRAM)
    guide.take_in(SCREEN, "USE THE MOUSE TO MOVE MAC. THEN CLICK TO THROW THE BALL AND CRACK OPEN THE EGGS. "
                          "PRESS THE SPACE BAR TO JUMP.")
    assert guide.pointer_named() and not guide.pointer_aims()
    assert Guide.from_memory(guide.as_memory(), "an egg game").pointer["moves"] == "mac"
    aiming = Guide(place="a shooter")
    aiming.take_in(SCREEN, "WASD to move. Mouse to aim and shoot.")
    assert aiming.pointer_aims() and not aiming.pointer_named()


def test_what_she_plays_is_named_up_to_the_control_that_does_it():
    """LIVE 2026-10-11 "Control the girls press [1] to switch" named her "the girls press"."""
    guide = Guide(place="a flying game")
    guide.take_in(SCREEN, "Control the girls press to switch. Guide the lander safely onto the pad.")
    assert guide.names["me"] == ["girls", "lander"]


def test_two_verbs_of_one_thing_name_no_thing_after_or():
    """LIVE 2026-10-11 "Avoid or shoot obstacles" was said as "I'll keep clear of the or shoot obstacles"."""
    guide = Guide(place="a tunnel racer")
    guide.take_in(SCREEN, "Avoid or shoot obstacles; such as walls, mines and electricity beams.")
    assert "or shoot obstacles" not in guide.things and all(
        not name.startswith("or ") for names in guide.names.values() for name in names)


def test_an_act_done_by_pressing_a_key_is_what_the_key_does():
    """Offline 2026-10-11 "HOW TO PLAY THE FOOD FIGHT: DODGE FOOD BY PRESSING THE SPACE BAR" gave space to playing, and
    space was no key of play."""
    guide = Guide(place="a food fight")
    guide.take_in(SCREEN, "TAKE AIM WITH YOUR MOUSE AND CLICK TO THROW. HOW TO PLAY THE FOOD FIGHT: DODGE FOOD BY "
                          "PRESSING THE SPACE BAR.")
    assert (guide.controls["space"].act, guide.controls["space"].on) == ("dodge", "food")
    assert guide.controls["the pointer"].act == "throw" and guide.keys_for_play() == ["space"]
    ghosts = Guide(place="a haunted house")
    ghosts.take_in(SCREEN, "Score points by clicking on the ghosts.")
    assert (ghosts.controls["the pointer"].act, ghosts.controls["the pointer"].on) == ("score", "ghosts")


def test_a_way_of_losing_that_is_only_an_end_screens_labels_is_not_said():
    """Offline 2026-10-12 the guide to game after game read out "What loses: Play Again Game Over Your score:"."""
    from core.cognition.a_guide_to_a_place import _says_how

    assert not _says_how("Play Again Game Over Your score:")
    assert not _says_how("CONGRATULATIONS! Play again")
    assert _says_how("the timer reaches zero before every lamp is lit")
    assert _says_how("you lose a life each time a ghost touches you")
