"""She sees things as what they are, and knows what such things usually mean: a zombie is probably trouble, a coin is
probably worth getting, a bat is probably swung; and she wonders at what looks unlike its kind.

Her eyes and her model are stood in for here; what is tested is what she makes of what they say. Nothing here is any
one game.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from core.cognition.a_guide_to_a_place import THE_GUIDE, TOLD, Guide

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _kept_apart(tmp_path, monkeypatch):
    import core.runtime.what_she_learned as learned

    monkeypatch.setattr(learned, "_KEPT_IN", tmp_path)


def _thing(number, kind, x, y, w=20.0, h=20.0, moved=True):
    def box():
        return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    return SimpleNamespace(number=number, born=0., seen=0., kind=kind, x=x, y=y, w=w, h=h, moved=moved, vx=0.0, vy=0.0, box=box)


def _moves(things, colours):
    return SimpleNamespace(things={t.number: t for t in things}, kinds=[SimpleNamespace(colour=c) for c in colours],
                           shape=(200, 300), scale=1.0, share=lambda x, y: (x / 300, y / 200))


def test_what_her_eyes_say_is_read_plainly_and_nothing_odd_is_nothing():
    from core.perception.what_things_look_like import sighting_from

    seen = sighting_from('Sure: {"is": "A Zombie", "odd": "No"}')
    assert seen is not None and seen.what == "zombie" and seen.odd == ""
    assert sighting_from('{"is": "unclear", "odd": ""}') is None
    assert sighting_from('{"is": "orange", "odd": "it has a face and eyes"}').odd == "has a face and eyes"


def test_her_eyes_are_asked_of_each_kind_once_hers_first_and_never_of_a_speck_or_the_backdrop():
    from core.perception.what_things_look_like import LookingAtThings

    asked: list[str] = []

    async def see(prompt, image):
        asked.append(image)
        return {1: '{"is": "red car"}', 2: '{"is": "zombie", "odd": "it is green and glowing"}'}[len(asked)] \
            if len(asked) <= 2 else '{"is": "unclear"}'

    async def play():
        looking = LookingAtThings(see=see)
        moves = _moves([_thing(5, 0, 50, 50), _thing(6, 1, 150, 80, w=30, h=30), _thing(7, 2, 10, 10, w=2, h=2),
                        _thing(8, 3, 150, 100, w=290, h=190, moved=False)], [(200, 30, 30), (60, 180, 70),
                                                                            (0, 0, 0), (40, 40, 40)])
        picture = np.zeros((200, 300, 3), dtype=np.uint8)
        assert not looking.look(picture, moves, 0.0, mine=5)          # play has only begun
        for thing in moves.things.values():
            thing.seen = 4.
        assert looking.look(picture, moves, 4.0, mine=5)
        await looking._asking
        assert not looking.look(picture, moves, 5.0, mine=5)          # not again so soon, and nothing new to ask of
        return looking

    looking = asyncio.run(play())
    assert [k for k, _s in looking.newly()] == [0, 1]                 # hers first, then the other; no speck, no backdrop
    assert looking.by_kind[0].what == "red car" and looking.by_kind[1].odd == "is green and glowing"
    assert len(asked) == 2


def _her_readings(monkeypatch, read):
    """Her own readings of how things bear (core/cognition/what_things_are.py read_by_meaning), stood in for: her
    encoder and her library are not loaded here."""
    import core.cognition.what_things_are as things
    from core.cognition.what_things_are import READ, WhatAThingIs

    def reading(names):
        return [WhatAThingIs(name=n, bears=read.get(n, ("unsure", ""))[0], usually=read.get(n, ("", ""))[1],
                             thought=read.get(n, ("", ""))[1].split(". ")[0], source=READ) for n in names]

    monkeypatch.setattr(things, "read_by_meaning", reading)


ZOMBIE = "A zombie is a mythological undead corporeal revenant created through the reanimation of a corpse."


def test_how_a_kind_of_thing_bears_is_read_by_her_and_her_model_is_asked_last_and_decides_nothing(monkeypatch):
    """Her model said how each thing bears until 1 December 2026, and that set her stance toward it. Her own readings
    say it now; her model is asked, last, only what a thing her readings left unsure usually is, and is kept as what she
    thinks."""
    from core.cognition.what_things_are import MODEL_SAID, READ, WhatThingsAre, first_guess
    from core.cognition.what_things_are import what_things_are as her_store
    from core.runtime.what_she_learned import named, recall

    assert first_guess("spikes").bears == "danger"
    _her_readings(monkeypatch, {"zombie": ("danger", ZOMBIE)})
    asked: list[str] = []

    async def ask(prompt, schema, most):
        asked.append(prompt)
        return schema(things=[{"name": "baseball bat", "usually": "A bat swung to hit a ball."}])

    async def asking():
        store = her_store()
        assert store.ask_about(["zombie", "baseball bat"], ask)
        assert not store.ask_about(["zombie"], ask)                   # already being read
        await store.asker
        return store

    store = asyncio.run(asking())
    assert store.of("a green zombie").bears == "danger" and store.known["zombie"].source == READ
    bat = store.of("old baseball bat")                                # known by its last words too
    assert bat.bears == "unsure" and bat.source == MODEL_SAID and bat.thought == "I think a bat swung to hit a ball."
    assert len(asked) == 1 and "baseball bat" in asked[0] and "zombie" not in asked[0]
    # Kept for every place; and how a thing bears, as her model said it before 1 December 2026, is left.
    held = recall(named("what holds everywhere", "what things are"))
    held["things"]["coin"] = {"usually": "money", "bears": "to get", "thought": "Probably worth getting.", "looks": "",
                              "source": "her model"}
    again = WhatThingsAre()
    again.take_in(held)
    assert again.of("zombie").bears == "danger"
    assert again.of("coin").bears == "unsure" and again.of("coin").thought == "I think probably worth getting."


def test_what_meeting_things_by_a_name_did_in_every_place_outranks_how_the_name_was_read():
    from core.agency.what_meeting_things_does import SETTLED_ENOUGH
    from core.cognition.what_things_are import MET, READ, WhatAThingIs, WhatThingsAre

    store = WhatThingsAre()
    store.known["coin"] = WhatAThingIs(name="coin", bears="to get", source=READ)
    store.met("coin", touched=-1.0, touches=1)
    assert store.of("coin").source == READ                            # too few meetings to say
    store.met("coin", touched=-2.0, touches=SETTLED_ENOUGH - 1)
    assert store.of("gold coin").bears == "danger" and store.of("coin").source == MET
    store.met("star", touched=3.0, touches=3, passes=1)
    assert store.of("star").bears == "to get"
    store.met("robot", passed=-3.0, passes=3)                         # let by, it cost: worth meeting
    assert store.of("robot").bears == "to get"
    again = WhatThingsAre()
    again.take_in(store.as_memory())
    assert again.of("coin").source == MET and again.of("coin").bears == "danger"


@pytest.mark.model
def test_how_a_thing_bears_is_named_only_where_its_name_and_its_library_opening_agree(tmp_path):
    """Read by her encoder beside her library's opening, from where the article names its thing (a picture's caption
    before it is passed over). How it did on her own library is MEASURED in core/cognition/what_things_are.py
    (BEARS_MEASURED): her library is not opened by a test."""
    from core.cognition.evidence_relevance import prewarm_evidence_relevance
    from core.cognition.what_things_are import read_by_meaning
    from core.knowledge.local_corpus import LocalCorpusStore

    try:
        prewarm_evidence_relevance()
    except RuntimeError as exc:
        pytest.skip(f"her encoder is not available here: {exc}")
    library = LocalCorpusStore(tmp_path / "library.db")
    library.add_documents([
        ("Coin", "thumb|A coin from 1900]] A coin is a small object, usually round and flat, used primarily as a medium "
                 "of exchange or legal tender. They are standardized in weight.", "encyclopedia"),
        ("Bomb", "A bomb is an explosive weapon that uses the release of energy to cause destruction and injury.",
         "encyclopedia"),
        ("Sofa", "A sofa is a piece of furniture for seating two or more people in the form of a bench.", "encyclopedia"),
        ("Glimmer", "Glimmer may refer to: a band, a film, a town.", "encyclopedia"),
    ])
    read = {one.name: one for one in read_by_meaning(["coin", "bomb", "sofa", "glimmer", "wibblewob"], library=library)}
    assert read["coin"].usually.startswith("A coin is a small object") and read["coin"].bears == "to get"
    assert read["bomb"].bears == "danger"
    # Its opening is furniture, which is scenery; where its name alone is read otherwise, the two do not agree, and it is
    # left unsure rather than either.
    assert read["sofa"].usually.startswith("A sofa is") and read["sofa"].bears in ("scenery", "unsure")
    # No article, or only a page of what a name may mean: nothing to agree with, so unsure.
    assert read["glimmer"].bears == read["wibblewob"].bears == "unsure" and not read["glimmer"].usually


def test_the_names_a_place_gives_say_who_she_plays_what_to_flee_and_whom_to_save():
    guide = Guide(place="Buddy's Big Adventure")
    guide.take_in(TOLD, ["LEVEL 1 Park the red car.", "Escape the zombies!", "Rescue the princess before dawn."])
    assert guide.names["me"] == ["red car", "buddy"]                  # what the words say she drives, then the title's
    assert guide.names["avoid"] == ["zombies"] and guide.names["friend"] == ["princess"]


def test_the_place_s_characters_are_who_she_sees():
    guide = Guide(place="a place")
    filled = guide.seen.take_in_cast([{"name": "Cow", "what": "a big-hearted cow, Chicken's sister",
                                                  "looks": "a purple cow", "side": "with you"},
                                                 {"name": "Red Guy", "what": "a red devil who schemes against them",
                                                  "looks": "a red man with no trousers", "side": "against you"}])
    assert filled
    assert guide.seen.saw(3, "cow in a tutu") == "Cow"
    assert guide.seen.as_seen(3) == "Cow"
    assert "Who's who, from what I know: Cow" in guide.for_thinking()


def test_what_she_sees_a_thing_as_names_it_sets_what_she_does_about_it_and_what_looks_odd_she_wonders_at(monkeypatch):
    from core.agency.naming_what_she_sees import SeeingInPlay, describe, seen_in_play
    from core.agency.what_meeting_things_does import AVOID, MEET, WhatMeetingDoes
    from core.perception.what_things_look_like import Sighting

    _her_readings(monkeypatch, {"zombie": ("danger", ZOMBIE), "coin": ("to get", "A coin is a small round piece of money.")})

    async def ask(prompt, schema, most):
        if "things" in schema.model_fields:
            return schema(things=[])
        return schema(maybe="maybe it has been made into one of them")

    class Eyes:
        def __init__(self):
            self.given = [(1, Sighting("zombie", "it wears a crown")), (2, Sighting("coin"))]

        def look(self, *args, **kwargs):
            return True

        def newly(self):
            given, self.given = self.given, []
            return given

    guide = Guide(place="a place")
    token = THE_GUIDE.set(guide)
    try:
        said: list[str] = []
        meeting = WhatMeetingDoes()
        run = SimpleNamespace(seeing=SeeingInPlay(looking=Eyes()))
        hers = SimpleNamespace(number=5, kind=0)
        moves = _moves([_thing(5, 0, 50, 50), _thing(6, 1, 150, 80), _thing(7, 2, 200, 120)],
                       [(200, 30, 30), (60, 180, 70), (240, 210, 50)])
        picture = np.zeros((200, 300, 3), dtype=np.uint8)

        async def play():
            for step in range(4):
                seen_in_play(run, moves, hers, meeting, picture, 10.0 + step * 7, lambda line, once: said.append(line),
                             ask=ask)
                await asyncio.sleep(0.05)                               # what things are is read off the loop

        asyncio.run(play())
        assert meeting.supposed == {1: AVOID, 2: MEET}
        assert meeting.stance(1) == AVOID                              # until meeting one says otherwise
        assert said and said[0].startswith("That looks like a zombie. A zombie is a mythological undead")
        assert describe(moves, 1) == "green zombie" and describe(moves, 2) == "yellow coin"
        wondered = [n.said for n in guide.notes.notes.values() if n.kind == "wondered"]
        assert any("wears a crown" in w and "made into one of them" in w for w in wondered)
        assert "What I see here: zombie (danger: A zombie is a mythological" in guide.for_thinking()
    finally:
        THE_GUIDE.reset(token)


def test_what_meeting_a_thing_shows_outranks_what_she_supposed_of_it():
    from core.agency.what_meeting_things_does import AVOID, MEET, WhatMeetingDoes

    meeting = WhatMeetingDoes()
    meeting.supposed[4] = AVOID
    assert meeting.stance(4) == AVOID
    kept = meeting.evidence[4]
    kept.touch_sum, kept.touches_settled, kept.touched = 2.0, 2, 2       # met twice, and it paid both times
    assert meeting.stance(4) == MEET


def test_what_goes_where_the_mouse_goes_is_her_pointer_where_her_eyes_see_a_cursor_and_herself_otherwise():
    """LIVE 2026-10-10 a game's own cursor followed the mouse and she said "That's me: the white thing"."""
    from core.agency.naming_what_she_sees import i_go_where_the_mouse_goes

    guide = Guide(place="a place")
    token = THE_GUIDE.set(guide)
    try:
        moves = _moves([_thing(5, 0, 150, 100), _thing(6, 1, 40, 40)], [(240, 240, 240), (240, 140, 30)])
        guide.seen.saw(0, "white arrow cursor")
        assert i_go_where_the_mouse_goes(moves, 0, moves.things[5]).startswith(
            "The white arrow cursor at the middle is my pointer")
        guide.seen.saw(1, "orange with a face")
        assert i_go_where_the_mouse_goes(moves, 1, moves.things[6]).startswith("That's me: the orange with a face")
    finally:
        THE_GUIDE.reset(token)


def test_a_busy_model_is_asked_again_after_a_wait_rather_than_left_unasked(monkeypatch):
    """LIVE 2026-10-10 her model was busy with her thinking at each move, and what things are came back empty."""
    import core.cognition.what_things_are as things

    monkeypatch.setattr(things, "WAITS_S", (0.0, 0.0))
    tries: list[int] = []

    async def ask(prompt, schema, most):
        tries.append(1)
        if len(tries) < 3:
            raise RuntimeError("an empty answer")
        return "answered"

    assert asyncio.run(things.asked_patiently(ask, "?", None, 10, matters=0)) == "answered" and len(tries) == 3


def test_a_name_that_says_what_anything_is_and_an_odd_look_that_is_only_how_it_is_drawn_are_not_kept():
    """LIVE 2026-10-10 her eyes called things "object" and "character", and said a bare "yes" or "cartoonish" for odd."""
    from core.perception.what_things_look_like import sighting_from

    assert sighting_from('{"is": "object", "odd": ""}') is None
    assert sighting_from('{"is": "emoji", "odd": "yes"}').odd == ""
    assert sighting_from('{"is": "barrel", "odd": "a cartoonish, stylized object in a game setting"}').odd == ""
    assert sighting_from('{"is": "apple", "odd": "has a cartoon face with wide eyes"}').odd.startswith("has a cartoon face")


def test_who_she_is_is_said_once_play_has_held_it_and_not_for_a_cursor():
    """LIVE 2026-10-10 play's guess went back and forth, and each change was said."""
    from core.agency.naming_what_she_sees import HERS_HELD_S, SeeingInPlay, _read_the_place

    guide = Guide(place="a place")
    said: list[str] = []
    calls: list[int] = []
    import core.cognition.what_this_place_is as place

    original = place.played_shows_hers
    place.played_shows_hers = lambda g, kind: calls.append(kind) or f"I'm the {kind}."
    try:
        seeing = SeeingInPlay()
        for at, kind in ((0.0, 1), (3.0, 2), (5.0, 1), (5.0 + HERS_HELD_S, 1), (30.0, 2), (30.0 + HERS_HELD_S, 2)):
            _read_the_place(guide, seeing, SimpleNamespace(number=9, kind=kind, follows_pointer=False), at, None,
                            lambda line, once: said.append(line))
        assert said == ["I'm the 1."]                                   # once held, and once a game
        guide.seen.saw(4, "cursor")
        seeing = SeeingInPlay()
        for at in (0.0, HERS_HELD_S + 1):
            _read_the_place(guide, seeing, SimpleNamespace(number=9, kind=4, follows_pointer=True), at, None,
                            lambda line, once: said.append(line))
        assert said == ["I'm the 1."]                                   # a cursor is not who she is
    finally:
        place.played_shows_hers = original


def test_what_things_are_worth_is_said_a_few_times_a_game_paced_and_never_both_ways_of_one_name():
    """LIVE 2026-10-10 sixteen such lines in a minute, and "the red things cost me" then "are worth getting to"."""
    from core.agency.naming_what_she_sees import (
        MOST_STANCES_SAID,
        STANCE_EVERY_S,
        SeeingInPlay,
        a_stance_said,
    )
    from core.agency.what_meeting_things_does import AVOID, MEET

    moves = _moves([_thing(1, 0, 10, 10), _thing(2, 1, 50, 50), _thing(3, 2, 90, 90)] +
                   [_thing(10 + k, 3 + k, 20 * k, 30) for k in range(8)],
                   [(210, 40, 40), (210, 40, 40), (60, 180, 70), (240, 210, 50), (50, 110, 230), (60, 210, 230),
                    (150, 60, 200), (240, 110, 200), (140, 90, 45), (240, 140, 30), (240, 240, 240)])
    run = SimpleNamespace(seeing=SeeingInPlay())
    assert a_stance_said(run, moves, 0, AVOID, 0.0) == "The red things cost me. Keeping clear of them."
    assert a_stance_said(run, moves, 2, MEET, 1.0) == ""                      # too soon after the last
    assert a_stance_said(run, moves, 1, MEET, STANCE_EVERY_S + 1) == ""       # red things were said to cost her
    said = [a_stance_said(run, moves, kind, MEET, 100.0 * kind) for kind in range(2, 11)]
    assert len([line for line in said if line]) == MOST_STANCES_SAID - 1



def test_what_she_was_told_to_keep_clear_of_is_not_said_to_have_cost_her():
    """LIVE 2026-10-10 "The traps cost me" a second into a game's first screen, of traps nothing had touched."""
    from core.agency.naming_what_she_sees import SeeingInPlay, a_stance_said
    from core.agency.what_meeting_things_does import AVOID

    moves = _moves([_thing(1, 0, 10, 10)], [(210, 40, 40)])
    run = SimpleNamespace(seeing=SeeingInPlay())
    assert a_stance_said(run, moves, 0, AVOID, 0.0, met=False) == "I'll keep clear of the red things."


def test_a_thing_her_eyes_know_by_name_is_called_by_it():
    from core.agency.naming_what_she_sees import describe
    from core.perception.what_things_look_like import sighting_from

    seen = sighting_from('{"is": "hedgehog", "unusual": false, "how": "", "who": "Amy Rose"}')
    assert seen.what == "hedgehog" and seen.who == "Amy Rose"
    assert sighting_from('{"is": "car", "who": "car"}').who == ""
    guide = Guide(place="a place")
    token = THE_GUIDE.set(guide)
    try:
        moves = _moves([_thing(5, 0, 50, 50)], [(140, 90, 45)])
        guide.seen.saw(0, seen.what, seen.odd, seen.who)
        assert describe(moves, 0) == "Amy Rose"
    finally:
        THE_GUIDE.reset(token)


def test_her_own_kind_is_looked_at_where_she_is_not_at_the_biggest_thing_like_her():
    from core.perception.what_things_look_like import LookingAtThings

    looking = LookingAtThings()
    moves = _moves([_thing(5, 0, 50, 50, w=8, h=10), _thing(6, 0, 150, 80, w=40, h=30)], [(240, 240, 240)])
    chosen = looking._to_look_at(moves, 5, set())
    assert chosen and chosen[0].box == moves.things[5].box()


def test_her_instance_is_looked_at_even_if_another_of_its_kind_was_asked_first(monkeypatch):
    from core.perception.what_things_look_like import LookingAtThings

    looking = LookingAtThings()
    monkeypatch.setattr('core.perception.what_things_look_like.AT_ONCE', 1)
    moves = _moves([_thing(5, 0, 50, 50, w=8, h=10), _thing(6, 0, 150, 80, w=40, h=30)], [(240, 240, 240)])
    first = looking._to_look_at(moves, None, set())
    looking.asked_instances |= {query.key for query in first}
    assert first[0].box == moves.things[6].box()
    again = looking._to_look_at(moves, 5, set())
    assert again and again[0].box == moves.things[5].box()
    looking.asked_instances |= {query.key for query in again}
    assert looking._to_look_at(moves, 5, set()) == []                 # and only once


def test_two_kinds_of_one_colour_are_not_said_both_ways():
    """Offline 2026-10-10 "I'll keep clear of the cyan things", then "The cyan bars are worth getting to"."""
    from types import SimpleNamespace

    from core.agency.naming_what_she_sees import SeeingInPlay, _the_colour_in

    assert _the_colour_in("small cyan bars") == "cyan" and _the_colour_in("the hero") == ""
    seeing = SeeingInPlay()
    seeing.stances_said["cyan thing"] = "avoid"
    from core.agency import naming_what_she_sees as naming

    run = SimpleNamespace(seeing=seeing)
    moves = SimpleNamespace(things={})
    original = naming.named_for_its_part
    naming.named_for_its_part = lambda *_a, **_k: "cyan bar"
    try:
        assert naming.a_stance_said(run, moves, 3, "meet", 100.0) == ""
        assert naming.a_stance_said(run, moves, 3, "avoid", 100.0) != ""
    finally:
        naming.named_for_its_part = original


def test_a_name_her_eyes_give_is_taken_only_where_the_place_says_it():
    """LIVE 2026-10-11 her eyes called things on a game's title "Big Shot Checkers", the game's own name, and "Littlest
    Pet Shop", which nothing there says."""
    guide = Guide(place="Foster's Home for Imaginary Friends: Big Shot Checkers")
    guide.take_in(TOLD, ["Your Big Shot can swap places with any of your pieces next to it.", "Bloo is on your side."])
    assert guide.has_said("Big Shot") and guide.has_said("Bloo")
    assert not guide.has_said("Big Shot Checkers") and not guide.has_said("Littlest Pet Shop")
    assert not guide.has_said("")


def test_a_name_that_says_only_a_shape_is_not_remarked_on():
    """Offline 2026-10-12 "That looks like a square. Maybe it's a platform I can walk on or a tile to avoid" was said in
    fourteen games."""
    from core.agency.naming_what_she_sees import names_only_a_shape

    assert names_only_a_shape("square") and names_only_a_shape("red bars") and names_only_a_shape("Thing")
    assert not names_only_a_shape("zombie") and not names_only_a_shape("treasure chest") and not names_only_a_shape("")
