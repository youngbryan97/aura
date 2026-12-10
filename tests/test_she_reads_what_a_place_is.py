"""She reads what a place is from its name, what she sees and what it says, and what is known outranks what is supposed.

A game named for hamsters in flight, showing hamsters and a giant slingshot, is about launching the hamsters with the
slingshot; a name that suggests a quiet tale beside monsters and swords is an adventure with fighting in it; a program
named for making music whose instructions are about building robots is about building robots; and keys that move the
cart put her in the cart, whatever she had taken herself for.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.cognition.a_guide_to_a_place import THE_GUIDE, Guide
from core.cognition.what_this_place_is import (
    NAME,
    SAID,
    SEEN,
    Reading,
    WhatThisPlaceIs,
    how_an_act_fits,
    not_steered,
    read_what_this_place_is,
    ways_it_is_played_by,
    where_seen,
)

pytestmark = pytest.mark.unit


def test_a_reading_on_what_she_sees_replaces_one_on_the_name_and_she_says_where_they_part():
    place = WhatThisPlaceIs()
    first = place.take(Reading(about="a fable, a quiet mystical tale told for its moral", rests_on=NAME))
    assert first.startswith("From its name, it looks like it's about a fable")
    line = place.take(Reading(about="an action fantasy adventure, fighting monsters and demons with swords",
                              hers="hero", rests_on=SEEN))
    assert "I'd taken it to be about a fable" in line and "action fantasy" in line
    assert place.now.rests_on == SEEN and place.now.hers == "hero"


def test_what_a_place_says_of_itself_outranks_its_name_and_a_weaker_reading_only_fills_gaps():
    place = WhatThisPlaceIs()
    place.take(Reading(about="making music: playing, recording and arranging tracks", by="make", rests_on=NAME))
    line = place.take(Reading(about="building robots out of parts and testing them", by="carry", rests_on=SAID))
    assert "building robots" in line and place.now.by == "carry"
    place.take(Reading(about="making music with instruments", by="click things", want="a finished song", rests_on=NAME))
    assert place.now.about.startswith("building robots") and place.now.by == "carry"
    assert place.now.want == "a finished song"  # what the stronger reading left empty, the weaker may fill


def test_what_play_showed_outranks_every_reading_and_is_said_where_it_differs():
    place = WhatThisPlaceIs()
    place.take(Reading(about="a kart race on a track", hers="red car", by="steer", rests_on=SEEN))
    said = place.show("hers", "blue cart")
    assert said == "I'd taken myself for the red car, but what my keys move is the blue cart."
    place.take(Reading(about="a kart race on a track", hers="red car", rests_on=SAID))
    assert place.now.hers == "blue cart"
    assert "(play showed it)" in place.for_thinking()


def test_a_reading_is_read_from_what_the_place_says_and_put_to_use_with_nothing_asked_of_her_model():
    """Her model read what a place is until 1 December 2026 (core/cognition/what_this_place_is.py); it is read now from
    what the place's own words were read to ask."""
    from core.cognition.reading_the_rules import Frame

    guide = Guide(place="Codename: Kids Next Door: Flight of the Hamsters")
    guide.seen.saw(0, "giant slingshot")
    guide.seen.saw(1, "hamster")
    lesson = ["Pull back the slingshot and let go to fling the hamster.", "Avoid the spikes."]
    guide.rules.hear(lesson)
    guide.rules.took([Frame(lesson[0], act="send", thing="the slingshot", for_what="fling the hamster"),
                      Frame(lesson[1], act="steer", thing="the spikes", never=True)])
    guide.goals.append("Fling the hamster as far as it will go.")
    guide.things["spikes"] = "avoid"
    said: list[str] = []
    assert read_what_this_place_is(guide, tell=said.append)
    reading = guide.reading.now
    assert reading.rests_on == SAID and reading.by == "send" and reading.worked_with == "giant slingshot"
    assert reading.doing == "Fling the hamster as far as it will go."
    assert guide.reading.role_of("spikes") == "danger"
    assert ways_it_is_played_by(guide) == ["send"]
    assert said and "What this place is (what it says of itself)" in guide.for_thinking()
    # Read again from the same words, nothing is new.
    assert read_what_this_place_is(guide) == ""


def test_what_play_showed_outranks_what_the_words_were_read_to_say():
    from core.cognition.reading_the_rules import Frame

    guide = Guide(place="a race")
    guide.rules.hear(["Steer the red car around the track with the arrow keys."])
    guide.rules.took([Frame("Steer the red car around the track with the arrow keys.", act="steer", thing="the red car",
                            using="the arrow keys")])
    guide.reading.show("hers", "blue cart")
    read_what_this_place_is(guide)
    assert guide.reading.now.hers == "blue cart"


def test_the_ways_the_words_ask_come_before_the_ways_the_place_looks_to_be_played_by():
    from core.agency.the_way_it_is_played import AS_IT_HAPPENS, SEND, ways_asked

    guide = Guide(place="a place")
    guide.reading.take(Reading(about="launching things", by="send", rests_on=SEEN))
    token = THE_GUIDE.set(guide)
    try:
        assert ways_asked("") == [SEND]
        assert ways_asked("Use the arrow keys to move.") == [AS_IT_HAPPENS, SEND]
    finally:
        THE_GUIDE.reset(token)


def test_a_place_made_another_way_is_not_steered_and_steering_keys_make_no_sense_there():
    guide = Guide(place="GarageBand")
    guide.reading.take(Reading(about="making music: recording and arranging tracks", doing="records and arranges music",
                               by="make", no_sense=("steer", "shoot"), rests_on=NAME))
    assert not_steered(guide) == "make"
    assert how_an_act_fits(guide, "", "left") == (False, True)
    assert how_an_act_fits(guide, "Record", "") == (True, False)
    racing = Guide(place="a race")
    racing.reading.take(Reading(about="a kart race", by="steer", rests_on=SEEN))
    assert not_steered(racing) == "" and how_an_act_fits(racing, "", "left") == (True, False)


def test_what_she_works_with_is_found_on_the_picture_by_how_it_looked():
    from core.perception.what_moves_in_the_picture import Kind

    guide = Guide(place="a place")
    guide.reading.saw("giant slingshot", (120, 80, 40), 30.0)
    kinds = [Kind(0, None, 30.0, (122, 78, 44)), Kind(1, None, 8.0, (240, 240, 240))]
    things = {1: SimpleNamespace(kind=0, x=40.0, y=150.0, w=20.0, h=40.0), 2: SimpleNamespace(kind=1, x=200.0, y=50.0, w=6.0, h=6.0)}
    moves = SimpleNamespace(things=things, kinds=kinds, share=lambda x, y: (x / 320, y / 240))
    assert where_seen(guide, moves, "giant slingshot") == [(40 / 320, 150 / 240)]
    assert where_seen(guide, moves, "hamster") == []


def test_a_reading_made_before_anything_was_seen_knows_things_by_their_words():
    place = WhatThisPlaceIs()
    place.take(Reading(about="a wrestling match in a ring", hers="a wrestler", roles={"referee": "information"},
                       rests_on=NAME))
    assert place.role_of("wrestler in red trunks") == "me"
    assert place.role_of("the referee") == "information"


def test_the_reading_is_kept_with_the_guide_between_visits():
    guide = Guide(place="a place")
    guide.reading.take(Reading(about="basketball on a court", hers="player", by="steer", rests_on=SEEN))
    guide.reading.show("hers", "player in blue")
    again = Guide.from_memory(guide.as_memory())
    assert again.reading.now.about == "basketball on a court" and again.reading.now.hers == "player in blue"
    assert again.reading.now.rests_on == SEEN


def test_the_check_on_her_debate_weighs_what_fits_the_place():
    from core.cognition.checking_the_debate import FACTS, STARTING, DebateCheck

    guide = Guide(place="GarageBand")
    guide.reading.take(Reading(about="making music", by="make", no_sense=("steer",), rests_on=NAME))
    facts = DebateCheck().facts("left", guide)
    assert len(facts) == len(FACTS) == len(STARTING)
    assert facts[FACTS.index("makes no sense there")] == 1.0
    weighed = DebateCheck().weigh({"left": 1.0, 'click "Music"': 1.0}, guide)
    assert weighed['click "Music"'] > weighed["left"]


def test_a_screen_taken_in_at_a_glance_gives_the_setting_a_reading_rests_on():
    import numpy as np

    from core.perception.what_a_scene_is import GLANCES_A_PLACE, glance_beside, glance_from

    assert glance_from('{"scene": "A basketball court in an arena", "things": ["a player in blue", "the hoop", "unclear"]}').things == \
        ["player in blue", "hoop"]
    assert glance_from('{"scene": "unclear", "things": []}') is None

    from core.cognition.reading_the_rules import Frame

    guide = Guide(place="a sports game")
    guide.rules.hear(["Use the arrow keys to steer the blue player to the hoop."])
    guide.rules.took([Frame("Use the arrow keys to steer the blue player to the hoop.", act="steer",
                            thing="the blue player", where="the hoop", using="the arrow keys")])
    said: list[str] = []

    async def look():
        return np.zeros((60, 80, 3), np.uint8), 0.0

    async def see(prompt, image):
        return '{"scene": "a basketball court in an arena", "things": ["player in blue", "player in red", "hoop", "ball"]}'

    async def run() -> None:
        assert glance_beside(look, guide, screen="TIP OFF", see=see,
                             then=lambda: read_what_this_place_is(guide, tell=said.append))
        assert not glance_beside(look, guide, screen="TIP OFF", see=see)          # the same screen once
        await guide.reading.glancing

    asyncio.run(run())
    assert guide.reading.scenes == ["a basketball court in an arena"]
    # What stood out at a glance names the thing the place's words asked her to steer, and the place it is steered to.
    reading = guide.reading.now
    assert reading.rests_on == SAID and reading.hers == "player in blue" and reading.by == "steer"
    assert guide.reading.role_of("hoop") == "to reach"
    assert GLANCES_A_PLACE >= 2


def test_what_she_works_with_is_found_by_a_name_that_shares_what_it_is():
    from core.perception.what_moves_in_the_picture import Kind

    guide = Guide(place="a place")
    guide.reading.saw("slingshot", (120, 80, 40), 30.0)
    kinds = [Kind(0, None, 30.0, (122, 78, 44))]
    moves = SimpleNamespace(things={1: SimpleNamespace(kind=0, x=40.0, y=150.0, w=20.0, h=40.0)}, kinds=kinds,
                            share=lambda x, y: (x / 320, y / 240))
    assert where_seen(guide, moves, "giant slingshot") == [(40 / 320, 150 / 240)]


def test_a_sentence_said_inside_another_starts_small_unless_it_starts_with_a_name():
    from core.language.words_of_the_language import as_said_inside

    assert as_said_inside("A hamster launching game.") == "a hamster launching game"
    assert as_said_inside("Getting caught by Dr. Fruitenstein") == "getting caught by Dr. Fruitenstein"
    assert as_said_inside("Dr. Fruitenstein catches you") == "Dr. Fruitenstein catches you"
    assert as_said_inside("NBA 2K on a court") == "NBA 2K on a court"
    place = WhatThisPlaceIs()
    assert "it's about a hamster launching game" in place.take(Reading(about="A hamster launching game", rests_on=SAID))


def test_her_eyes_claim_their_lane_under_the_model_the_registry_resolved():
    # LIVE 2026-10-09 every look of her eyes was refused: the lane was claimed under the model's id and the assignment
    # it carried was bound to the id's resolved path.
    import inspect

    from core.brain.llm import mlx_vision_client
    from core.brain.llm.model_registry import get_model_runtime_assignment

    assignment = get_model_runtime_assignment(mlx_vision_client.DEFAULT_VISION_MODEL)
    assignment.assert_bound_to(model_path=assignment.model_path, purpose="serve")
    # The claim is made in _start_claim since 44de9e2c7 (6 December 2026), which start_async calls.
    assert "self._start_claim" in inspect.getsource(mlx_vision_client.MLXVisionClient.start_async)
    source = inspect.getsource(mlx_vision_client.MLXVisionClient._start_claim)
    assert "model_path=assignment.model_path" in source and "runtime_assignment=assignment" in source


def test_her_eyes_generate_on_a_device_without_a_metal_working_set():
    # LIVE 2026-10-09 every look died with KeyError 'max_recommended_working_set_size' on the CPU-owned vision worker.
    mx = pytest.importorskip("mlx.core")
    vlm_generate = pytest.importorskip("mlx_vlm.generate")
    from core.brain.llm.mlx_vision_worker import _bind_wired_limit_to_this_device

    device, guard = mx.default_device(), vlm_generate.wired_limit
    try:
        mx.set_default_device(mx.cpu)
        assert _bind_wired_limit_to_this_device()
        with vlm_generate.wired_limit(None, None):
            pass
    finally:
        mx.set_default_device(device)
        vlm_generate.wired_limit = guard


def test_a_name_with_a_colon_and_its_value_is_read_not_clicked():
    # LIVE 2026-10-09 she clicked "TOTAL DISTANCE: 0" to see what it did.
    from core.skills.screen_pursuit_bearings import _a_readout

    assert _a_readout("TOTAL DISTANCE: 0") and _a_readout("Fuel: 75%") and _a_readout("Time left: 1:20")
    assert not _a_readout("Play Again") and not _a_readout("Level 1") and not _a_readout("Note: click here")


def test_each_part_of_a_reading_keeps_its_own_evidence():
    place = WhatThisPlaceIs()
    place.take(Reading(about="a fable told for its moral", rests_on=NAME))
    place.take(Reading(want="to go as far as it will go", rests_on=SAID))       # one part, the place's own word
    assert place.now.about.startswith("a fable") and place.rests["about"] == NAME and place.rests["want"] == SAID
    place.take(Reading(about="an adventure fighting monsters with swords", want="to beat the demons", rests_on=SEEN))
    assert place.now.about.startswith("an adventure")                        # what she sees outranks the name
    assert place.now.want == "to go as far as it will go"                     # but not what the place said


def test_what_play_measures_of_a_place_needs_no_model():
    from core.agency.what_play_measures_of_a_place import measured_in_play, what_play_measures

    racers = {n: SimpleNamespace(number=n, kind=2, vx=40.0 + n, vy=1.0, x=10.0 * n, y=50.0) for n in range(1, 5)}
    moves = SimpleNamespace(things=racers, view_is_moving=True)
    hers = SimpleNamespace(number=1, kind=2, follows_pointer=False, carried=False)
    meeting = SimpleNamespace(readouts=SimpleNamespace(values={"TOTAL DISTANCE": 0, "x3": 3}))
    facts = what_play_measures(moves, hers, meeting)
    assert facts["crowd"] == "I'm one of 4 alike things, all going the same way"
    assert "the view goes by" in facts["view"] and facts["control"] == "my keys move one thing"
    assert facts["counted"] == "it counts TOTAL DISTANCE"
    guide = Guide(place="a place")
    token = THE_GUIDE.set(guide)
    try:
        measured_in_play(SimpleNamespace(), moves, hers, meeting, at=10.0)
    finally:
        THE_GUIDE.reset(token)
    assert guide.reading.measured["crowd"].startswith("I'm one of 4")
    assert guide.reading.now.want == "to go as far as it will go" and guide.reading.rests["want"] == SAID
    from core.cognition.what_this_place_is import _what_play_showed

    assert "I'm one of 4 alike things" in _what_play_showed(guide.reading)       # what her model's reading must fit


def test_her_eyes_take_one_look_at_a_time():
    # LIVE 2026-10-09 a glance and a look at a thing started the vision worker at once; the second start was refused its
    # lane and stopped the worker the first had brought up.
    from core.perception import her_eyes

    running: list[int] = []
    overlapped: list[bool] = []

    class _Eyes:
        async def see_async(self, prompt, image, **_kw):
            running.append(1)
            overlapped.append(len(running) > 1)
            await asyncio.sleep(0.01)
            running.pop()
            return '{"is": "slingshot"}'

    import core.brain.llm.mlx_vision_client as client

    original = client.get_vision_client
    client.get_vision_client = lambda *a, **k: _Eyes()
    try:
        async def run():
            return await asyncio.gather(*(her_eyes.look_with_her_eyes("p", "i", max_tokens=8, timeout_s=5) for _ in range(4)))

        answers = asyncio.run(run())
    finally:
        client.get_vision_client = original
    assert answers == ['{"is": "slingshot"}'] * 4 and not any(overlapped)
    assert her_eyes.how_long_a_look_takes() > 0


@pytest.mark.model
def test_what_a_place_says_it_is_for_overrules_what_her_model_supposed_and_is_said():
    # LIVE 2026-10-10 her model took a game of traps built from devices for a side-scroller, and said so. What a place
    # says it is for is read beside her work, by its grammar and her encoder (core/cognition/what_a_sentence_asks.py).
    from core.cognition.a_guide_to_a_place import SCREEN
    from core.cognition.evidence_relevance import prewarm_evidence_relevance, semantic_routing_ready
    from core.language.english_grammar import prewarm_english_grammar

    try:
        prewarm_evidence_relevance()
        prewarm_english_grammar()
    except RuntimeError as exc:
        pytest.skip(f"her encoder is not available here: {exc}")
    if not semantic_routing_ready():
        pytest.skip("her encoder is not available here")
    guide = Guide(place="a trap game")
    # What her model once said of it, kept as what she thinks, unchecked.
    guide.unchecked = ["You play Tom in a side-scrolling level, chasing Jerry before he escapes."]

    async def run():
        guide.take_in(SCREEN, "Tom needs your help to build a trap to the cage that will catch Jerry!")
        await guide.rules.asking

    asyncio.run(run())
    news = guide.unsaid
    assert any(line.startswith("It says itself what it's for: Tom needs your help to build a trap") for line in news)
    assert guide.goals[0].startswith("Tom needs your help") and not guide.unchecked
    assert not any(goal.startswith("You play Tom") for goal in guide.goals)
    assert guide.reading.now.doing.startswith("Tom needs your help") and guide.reading.rests["doing"] == SAID


def test_what_a_place_says_it_is_worked_by_outranks_a_key_its_program_named():
    """LIVE 2026-10-10 her reading of a trap-building game, from its own words, was a puzzle of trap chains; its program
    listened for the arrow keys, and her reflexes played its kitchen as a world to steer."""
    from core.cognition.what_this_place_is import Reading, said_not_steered

    guide = Guide(place="a place of devices")
    guide.reading.take(Reading(about="a puzzle of trap chains", by="a chain", rests_on=SAID, at=1.0))
    assert said_not_steered(guide) == "a chain"
    supposed = Guide(place="a place of devices")
    supposed.reading.take(Reading(about="a puzzle of trap chains", by="a chain", rests_on=NAME, at=1.0))
    assert said_not_steered(supposed) == ""                                    # only its name: a key it names still counts
    steered = Guide(place="a race")
    steered.reading.take(Reading(about="a race", by="steer", rests_on=SAID, at=1.0))
    assert said_not_steered(steered) == ""


def test_a_passage_only_to_be_read_is_not_what_a_place_is_for():
    from core.cognition.a_guide_to_a_place import rules_read
    from core.cognition.reading_the_rules import Frame

    guide = Guide(place="a game")
    junk = Frame("Game won't load Black screen / crashes No sound Wrong game", act="read", is_what_it_is_for=True)
    goal = Frame("Tom needs your help to build a trap to the cage that will catch Jerry!", act="a chain",
                 is_what_it_is_for=True)
    rules_read(guide, [junk, goal])
    assert guide.goals[0].startswith("Tom needs your help") and not any("won't load" in g for g in guide.goals)


def test_steering_keys_make_no_sense_where_the_place_said_it_is_worked_another_way():
    from core.cognition.what_this_place_is import Reading, how_an_act_fits

    guide = Guide(place="a place of devices")
    guide.reading.take(Reading(about="a puzzle of trap chains", by="a chain", rests_on=SAID, at=1.0))
    assert how_an_act_fits(guide, "", "up") == (False, True)
    assert how_an_act_fits(guide, "", "space") == (False, False)
