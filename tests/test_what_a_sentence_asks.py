"""What a sentence asks is read from its grammar and what its words mean, and never by her model
(core/cognition/what_a_sentence_asks.py). Her model read a place's sentences into steps until 30 November 2026.

The sentences below were written apart from the reader's examples, and labelled before the reader was changed for
them, to measure it on (1 December 2026). Each count is what it reads now: a change that reads fewer fails.
"""
from __future__ import annotations

import re

import pytest

from core.cognition.what_a_sentence_asks import CLAUSES, OBJECTS, ROLES, WAYS_ASKED, steps_asked

pytestmark = pytest.mark.unit

#: Each sentence with the way a person would take it as asking.
WAYS_HELD_OUT = [
    ("Steer the boat around the rocks.", "steer"), ("Walk your character to the glowing door.", "steer"),
    ("Avoid the falling rocks.", "steer"), ("Get the frog safely across the road.", "steer"),
    ("Collect every star on the level.", "steer"), ("Guide the snake to the apples.", "steer"),
    ("Fire at the incoming planes.", "shoot"), ("Shoot down the balloons with your cannon.", "shoot"),
    ("Swing your bat at the ball.", "strike"), ("Punch the bag as hard as you can.", "strike"),
    ("Hold the mouse button to power up your throw.", "charge"),
    ("Click on the red squares.", "click things"), ("Tap the fish before they swim away.", "click things"),
    ("Pick a level to begin.", "click things"), ("Press the play button.", "click things"),
    ("Pull back the arrow and let it fly at the target.", "send"), ("Flick the coin into the cup.", "send"),
    ("Write your answer in the box below.", "type"), ("Enter the password to continue.", "type"),
    ("Hop over the gaps in the path.", "jump"), ("Leap from platform to platform.", "jump"),
    ("Release the button when the needle is in the middle.", "time a press"),
    ("Take the lantern and use it on the dark cave.", "use things"),
    ("Drop the letters into the right mailboxes.", "carry"), ("Drag each animal to its home.", "carry"),
    ("Move the boxes onto the red spots.", "carry"), ("Put the toys back on the shelf.", "carry"),
    ("Find every pair of matching tiles.", "remember what was shown"),
    ("Switch to the next robot with the Q key.", "switch"),
    ("Press the buttons as they light up on screen.", "keys shown"),
    ("Watch the colours flash, then press them in the same order.", "copy a sequence"),
    ("Jump your checker over your opponent's to capture it.", "a board in turns"),
    ("Place numbers so no row has the same one twice.", "a grid's rule"),
    ("Draw a castle on the canvas.", "make"), ("Design a car that can climb the hill.", "make"),
    ("Pile the crates as high as you can without them falling.", "stack"),
    ("Join the wires from the battery to the bulb.", "a chain"),
    ("Hand each guest the drink they asked for.", "serve"),
]
#: Each sentence with the parts a person would surely agree it asks: the first step's, unless a list gives each step's.
PARTS_HELD_OUT = [
    ("Press the spacebar to jump over the barrels.", {"act": "jump", "using": "spacebar"}),
    ("Click the gear icon to open the settings.", {"act": "click things"}),
    ("Tap anywhere to start.", {"act": "click things", "steps": 1}),
    ("Drag the ladder onto the wall to climb it.",
     {"act": "carry", "thing": "ladder", "where": "wall", "for_what": "climb it"}),
    ("Never touch the red tiles.", {"never": True, "thing": "red tiles"}),
    ("Press the bell when the train arrives.", {"thing": "bell", "when": "train arrives", "again": False}),
    ("Water the plants until they bloom.", {"thing": "plants", "when": "they bloom", "again": True}),
    ("Your goal is to bring every sheep back to the pen.",
     {"is_what_it_is_for": True, "thing": "every sheep", "where": "pen"}),
    ("The princess needs your help to escape the tower.", {"is_what_it_is_for": True}),
    ("Select a color and paint the wall.", {"steps": 2, "thing": ["color", "wall"]}),
    ("Aim and shoot at the ducks.", {"steps": 1, "act": "shoot"}),
    ("Use the slider to set the speed.", {"using": "slider", "thing": "speed"}),
    ("Type the word that appears on screen.", {"act": "type"}),
    ("Throw the ball into the hoop with the mouse.", {"thing": "ball", "where": "hoop", "using": "mouse"}),
    ("Feed the fish from the bucket.", {"act": "serve", "thing": "fish", "where": "", "using": ""}),
    ("MOVE THE CRATES ONTO THE BUTTONS.", {"act": "carry", "thing": "CRATES", "where": "BUTTONS"}),
    ("cLICK THE gREEN fLAG TO sTART", {"act": "click things"}),
    ("Do not open the door before the timer ends.", {"never": True, "thing": "door", "when": "timer ends"}),
    ("Click on the cards to flip them over.", {"for_what": "flip them over"}),
    ("Collect the coins and avoid the spikes.", {"steps": 2, "thing": ["coins", "spikes"]}),
    ("You need to sort the letters into the right boxes.", {"act": "carry", "thing": "letters", "where": "right boxes"}),
    ("Stack the cups so that none of them fall.", {"act": "stack", "thing": "cups"}),
    ("Fly the plane through the rings.", {"act": "steer", "thing": "plane", "where": "rings"}),
]
_LEFT_OUT = {"the", "a", "an", "your", "its", "every", "each"}


def _words(said: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9']+", str(said).lower()) if w not in _LEFT_OUT]


@pytest.fixture
def her_encoder():
    """What grammar cannot say is read by her encoder: loaded now, or the test is skipped where there is no room for
    it beside her app."""
    from core.cognition.evidence_relevance import prewarm_evidence_relevance, semantic_routing_ready
    from core.language.english_grammar import prewarm_english_grammar
    from core.language.learned_matcher import embed_sentences

    try:
        prewarm_evidence_relevance()
        prewarm_english_grammar()
    except RuntimeError as exc:
        pytest.skip(f"her encoder is not available here: {exc}")
    if not semantic_routing_ready():
        pytest.skip("her encoder is not available here")
    assert embed_sentences(["Drag the photo onto the canvas."]), "her encoder is there, and reads nothing"


#: More, written before the reader weighed a step without the things it names, each naming a thing that belongs to
#: another way ("asteroids" with steering, "bullets" with carrying): the thing a step is done to cannot decide its way.
WAYS_NAMING_ANOTHER_WAYS_THINGS = [
    ('Steer your ship through the asteroids.', 'steer'),
    ('Drive the tank around the targets.', 'steer'),
    ('Run past the cannons without getting hit.', 'steer'),
    ('Swim the fish between the hooks.', 'steer'),
    ('Walk the knight to the castle gate.', 'steer'),
    ('Fly the dragon over the mountains.', 'steer'),
    ('Blast the rocks before they hit your ship.', 'shoot'),
    ('Fire your water gun at the flames.', 'shoot'),
    ('Shoot the cars on the road.', 'shoot'),
    ('Hit the zombie with your shovel.', 'strike'),
    ('Kick the robot to knock it down.', 'strike'),
    ('Smash the vases with your hammer.', 'strike'),
    ('Hold the mouse down to build up your kick.', 'charge'),
    ('Click on the asteroid to destroy it.', 'click things'),
    ('Tap the ghosts to scare them away.', 'click things'),
    ('Choose a car from the garage.', 'click things'),
    ('Throw the ball at the stack of cans.', 'send'),
    ('Sling the frog across the pond.', 'send'),
    ('Type the name of the monster you see.', 'type'),
    ('Enter the code shown on the door.', 'type'),
    ('Jump on the enemies to defeat them.', 'jump'),
    ('Hop across the floating logs.', 'jump'),
    ('Press the button when the ball is over the hoop.', 'time a press'),
    ('Use the key on the treasure chest.', 'use things'),
    ('Drag the keys to the right locks.', 'carry'),
    ('Drop the bullets into the box.', 'carry'),
    ('Put each sword back on the rack.', 'carry'),
    ('Find the two ships that look the same.', 'remember what was shown'),
    ('Switch to the pilot with the space bar.', 'switch'),
    ('Press each arrow as it scrolls up the screen.', 'keys shown'),
    ('Repeat the drum beats in the order you heard them.', 'copy a sequence'),
    ("Move your knight to take the other player's pieces.", 'a board in turns'),
    ('Build a rocket that can reach the moon.', 'make'),
    ('Stack the presents as high as the chimney.', 'stack'),
    ('Connect each light to the power station.', 'a chain'),
    ('Bring every diner the meal they ordered.', 'serve'),
]


def test_no_held_out_sentence_is_among_the_examples_it_reads_by():
    examples = {e.lower() for said in (*WAYS_ASKED.values(), *ROLES.values(), *CLAUSES.values(), *OBJECTS.values())
                for e in said}
    assert not examples & {s.lower() for s, _ in (*WAYS_HELD_OUT, *WAYS_NAMING_ANOTHER_WAYS_THINGS, *PARTS_HELD_OUT)}


@pytest.mark.model
def test_most_sentences_it_never_saw_are_read_as_the_way_a_person_takes_them(her_encoder):
    read = [(sentence, steps_asked(sentence)) for sentence, _way in WAYS_HELD_OUT]
    right = sum(bool(steps) and steps[0].act == way for (_s, steps), (_s2, way) in zip(read, WAYS_HELD_OUT, strict=True))
    # 32 of 38 on 1 December 2026, and 34 weighed three ways (MEASURED_WAYS); by each way's account of itself,
    # 10 of 20; her model's own reading is not measured.
    assert right >= 34, [(s, steps[0].act if steps else None) for s, steps in read]


@pytest.mark.model
def test_a_thing_named_that_belongs_to_another_way_does_not_decide_the_way(her_encoder):
    cases = WAYS_NAMING_ANOTHER_WAYS_THINGS
    read = [(sentence, steps_asked(sentence)) for sentence, _way in cases]
    right = sum(bool(steps) and steps[0].act == way for (_s, steps), (_s2, way) in zip(read, cases, strict=True))
    # Weighed whole, 25 of 36 (1 December 2026); weighed three ways (MEASURED_WAYS), 29.
    assert right >= 29, [(s, steps[0].act if steps else None) for s, steps in read]


@pytest.mark.model
def test_most_parts_of_sentences_it_never_saw_are_read_as_a_person_reads_them(her_encoder):
    right = total = 0
    wrong = []
    for sentence, wanted in PARTS_HELD_OUT:
        steps = steps_asked(sentence)
        for part, value in wanted.items():
            total += 1
            if part == "steps":
                ok = len(steps) == value
            else:
                values = value if isinstance(value, list) else [value]
                ok = len(steps) >= len(values)
                for at, want in enumerate(values[:len(steps)]):
                    got = getattr(steps[at], part)
                    ok &= got == want if isinstance(want, bool) or part == "act" else _words(got) == _words(want)
            right += ok
            if not ok:
                wrong.append((sentence, part))
    # 49 of 53 on 1 December 2026, against 35 before the reader read controls, joined verbs, capitals and goals.
    assert right >= 49, wrong


@pytest.mark.model
def test_a_step_is_read_with_where_it_goes_and_how_long_it_is_kept_at(her_encoder):
    step, = steps_asked("Drag the blocks onto the ramp until the ball reaches the cup.")
    assert (step.thing, step.where, step.when, step.again) == ("the blocks", "the ramp", "the ball reaches the cup", True)


@pytest.mark.model
def test_what_it_says_not_to_do_is_never_and_its_time_is_not_what_is_pressed(her_encoder):
    step, = steps_asked("Don't press start over until the trap is tested.")
    assert step.never and step.thing == "start over" and step.when == "the trap is tested"


@pytest.mark.model
def test_a_statement_of_what_the_reader_is_there_for_is_what_the_place_is_for(her_encoder):
    goal, = steps_asked("The goal is to get the mouse into the cage.")
    assert goal.is_what_it_is_for and (goal.thing, goal.where) == ("the mouse", "the cage")
    help_, = steps_asked("Tom needs your help to build a trap to the cage that will catch Jerry!")
    assert help_.is_what_it_is_for and help_.thing == "a trap"
    step, = steps_asked("Click here to open the device library.")
    assert not step.is_what_it_is_for


@pytest.mark.model
def test_a_control_a_step_is_done_through_is_what_it_uses_and_its_purpose_is_the_step(her_encoder):
    step, = steps_asked("Use the controls to rotate or delete the device.")
    assert (step.using, step.thing) == ("the controls", "the device")
    step, = steps_asked("Drag the ladder onto the wall to climb it.")
    assert (step.thing, step.using, step.for_what) == ("the ladder", "", "climb it")


@pytest.mark.model
def test_verbs_with_nothing_of_their_own_are_one_step_with_the_next(her_encoder):
    assert len(steps_asked("Click and drag a device from the library.")) == 1
    assert [s.thing for s in steps_asked("Collect the coins and avoid the spikes.")] == ["the coins", "the spikes"]


@pytest.mark.model
def test_words_drawn_in_capitals_are_read_in_plain_case_and_given_back_as_shown(her_encoder):
    step, = steps_asked("MOVE THE CRATES ONTO THE BUTTONS.")
    assert step.thing == "THE CRATES"


@pytest.mark.model
def test_a_verb_the_parse_took_for_a_noun_is_read_with_the_reader_as_its_subject(her_encoder):
    step, = steps_asked("Hop over the gaps in the path.")
    assert step.act == "jump" and "you" not in step.words.lower().split()


def test_what_asks_nothing_is_read_as_nothing_asked():
    assert steps_asked("Game won't load.") == []
    assert steps_asked("Black screen") == []
    assert steps_asked("") == []


def test_without_her_encoder_a_step_is_read_but_not_which_of_her_ways_it_is(monkeypatch):
    import core.language.learned_matcher as matcher
    from core.cognition.reading_the_rules import READ, _read
    from core.language.english_grammar import parse

    if parse("Read this.") is None:
        pytest.skip("the grammar of English is not to hand here")
    monkeypatch.setattr(matcher, "embed_sentences", lambda texts: [])
    step, = steps_asked("Drag the photo onto the canvas.")
    assert step.act == "" and step.thing == "the photo"
    # Kept for every place, a frame read now would ask nothing of hers: it is left unread until it can be weighed.
    assert _read(["Drag the photo onto the canvas."]) == []
    assert [f.act for f in _read(["Game won't load."])] == [READ]


@pytest.mark.model
def test_a_label_is_read_as_passing_over_teaching_or_trying_what_was_made_by_what_it_means(her_encoder):
    from core.cognition.reading_the_rules import SKIPS_THE_TEACHING, TRIES_IT, _nearer_what_holds

    # Written apart from either surface's examples (30 November 2026). The word lists that stood here read 6 of 10 and
    # 5 of 9; by meaning, 9 of 10 and 8 of 9 ("Skip to the game" and "Go!" are not).
    skips = [("Skip the how-to", True), ("I know how to play, skip", True), ("Skip intro video", False),
             ("Skip this ad", False), ("Skip to the game", False), ("Don't show me the tutorial", True),
             ("Pass on the lesson", True), ("Next page", False), ("Show me how it works", False), ("Skip help", True)]
    tries = [("TEST MACHINE", True), ("Run it", True), ("Start the simulation", True), ("Go!", True),
             ("Check answer", True), ("Undo", False), ("Rotate part", False), ("Library", False),
             ("See if it works", True)]
    for surface, cases, least in ((SKIPS_THE_TEACHING, skips, 9), (TRIES_IT, tries, 8)):
        examples = {e.lower() for e in (*surface.positives, *surface.negatives)}
        assert not examples & {label.lower() for label, _ in cases}
        right = sum(_nearer_what_holds(surface, label) == holds for label, holds in cases)
        assert right >= least, [(label, _nearer_what_holds(surface, label)) for label, _ in cases]


#: Written 1 December 2026, before anything replaced the list of words that set a goal: whether a person would take each
#: sentence as saying what the place is for.
GOALS_HELD_OUT = [
    ("Get the penguin back to its igloo before the ice melts.", True),
    ("Your mission is to defuse every bomb in the building.", True),
    ("Score as many baskets as you can in sixty seconds.", True),
    ("Help the little robot find its way home.", True),
    ("Keep the balloon in the air for as long as possible.", True),
    ("Clear every brick on the screen to win the level.", True),
    ("Bring all the sheep into the pen.", True),
    ("The aim of the game is to make the longest word.", True),
    ("Stop the zombies from reaching the house.", True),
    ("Don't let any fish escape the net.", True),
    ("Win the race against the other karts.", True),
    ("Find all ten differences between the pictures.", True),
    ("Feed the hungry monster before it gets angry.", True),
    ("Fill the jar with exactly two litres of water.", True),
    ("Use the arrow keys to move.", False),
    ("Press space to jump.", False),
    ("Click the gear to open the options.", False),
    ("Drag a block from the toolbox.", False),
    ("Hold shift to run faster.", False),
    ("Press P to pause the game.", False),
    ("Turn the sound on or off here.", False),
    ("Game won't load? Try refreshing the page.", False),
    ("Created by a small team in 2004.", False),
    ("Long ago, a dragon lived in the mountains.", False),
    ("Click Next to continue.", False),
    ("Select your character.", False),
    ("Type your name and press enter.", False),
    ("Swipe left or right to change lanes.", False),
]


@pytest.mark.model
def test_a_sentence_that_says_what_the_place_is_for_is_read_as_its_end(her_encoder):
    from core.cognition.what_a_sentence_asks import ENDS

    assert not {e.lower() for said in ENDS.values() for e in said} & {s.lower() for s, _ in GOALS_HELD_OUT}
    read = [(sentence, any(step.is_what_it_is_for for step in steps_asked(sentence))) for sentence, _ in GOALS_HELD_OUT]
    right = sum(said == wanted for (_s, said), (_s2, wanted) in zip(read, GOALS_HELD_OUT, strict=True))
    # 25 of 28 on 1 December 2026; the list of words that stood for this read 18, missing ten of the fourteen that say
    # it. It took none that do not; this takes three ("Try refreshing the page", "Click Next to continue", "Swipe left or
    # right to change lanes"). These sentences were looked at while its rules were settled.
    assert right >= 25, [(s, said) for (s, said), (_s, wanted) in zip(read, GOALS_HELD_OUT, strict=True)
                                  if said != wanted]


#: Written 1 December 2026 before the rule for a step done through a control was measured on them.
THROUGH_HELD_OUT = [
    ("Use the mouse to steer the boat into the harbour.", True),
    ("Press the spacebar to fire.", False),
    ("Tap the screen to flap your wings.", False),
    ("Use the arrow keys to lead the ducklings back to the pond.", True),
    ("Click the red button to restart.", False),
    ("Use WASD to escape the haunted house.", True),
    ("Press enter to start the game.", False),
    ("Use the keyboard to type the answers.", False),
]


@pytest.mark.model
def test_a_step_done_through_a_control_is_an_end_only_where_what_it_is_for_is_one(her_encoder):
    read = [(sentence, any(step.is_what_it_is_for for step in steps_asked(sentence))) for sentence, _ in THROUGH_HELD_OUT]
    right = sum(said == wanted for (_s, said), (_s2, wanted) in zip(read, THROUGH_HELD_OUT, strict=True))
    # 7 of 8 on 1 December 2026 ("Tap the screen to flap your wings" is not); left out of what decides an end, 5 of 8.
    assert right >= 7, read


@pytest.mark.model
def test_a_key_named_alone_is_the_control_a_step_is_done_through(her_encoder):
    """A key's name alone ("Hit X") meant too little to her encoder beside the examples of controls, and the key was
    read as the thing done to: it is a control where her reader of controls names it a key in the sentence."""
    step, = steps_asked("Hit X to throw a snowball.")
    assert step.using == "X" and step.thing == "a snowball" and step.verb == "throw"
