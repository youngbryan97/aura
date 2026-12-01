"""Whether an end a place is for has been reached, told from what she sees and what the place says
(core/cognition/whether_an_end_is_reached.py).

Bryan, 1 December 2026, after her model's planner was taken out: "the absence of a general planner is not itself an
improvement in strategic intelligence. The eventual replacement needs to demonstrate that competence." Telling that an
end is reached is what any planner of hers stands on. The cases below were written before the reader was.
"""
from __future__ import annotations

import pytest

from core.cognition.whether_an_end_is_reached import whether_reached

pytestmark = pytest.mark.unit


def box(text, x, y, w, h):
    return {"text": text, "x": x, "y": y, "width": w, "height": h}


ENDS_HELD_OUT = [
    # a relation between named things, measured where they are
    ("Get the mouse into the cage.", {"regions": [box("mouse", 0.42, 0.42, 0.04, 0.04), box("cage", 0.35, 0.35, 0.2, 0.2)]}, True),
    ("Get the mouse into the cage.", {"regions": [box("mouse", 0.80, 0.80, 0.04, 0.04), box("cage", 0.35, 0.35, 0.2, 0.2)]}, False),
    ("Land the lander on the pad.", {"regions": [box("lander", 0.50, 0.70, 0.06, 0.05), box("pad", 0.45, 0.75, 0.15, 0.03)]}, True),
    ("Land the lander on the pad.", {"regions": [box("lander", 0.20, 0.10, 0.06, 0.05), box("pad", 0.45, 0.75, 0.15, 0.03)]}, False),
    ("Bring the sheep into the pen.", {"regions": [box("pen", 0.1, 0.1, 0.3, 0.3)]}, None),        # no sheep found
    ("Put the key in the box.", {"regions": [box("key", 0.30, 0.30, 0.03, 0.02), box("box", 0.25, 0.25, 0.15, 0.15)]}, True),
    # a count to reach
    ("Collect 10 stars.", {"counters": {"stars": 10}}, True),
    ("Collect 10 stars.", {"counters": {"stars": 6}}, False),
    ("Score 500 points to win.", {"counters": {"points": 620}}, True),
    ("Score 500 points to win.", {"counters": {"score": 120}}, False),
    # what the place declares
    ("Win the race.", {"parts": ["YOU WIN!", "Play again"]}, True),
    ("Win the race.", {"parts": ["GAME OVER", "Try again"]}, False),
    ("Beat the computer at checkers.", {"parts": ["The computer wins.", "New game"]}, False),
    ("Clear every level.", {"parts": ["Level 3 complete!", "Next level"]}, None),   # a level is not every level
    # an act the screen says was done, of the end's own thing
    ("Send the message to Sam.", {"parts": ["Your message has been sent."]}, True),
    ("Send the message to Sam.", {"parts": ["Your message could not be sent."]}, False),
    ("Save the document.", {"parts": ["Document saved", "Close"]}, True),
    ("Save the document.", {"parts": ["Unsaved changes", "Save", "Cancel"]}, None),
    ("Download the report.", {"parts": ["report.pdf downloaded"]}, True),
    ("Book a table for two.", {"parts": ["Choose a time", "7:00", "7:30"]}, None),
    # nothing on the screen bears on it
    ("Find the hidden treasure.", {"parts": ["Score: 40", "Lives: 3"]}, None),
]


@pytest.fixture
def her_encoder():
    """Where a phrase puts a thing is read by her encoder: loaded now, with the grammar, or the test is skipped."""
    from core.cognition.evidence_relevance import prewarm_evidence_relevance, semantic_routing_ready
    from core.language.english_grammar import prewarm_english_grammar

    try:
        prewarm_evidence_relevance()
        prewarm_english_grammar()
    except RuntimeError as exc:
        pytest.skip(f"her encoder is not available here: {exc}")
    if not semantic_routing_ready():
        pytest.skip("her encoder is not available here")


@pytest.mark.model
def test_most_ends_written_before_the_reader_are_told_as_a_person_tells_them(her_encoder):
    told = [(end, whether_reached(end, **screen).reached) for end, screen, _truth in ENDS_HELD_OUT]
    right = sum(said == truth for (_end, said), (_e, _s, truth) in zip(told, ENDS_HELD_OUT, strict=True))
    wrong_way = [end for (end, said), (_e, _s, truth) in zip(told, ENDS_HELD_OUT, strict=True)
                 if said is not None and said != truth]
    # 21 of 21 on 1 December 2026, once three faults these cases showed were mended in the grammar (a phrase the parse
    # hung on the thing, a phrase read as from where, "every"): these were looked at while it was settled.
    assert right >= 21, [(e, s, t) for (e, s), (_e, _s, t) in zip(told, ENDS_HELD_OUT, strict=True) if s != t]
    # Saying it cannot tell is allowed; telling yes or no where that is not so is what a planner cannot stand on.
    assert not wrong_way, wrong_way


#: Written after the reader was settled on the cases above, and not looked at before it was run on them. Both sets and
#: the reader were written by one hand, so they cannot show how it does on others' wording.
ENDS_FRESH = [
    ("Drag the apple onto the plate.", {"regions": [box("apple", 0.50, 0.38, 0.05, 0.05), box("plate", 0.45, 0.43, 0.2, 0.04)]}, True),
    ("Drag the apple onto the plate.", {"regions": [box("apple", 0.10, 0.10, 0.05, 0.05), box("plate", 0.45, 0.43, 0.2, 0.04)]}, False),
    ("Move the ball into the hole.", {"regions": [box("ball", 0.71, 0.61, 0.02, 0.02), box("hole", 0.70, 0.60, 0.05, 0.05)]}, True),
    ("Stack the red block on the blue block.", {"regions": [box("red block", 0.40, 0.40, 0.1, 0.1), box("blue block", 0.40, 0.50, 0.1, 0.1)]}, True),
    ("Gather 25 gems.", {"counters": {"gems": 31}}, True),
    ("Gather 25 gems.", {"counters": {"gems": 4}}, False),
    ("Reach 1000 points.", {"counters": {"coins": 1200}}, None),
    ("Defeat the dragon.", {"parts": ["Victory!", "Continue"]}, True),
    ("Defeat the dragon.", {"parts": ["You died", "Respawn"]}, False),
    ("Finish all three laps.", {"parts": ["Lap 1 complete"]}, None),
    ("Upload the photo.", {"parts": ["Photo uploaded successfully"]}, True),
    ("Upload the photo.", {"parts": ["Upload failed. The photo was not uploaded."]}, False),
    ("Delete the old files.", {"parts": ["3 files deleted"]}, True),
    ("Submit the form.", {"parts": ["Please fill in all required fields", "Submit"]}, None),
    ("Pay the invoice.", {"parts": ["Invoice paid", "Download receipt"]}, True),
]


@pytest.mark.model
def test_ends_written_after_it_was_settled_are_told_as_a_person_tells_them_and_none_wrongly(her_encoder):
    told = [(end, whether_reached(end, **screen).reached) for end, screen, _truth in ENDS_FRESH]
    pairs = list(zip(told, ENDS_FRESH, strict=True))
    # 15 of 15 on 1 December 2026, the first time it was run on them.
    assert sum(said == truth for (_e, said), (_e2, _s, truth) in pairs) >= 15, told
    assert not [end for (end, said), (_e, _s, truth) in pairs if said is not None and said != truth]


def test_a_round_declared_lost_is_never_the_end_reached():
    assert whether_reached("Win the race.", parts=["GAME OVER"], counters={"laps": 3}).reached is False


def test_nothing_on_the_screen_that_bears_on_the_end_tells_nothing():
    assert whether_reached("Find the hidden treasure.", parts=["Score: 40"]).reached is None


def test_a_pursuit_takes_what_she_was_asked_for_as_done_where_her_reading_of_it_says_so():
    """Wired beside the words a pursuit looks for (core/skills/screen_pursuit_surface.py): the ask itself, read."""
    from core.skills.screen_pursuit_surface import the_end_read_as_reached

    landed = {"text": "", "layout": [box("pad", 0.45, 0.75, 0.15, 0.03)], "objects": [box("lander", 0.50, 0.70, 0.06, 0.05)]}
    flying = {"text": "", "layout": [box("pad", 0.45, 0.75, 0.15, 0.03)], "objects": [box("lander", 0.20, 0.10, 0.06, 0.05)]}
    assert the_end_read_as_reached("Land the lander on the pad.", landed)
    assert not the_end_read_as_reached("Land the lander on the pad.", flying)
    assert not the_end_read_as_reached("", landed)
