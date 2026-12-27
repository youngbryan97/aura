"""Check event ordering in prose that gives facts out of sequence."""

import pytest

from core.cognition.stated_event_order import asked_of_event_order

pytestmark = pytest.mark.usefixtures("grammars_loaded")

THREAD = (
    "After the kettle boiled, the dog barked. Before the kettle boiled, the door opened. "
    "The phone buzzed after the dog barked."
)


@pytest.mark.parametrize(("prompt", "expected"), [
    (THREAD + " What happened first?", "the door opened"),
    (THREAD + " What happened last?", "The phone buzzed"),
    (THREAD + " Which happened first, the dog barked or the door opened?", "the door opened"),
    ("The inspection occurred after the handoff. The inventory count happened before the handoff. "
     "Which came last, the inventory count or the inspection?", "The inspection"),
    ("The siren sounded before the operator left. The panel lit before the operator left. "
     "Which happened first, the siren sounded or the panel lit?", "Either event could come first."),
    ("The siren sounded before the operator left. The panel lit before the operator left. "
     "What happened first?", "The stated order does not determine which event happened first."),
    ("The door opened before the light dimmed. The light dimmed before the door opened. "
     "What happened last?", "The stated order is inconsistent."),
    ("Which happened first, the door opened or the phone buzzed? The courier arrived. " + THREAD, "the door opened"),
    ("The courier arrived. " + THREAD + " What happened first?",
     "The stated order does not determine which event happened first."),
])
def test_statement_order_is_independent_of_event_order(prompt, expected):
    reading = asked_of_event_order(prompt)
    (span, answer), = reading.answers
    assert answer == expected and prompt[slice(*span)].endswith("?")


@pytest.mark.parametrize("prompt", [
    "Mira thought the panel lit after the siren sounded. What happened first?",
    "The panel might have lit after the siren sounded. What happened first?",
    "The panel did not light after the siren sounded. What happened first?",
    "The operator left after the ship docked or the siren sounded. What happened first?",
    "The panel lit after the siren sounded. The panel lit twice. What happened first?",
    "The panel lit after the siren sounded. Which happened first, the door closed or the panel lit?",
    THREAD + " What happened first? Put that on the team calendar.",
])
def test_a_claim_or_missing_timeline_reference_cannot_create_an_event(prompt):
    assert asked_of_event_order(prompt) is None


def test_the_whole_reader_keeps_the_precedence_premises():
    from core.cognition.settled_from_the_words import EVENT_ORDER, settled_parts

    reading, = settled_parts(THREAD + " What happened first?", [EVENT_ORDER])
    assert reading.answer == "the door opened" and len(reading.premises) == 3


@pytest.mark.parametrize("wording", [
    "The reset occurred after the power check. The handoff happened after the reset. The briefing happened. "
    "Which positions could the reset occupy?",
    "What ranks can the reset have? The briefing happened. Before the handoff, the reset occurred. "
    "The power check happened before the reset.",
])
def test_a_grammatical_rank_question_preserves_unordered_events(wording):
    reading = asked_of_event_order(wording)
    assert reading is not None and reading.resolved and "2 through 3" in reading.answers[0][1]
    evidence = reading.certificate
    assert evidence["must_precede"] == ["power check"] and evidence["must_follow"] == ["handoff"]
    assert evidence["earliest_order"][1] == "reset" and evidence["latest_order"][2] == "reset"


def test_a_partial_order_keeps_two_source_backed_counterfactuals():
    wording = "The drum sounded before the light dimmed. The door opened. Which happened first, the drum sounded or the door opened?"
    reading = asked_of_event_order(wording)
    assert reading is not None and not reading.resolved
    trials = reading.certificate["trials"]
    assert all(trial["order"].index(trial["before"]) < trial["order"].index(trial["after"]) for trial in trials)
    assert all(trial["order"].index("drum sound") < trial["order"].index("light dim") for trial in trials)
    assert len(reading.certificate["premises"]) == 2


@pytest.mark.parametrize("first, second", [
    ("crating", "drying"), ("laminating", "sanding"),
])
def test_a_named_activity_gets_its_role_from_the_clause_that_asserts_it(first, second):
    text = (f"The {first} happened after the {second}. Before the transport, the audit happened. "
            "The briefing happened. How many valid orders are there?")
    reading = asked_of_event_order(text)
    assert reading is not None and reading.answers[0][1] == "30 orders."
    assert reading.certificate["independent_groups"] == [["audit", "transport"], ["briefing"], sorted([first, second])]


@pytest.mark.parametrize("text, subject, verb, obj", [
    ("Which documents can the clerk inspect?", "the clerk", "inspect", ("document",)),
    ("What materials could the painter mix?", "the painter", "mix", ("material",)),
    ("Which frequency bands can the detector compare?", "the detector", "compare", ("frequency", "band")),
])
def test_fronted_roles_are_reusable_beyond_temporal_questions(text, subject, verb, obj):
    from core.language.fronted_object_question import fronted_object_question

    frame = fronted_object_question(text)
    assert frame is not None and (frame.subject, frame.verb, frame.object_lemmas) == (subject, verb, obj)
