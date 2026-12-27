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
