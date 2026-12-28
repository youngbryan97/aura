"""Exercise source-to-form binding with new registrations and no span proposals."""
from __future__ import annotations

import pytest

from core.cognition.declared_request import declared_parts
from core.cognition.reading_a_request import tools_that_say
from interface.routes import chat_request_reading as route
from tools.replay_fresh_set import made_up

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def _new(name, goal, fields):
    return made_up(dict(name=name, wanted=goal, inputs={
        field: dict(kind=kind, question=q, needed=True) for field, (kind, q) in fields.items()
    }))


@pytest.fixture
def catalog(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a complete or contested reading reached the learned pointer")

    monkeypatch.setattr(route, "parts_of", forbidden)
    return {
        "f7": _new("f7", "Someone wants a sample batch inspected.", {
            "g": ("whole number", "How many vials?"),
            "z": ("whole number", "How many trays?"),
        }),
        "r5": _new("r5", "Someone wants to review samples.", {
            "n": ("whole number", "How many samples should be reviewed?"),
        }),
        "s9": _new("s9", "Someone wants to review a sample batch.", {
            "j": ("words", "Which batch code?"),
            "b": ("whole number", "How many trays?"),
        }),
    }


@pytest.mark.parametrize("text, name, inputs", [
    ("Inspect a sample batch with 5 trays and 3 vials.", "f7", {"g": 3, "z": 5}),
    ("Could you inspect the sample batch with 3 vials and 5 trays?", "f7", {"g": 3, "z": 5}),
    ("Inspect the sample batch with $2+5$ trays and 3 vials.", "f7", {"g": 3, "z": 7}),
    ("Could you review $2+5$ samples?", "r5", {"n": 7}),
    ('Review the sample batch with batch code "red" and 5 trays.', "s9", {"j": "red", "b": 5}),
    ('The batch code is "red". Review the sample batch. Trays: 5.', "s9", {"j": "red", "b": 5}),
    ('Review the sample batch. Trays = 5. "red" is the batch code.', "s9", {"j": "red", "b": 5}),
    ('Vials: 3. Trays: $2+3$. Could you inspect the sample batch?', "f7", {"g": 3, "z": 5}),
    ('Trays: 5. Review a sample batch. Batch code: "v.2? ok".', "s9", {"j": "v.2? ok", "b": 5}),
])
def test_unknown_nullable_forms_reach_the_checked_route_without_a_pointer(catalog, text, name, inputs):
    (request,) = route.all_in_any_words(text, catalog)
    assert request.at == (0, len(text))
    (operation,), _, _ = request.readings
    assert operation.name == name and operation.arguments == inputs
    assert operation.effect_scope == "read_only"


@pytest.mark.parametrize("text, missing", [
    ("Inspect the sample batch with 5 trays.", {"g"}),
    ("Review $5/2$ samples.", {"n"}),
])
def test_required_by_the_goal_stays_required_even_with_a_schema_default(catalog, text, missing):
    readings = route.read_in_any_words(text, catalog)
    (operation,), _, _ = readings
    assert operation.arguments is None and operation.pending.missing == missing


def test_competing_goals_cannot_be_chosen_by_registration_order(catalog):
    catalog["other"] = catalog["r5"]
    assert route.read_in_any_words("Review 4 samples.", catalog) is None


@pytest.mark.parametrize("text", [
    "Inspect a sample batch with 5 trays and 7 trays.",
    "Inspect a sample batch with 5 trays or 7 trays.",
    "Inspect a sample batch with 5 trays and 3 unknowns.",
    'Review the sample batch. Batch code: "red". Trays: 5. Trays: 6.',
    'Review the sample batch. The batch code was "red". Trays: 5.',
    'Review the sample batch. The batch code could be "red". Trays: 5.',
    'Review the sample batch. Is the batch code "red"? Trays: 5.',
])
def test_competing_or_unowned_inputs_do_not_fall_through_to_span_ranking(catalog, text):
    assert route.read_in_any_words(text, catalog) is None


@pytest.mark.parametrize("text", [
    "Do not review 4 samples.",
    'She said "Review 4 samples."',
    "If I give the signal, review 4 samples.",
    "Is John going to review 4 samples?",
    "Review 4 samples and erase the results.",
])
def test_only_complete_directives_are_eligible(catalog, text):
    parts = declared_parts(text, tools_that_say(catalog.items()), lambda name: name in catalog)
    assert not parts or all(part.read is None for part in parts)


def test_effects_are_out_of_scope_for_declared_readings(catalog):
    assert declared_parts("Review 4 samples.", tools_that_say(catalog.items()), lambda name: name == "f7") is None


@pytest.mark.parametrize("field", [
    "How many samples should be skipped?",
    "How many samples per tray?",
    "How many samples should be reviewed first?",
    "How many samples should not be reviewed?",
    "How many spare samples should be reviewed?",
])
def test_the_count_is_bound_to_the_whole_predicate(catalog, field):
    catalog["r5"].input_model.asked_for["n"] = field
    assert route.read_in_any_words("Review 4 samples.", catalog) is None


def test_mixed_effects_never_take_the_read_only_branch(catalog, monkeypatch):
    catalog["r5"].ACTION_EFFECT_SCOPES = {"default": "external_write"}
    monkeypatch.setattr(route, "parts_of", lambda *args: ())
    assert route.read_in_any_words("Review 4 samples.", catalog) is None
