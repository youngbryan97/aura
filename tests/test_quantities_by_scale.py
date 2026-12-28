"""The same grounded magnitudes cross the chat and tool boundaries."""
from fractions import Fraction

import pytest

from core.cognition.measured_equations import asked_in_units
from core.cognition.quantities_by_scale import projection
from core.cognition.settled_from_the_words import AMOUNTS, asks_nothing_else, settled_parts
from interface.routes import chat_request_reading as route
from tools.replay_fresh_set import made_up

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("text, result, scale", [
    ("How many meters is 1.5 km?", 1500, "meter"),
    ("How many seconds in 1 day?", 86400, "second"),
    ("How many grams is $8/3$ kilograms?", Fraction(8000, 3), "gram"),
    ("How many seconds is $2+5$ minutes?", 420, "second"),
    ("How many days are in 72 hours?", 3, "day"),
    ("What is 3 km in meters?", 3000, "meter"),
    ("The lead is 4.5 km. How many meters is the lead?", 4500, "meter"),
    ("The interval is 5 hours. The delay is the interval. How many minutes is the delay?", 300, "minute"),
    ("The delay is the interval. The interval is 5 hours. How many minutes is the delay?", 300, "minute"),
    ("The delay is 27 hours. How many minutes is that?", 1620, "minute"),
])
def test_quantity_and_grounded_names_reach_chat(text, result, scale):
    proof = projection(text)
    assert proof and (proof.value, proof.unit) == (result, scale)
    for word in (proof.existing, proof.requested):
        assert word.value == text[slice(*word.at)]
    assert asked_in_units(text).answers == (((0, len(text)), f"{result} {scale}."),)


def test_end_to_end_reply_consumes_the_premise():
    text = "The lead is 4.5 km. How many meters is the lead?"
    parts = settled_parts(text)
    assert [p.producer for p in parts] == [AMOUNTS.producer]
    assert asks_nothing_else(text, parts)
    assert "4500 meter" in parts[0].answer


@pytest.mark.parametrize("text", [
    "The width is 3 meters. How many centimeters is the height?",
    "The large box is 3 meters. How many centimeters is the box?",
    "The width is almost 3 meters. How many centimeters is the width?",
    "The width is the length. How many centimeters is 3 meters?",
    "The lead was 4.5 km. How many meters is the lead?",
    "The delay is not 4 hours. How many minutes is the delay?",
    "The delay is 4 hours. The length is 6 meters. How many minutes is that?",
    "What is 2 kg in seconds?",
    "How many hours are in 12 business days?",
    "How many seconds are in 12 hours per day?",
    "How many minutes is 1 hour if rounded to 2 decimal places?",
    "How many grams is $x-x+7$ kg?",
    "How many meters is 5 kg or 2 km?",
    "How many grams is 5 kg after drying?",
    'They wrote "How many days are in 72 hours?"',
])
def test_no_partial_consumption(text):
    assert projection(text) is None


def _form(name, *, patient="measurement", actor="convert"):
    return made_up(dict(name=name, wanted=f"Someone wants to {actor} a {patient} from one unit into another unit.", inputs={
        "q": dict(kind="words", question="Which unit should the measurement be converted into?", needed=True),
        "x": dict(kind="number", question="What numeric measurement should be converted?", needed=True),
        "f": dict(kind="words", question="Which unit is the measurement currently in?", needed=True),
        "p": dict(kind="whole number", question="How many decimal places should the result keep?", needed=False),
    }))


@pytest.fixture
def registry(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a recognized scale request reached the learned pointer")

    monkeypatch.setattr(route, "parts_of", forbidden)
    return {"opaque": _form("opaque")}


@pytest.mark.parametrize("text, value, origin, target", [
    ("Convert 4.2 bar to psi.", 4.2, "bar", "psi"),
    ("Could you convert 5.6 meters into inches?", 5.6, "meters", "inches"),
    ("Convert $2+5$ hours to minutes.", 7, "hours", "minutes"),
    ("The delay is 5 hours. Convert the delay to minutes.", 5, "hours", "minutes"),
    ("Convert 8 grams into kilograms.", 8, "grams", "kilograms"),
])
def test_unseen_form_receives_original_inputs_not_the_result(text, value, origin, target, registry):
    (operation,), files, questions = route.read_in_any_words(text, registry)
    assert not files and not questions and operation.name == "opaque"
    assert operation.effect_scope == "read_only" and not operation.pending
    assert {k: v for k, v in operation.arguments.items() if v is not None} == {"q": target, "x": value, "f": origin}


@pytest.mark.parametrize("text", [
    "Convert 5 meters into grams.",
    "Convert 5 meters to inches or yards.",
    "Convert 5 meters to feet per second.",
    "Convert 5 meters to inches with 4 decimal places.",
    "Convert 5 meters or 12 meters into inches.",
    "Convert 5 meters.",
    "The height is 5 meters. Convert the width into inches.",
])
def test_closed_world_of_one_form_must_cover_the_request(text, registry):
    assert route.read_in_any_words(text, registry) is None


def test_multiple_registrations_cannot_win_by_order(registry):
    registry["other"] = _form("other")
    assert route.read_in_any_words("Convert 4 kg to grams.", registry) is None


def test_unrelated_goal_is_insufficient(monkeypatch):
    monkeypatch.setattr(route, "parts_of", lambda *args: ())
    for decoy in (_form("d", patient="ticket"), _form("d", actor="file")):
        assert route.read_in_any_words("Convert 4 kg to grams.", {"d": decoy}) is None


@pytest.mark.parametrize("text", [
    "Don't convert 1 kg to grams.", "Ask them to convert 1 kg to grams.",
    'She said "Convert 1 kg to grams."', "What if I convert 1 kg to grams?",
    "Could she convert 1 kg to grams?", "The target is 1 kg. Convert that to grams.",
])
def test_reference_and_action_authority_are_separate(text):
    assert projection(text, predicate="convert") is None
