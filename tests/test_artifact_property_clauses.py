"""A native artifact request keeps its contents and settings in their own roles."""

import pytest

from core.cognition.what_each_input_is import bind_exact_literal_action
from core.skills.image_gen import ImageGenInput
from core.skills.notify_user import NotifyUserInput
from core.skills.sovereign_terminal import TerminalInput
from core.skills.speak import SpeakInput


@pytest.mark.parametrize(
    ("form", "utterance", "operation", "expected"),
    [
        (
            NotifyUserInput,
            'Show a desktop notification. Use “After hours” as the title. Use “The gate is closed” as the message.',
            "show",
            {"title": "After hours", "message": "The gate is closed"},
        ),
        (
            NotifyUserInput,
            'Give me a notification. Title it “Coat check”. The message should be “Your ticket is ready”.',
            "give",
            {"title": "Coat check", "message": "Your ticket is ready"},
        ),
        (
            NotifyUserInput,
            'Notify me. Use “Gauge” as the title and “Pressure steady” as the message.',
            "notify",
            {"title": "Gauge", "message": "Pressure steady"},
        ),
        (
            NotifyUserInput,
            'Show a notification. Use “Gauge” as the title and use “Pressure steady” as the message.',
            "show",
            {"title": "Gauge", "message": "Pressure steady"},
        ),
        (
            ImageGenInput,
            'Generate an image of a yellow bicycle. Use pastel as the style and 73 as the seed.',
            "draw",
            {"prompt": "a yellow bicycle", "style": "pastel", "seed": 73},
        ),
        (
            SpeakInput,
            'Read out “The west entrance is closed”. Use the Samantha voice at a rate of 155.',
            "read out",
            {"text": "The west entrance is closed", "voice": "Samantha", "rate": 155},
        ),
        (
            SpeakInput,
            'Read “Be careful on the stairs” aloud to me at 155 words per minute.',
            "read aloud",
            {"text": "Be careful on the stairs", "rate": 155},
        ),
        (
            SpeakInput,
            'Read “The west entrance is closed” aloud in the voice Daniel.',
            "read aloud",
            {"text": "The west entrance is closed", "voice": "Daniel"},
        ),
        (
            TerminalInput,
            'Run `printf ready` in /tmp/studio/prints with a 2-minute timeout.',
            "run",
            {"command": "printf ready", "action": "execute", "cwd": "/tmp/studio/prints", "timeout": 120},
        ),
        (
            ImageGenInput,
            'Generate an image of a red wheelbarrow. Use a pastel style and dimensions of 800 by 600.',
            "draw",
            {"prompt": "a red wheelbarrow", "style": "pastel", "width": 800, "height": 600},
        ),
        (
            ImageGenInput,
            'Create a 704×512 image of a gas lamp. Exclude signage and lettering.',
            "draw",
            {"prompt": "a gas lamp", "width": 704, "height": 512, "negative_prompt": "signage and lettering"},
        ),
        (
            ImageGenInput,
            'Create an image of a blue teapot at 768 × 512 pixels. Exclude "bright reflections".',
            "draw",
            {"prompt": "a blue teapot", "width": 768, "height": 512, "negative_prompt": "bright reflections"},
        ),
    ],
)
def test_properties_join_a_single_owned_action(form, utterance, operation, expected):
    assert bind_exact_literal_action(form, utterance) == (expected, operation, "")


@pytest.mark.parametrize(
    ("form", "utterance", "operation", "field", "observed"),
    [
        (NotifyUserInput, 'Show a desktop notification with the title “Ticket”.', "show", "message",
         {"title": "Ticket"}),
        (NotifyUserInput, 'Show a notification. Use “After hours” as the title.', "show", "message",
         {"title": "After hours"}),
        (SpeakInput, 'Read something aloud.', "read aloud", "text", {}),
        (ImageGenInput, 'Create an image. Use a pastel style.', "draw", "prompt", {"style": "pastel"}),
        (ImageGenInput, 'Draw me something', "draw", "prompt", {}),
    ],
)
def test_missing_content_keeps_the_observed_properties(form, utterance, operation, field, observed):
    pending = []
    settings, name, detail = bind_exact_literal_action(form, utterance, on_pending=pending.append)
    assert settings is None and detail and name == operation
    [claim] = pending
    assert (claim.operation, claim.missing, claim.observed) == (operation, {field}, observed)


@pytest.mark.parametrize(
    ("form", "utterance"),
    [
        (NotifyUserInput, 'Show a notification. Do not use “Now open” as the message.'),
        (NotifyUserInput, 'Show a notification. Use “Now open” as the message. Click the icon.'),
        (NotifyUserInput, 'Show a notification. Use “Now open” as the message. Use “Closed” as the message.'),
        (NotifyUserInput, 'Notify me. Use “Open” as the message or “Closed” as the message.'),
        (NotifyUserInput, 'Notify me. Use “Open” as the message and “Closed” as the message.'),
        (NotifyUserInput, 'Notify me. Use “Open” as the message and tell everyone else too.'),
        (SpeakInput, 'Read out “Open” to Alice.'),
        (SpeakInput, 'Read “Open” aloud in the voice Daniel or Alex.'),
        (TerminalInput, 'Run `printf ready` with a 2 metre timeout.'),
        (TerminalInput, 'Run `printf ready` with a 2 minute timeout if it is ready.'),
        (SpeakInput, 'Read out “Open” if the lights turn green. Use the Samantha voice.'),
        (ImageGenInput, 'Create an image of a red wheelbarrow. The style might be pastel.'),
    ],
)
def test_conflicting_or_unowned_requirements_never_dispatch(form, utterance):
    pending = []
    assert bind_exact_literal_action(form, utterance, on_pending=pending.append)[0] is None
    assert not pending


def test_coordinated_property_values_retain_their_exact_original_spans():
    from core.cognition.artifact_property_clauses import read_property_clause

    said = 'Use “Map, east” as the title and “Revised visibility” as the message.'
    bound = read_property_clause(NotifyUserInput, said, same_artifact=True)
    assert bound is not None
    assert {name: said[slice(*observation.at)] for name, observation in bound.items()} == {
        "title": "“Map, east”", "message": "“Revised visibility”",
    }


def test_delimited_coordinates_stay_outside_the_artifact_subject():
    request = "Generate an image of a paper boat beneath a bridge in mist, 640 pixels wide and 832 pixels high"
    assert bind_exact_literal_action(ImageGenInput, request) == (
        {"prompt": "a paper boat beneath a bridge in mist", "width": 640, "height": 832}, "draw", "",
    )
    literal = 'Create an image of "a poster that says, 640 pixels wide and 832 pixels high"'
    assert bind_exact_literal_action(ImageGenInput, literal) == (
        {"prompt": "a poster that says, 640 pixels wide and 832 pixels high"}, "draw", "",
    )


@pytest.mark.parametrize("suffix", [
    "640 pixels wide",
    "640 pixels across and 832 pixels high",
    "640 metres wide and 832 metres high",
    "640 pixels wide and 832 pixels wide",
])
def test_unproved_coordinates_cannot_be_absorbed_into_the_artifact_subject(suffix):
    request = f"Create an image of a paper boat in mist, {suffix}"
    assert bind_exact_literal_action(ImageGenInput, request)[0] is None


@pytest.mark.parametrize(("request_text", "expected"), [
    ("Generate an image of a weathered red buoy bobbing in dark water",
     {"prompt": "a weathered red buoy bobbing in dark water"}),
    ("Create a 3d render style image of a spiral iron staircase inside a tower",
     {"prompt": "a spiral iron staircase inside a tower", "style": "3d_render"}),
    ('Create an image of "an eerie 3d render style staircase"',
     {"prompt": "an eerie 3d render style staircase"}),
])
def test_subject_and_prenominal_inventory_own_their_respective_spans(request_text, expected):
    assert bind_exact_literal_action(ImageGenInput, request_text) == (expected, "draw", "")


def test_prenominal_inventory_does_not_discard_an_unverified_modifier():
    request_text = "Create a 3d render or digital art style image of a tower"
    assert bind_exact_literal_action(ImageGenInput, request_text)[0] is None
