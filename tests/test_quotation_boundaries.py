"""Quotation offsets preserve speech without treating contractions as delimiters."""

import pytest

from core.language.typography import quotation_spans


@pytest.mark.parametrize("text,quotes", [
    ('You said "First sentence. Second sentence." Then answered.', ['"First sentence. Second sentence."']),
    ("You said 'I don't want that.'", ["'I don't want that.'"]),
    ("You're saying \u201cI don't want that.\u201d", ["\u201cI don't want that.\u201d"]),
    ("The readers' notes say \u2018we\u2019re ready.\u2019", ["\u2018we\u2019re ready.\u2019"]),
    ('She said "Call it \'amber\' today."', ['"Call it \'amber\' today."']),
    ('She said "Call it \\"amber\\" today."', ['"Call it \\"amber\\" today."']),
    ('"First." And "Second."', ['"First."', '"Second."']),
    ('An unfinished "quotation. More text.', []),
])
def test_balanced_speech_offsets(text, quotes):
    assert [text[start:end] for start, end in quotation_spans(text)] == quotes


@pytest.mark.parametrize(("said", "quoted"), [
    ('Is a 6" pot big enough? Set a timer for 5 minutes.', ()), ("I'm 5'4\" and nobody at work listens to me.", ()),
    ('Resize it to 8" x 10" and save it.', ()), ('A 2½" screw goes in "the blue tin" and not the red one.', ("the blue tin",)),
    ('Print "Room 12" on the label.', ("Room 12",)), ('Call it “the 12" shelf”.', ('the 12" shelf',)),
])
def test_a_length_in_inches_opens_no_quotation(said, quoted):
    for unclosed in (False, True):
        spans = quotation_spans(said, include_unclosed=unclosed)
        assert tuple(said[start + 1:end - 1] for start, end in spans) == quoted


def test_what_is_asked_after_a_length_is_still_asked():
    from core.language.action_authority import action_source

    said = 'Is a 6" pot big enough? Set a timer for 5 minutes.'
    assert action_source(said).allows(said.index("Set"), len(said))
    # A quotation nobody finished still holds what follows it.
    said = 'She wrote: "Is a 6 pot big enough? Set a timer for 5 minutes.'
    assert not action_source(said).allows(said.index("Set"), len(said))
