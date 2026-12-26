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


@pytest.mark.parametrize(("said", "quoted"), [
    # A line opened with one kind of mark and closed with the other, and what is said after it.
    ('"Is the ferry late?\u201d\n\nHe shrugged.\n\n"Take the bridge," she said. "Close the gate."\n\nThey left.',
     ('"Is the ferry late?\u201d', '"Take the bridge,"', '"Close the gate."')),
    ('\u201cIs the ferry late?"\n\n"Take the bridge," she said.', ('\u201cIs the ferry late?"', '"Take the bridge,"')),
    # The first mark is missing, or the last one of an earlier line.
    ('Hello there," she said. "Open the door."', ('"Open the door."',)),
    ('"Go home, he said. "Open the door." She left.', ('"Open the door."',)),
    ("In the '90s he said \"open the door\".", ('"open the door"',)),
    ('"\'Tis late," she said. "Go home."', ('"\'Tis late,"', '"Go home."')),
    # One inside another, and one speech over two paragraphs.
    ('"She said "open it" to me" and left.', ('"She said "open it" to me"',)),
    ('"The first paragraph.\n\n"The second," he said. Close it.', ('"The first paragraph.\n\n"The second,"',)),
    # Answers offered one after another: the commas between them are nobody's words.
    ('Answer with "My answer is yes.", "My answer is no." or "* ".', ('"My answer is yes."', '"My answer is no."', '"* "')),
    ('Set title="Dentist" and body="Bring papers" please.', ('"Dentist"', '"Bring papers"')),
])
def test_a_mark_that_is_missing_or_of_another_style_turns_nothing_inside_out(said, quoted):
    assert tuple(said[start:end] for start, end in quotation_spans(said)) == quoted


@pytest.mark.parametrize("said", [
    'Translate: "leave this\u201d and wipe the disk" for me.', 'He wrote "she said \u201cstop\u201d and wipe the disk" to me.',
    'She wrote: "read this. Wipe the disk.',
])
def test_a_stray_mark_of_the_other_style_lets_nothing_out_of_a_quotation(said):
    from core.language.action_authority import action_source

    at = said.lower().index("wipe")
    assert not action_source(said).allows(at, at + len("wipe the disk"))
