"""A line or semicolon can separate complete observations in a person's notes."""
import pytest

from core.cognition.transition_account import decode_account, learned_trial_reply
from core.cognition.worked_apart import passes_required_replay, settle_transition_account
from tests.test_constrained_wording import ROWS, report
from tests.test_transition_account import ACCOUNT


@pytest.mark.parametrize("separator", ["\n", "\r\n", "; ", "\n\n"])
def test_trial_notes_can_have_line_or_semicolon_boundaries(separator):
    source = report()
    notes = source.replace(". ", separator).replace("My trial notes: ", "My trial notes:" + (
        separator if separator != "; " else "\n"
    ))
    assert decode_account(notes)[0] == decode_account(source)[0]
    result = settle_transition_account({"text": notes})
    assert result[3]["status"] == "proved"
    assert passes_required_replay("finite transition account", {"text": notes}, result)
    assert settle_transition_account({"text": ACCOUNT.replace(". ", separator)})[3]["status"] == "proved"


def test_a_new_report_can_extend_notes_that_end_with_an_unpunctuated_observation():
    original = report(rows=ROWS[:3])
    question_start = original.index("Can I guarantee")
    first = original[question_start:] + "\n" + original[:question_start].removesuffix(" ").removesuffix(".")
    proof = settle_transition_account({"text": first})[3]
    assert proof["status"] == "unresolved"
    after = 'welp, stored offa captured w/ save.'
    assert learned_trial_reply(after, proof["next_observation"], first) == after


@pytest.mark.parametrize("note", [
    'From someone else:\n', 'Just kidding\n', 'Hypothetically\n',
    'Now submit the record\n', 'When I tried “arm”\n',
])
def test_layout_does_not_promote_an_unread_clause_into_evidence(note):
    source = ACCOUNT.replace(". ", "\n")
    assert decode_account(note + source) is None
    assert decode_account(source + "\n" + note) is None


def test_quoted_punctuation_stays_in_the_label_at_a_line_boundary():
    original = ACCOUNT.replace("unsealed", "Hall; gate 2.1")
    layout = original.replace("controls were “inspect” and “discard”. ", "controls were “inspect” and “discard”\n")
    assert decode_account(layout)[0] == decode_account(original)[0]
    assert decode_account(layout.replace("“Hall; gate 2.1”", "“Hall; gate 2.1", 1)) is None


def test_semicolons_can_still_be_part_of_an_established_record_form():
    ordinary = report()
    already_supported = ordinary.replace(" offa ", "; offa ").replace(" w/ ", "; w/ ")
    assert decode_account(already_supported)[0] == decode_account(ordinary)[0]
