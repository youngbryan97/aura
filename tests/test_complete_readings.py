"""The spelling channel supplies candidates. Only the full grammar can select one."""
from copy import deepcopy

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.measured_equations import asked_in_units
from core.language.complete_readings import Revision, complete_reading, revised_text

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("text,expected", [
    ("What is the prodcut of 13 and 7?", "91"),
    ("Find the diference between 31 and 12.", "19"),
    ("What is the avreage of 5 and 9?", "7"),
    ("What is the largets prime factor of 77?", "11"),
    ("What is the area of a cirlce of radius 3?", r"9 \pi"),
    ("A rectangle has length 4 and widht 8. What is its area?", "32"),
    ("How many positive integres less than 45 are multiples of 6?", "7"),
    ("How many solutinos does $x^2=4$ have?", "2"),
    ("Waht is $6+4$?", "10"),
    ("Well, what is the prodcut of 4 and 7, sorry, 9?", "36"),
    ("What is the sqaure of the prodcut of 3 and 4?", "144"),
    ("Given $x=4$, caluclate $x^2$.", "16"),
])
def test_full_reading_keeps_source_coordinates(text, expected):
    packet = read_mathematics(text)
    assert packet and packet["edits"] and binds_to_its_words(packet)
    edited = revised_text(text, [Revision(**e) for e in packet["edits"]])
    assert read_mathematics(edited)["sentences"] == packet["sentences"]
    question, answer, how = work_out_mathematics(packet)
    assert (question, answer) == (text, expected)
    assert all(text[e["start"]:e["stop"]] in how for e in packet["edits"] if e["replacement"])


def test_the_same_edit_is_replayed_for_every_occurrence():
    text = "What is the prodcut of 4 and 7? What is the prodcut of 3 and 6?"
    packet = read_mathematics(text)
    assert packet and len(packet["edits"]) == 2
    assert work_out_mathematics(packet)[1] == "1. 28\n2. 18"


def test_host_without_a_dictionary_replays_grammar_supported_repairs(monkeypatch):
    from core.language import complete_readings as channel

    monkeypatch.setattr(channel, "has_system_word_list", lambda: False)
    monkeypatch.setattr(channel, "is_a_word", lambda _: False)
    channel._alternatives.cache_clear()
    try:
        for question, wanted in [
            ("What is the prodcut of 13 and 7?", "91"),
            ("Find the diference between 31 and 12.", "19"),
            ("What is the avreage of 5 and 9?", "7"),
            ("Waht is $6+4$?", "10"),
        ]:
            packet = read_mathematics(question)
            assert packet and binds_to_its_words(packet)
            assert work_out_mathematics(packet)[1] == wanted
        assert read_mathematics("What is the prodcut of fvie and 6?") is None
    finally:
        channel._alternatives.cache_clear()


def test_distinct_complete_reconstructions_are_ambiguous_even_with_matching_results(monkeypatch):
    from core.language import complete_readings as channel

    monkeypatch.setattr(channel, "_alternatives", lambda word: ("wood", "wool"))
    assert complete_reading("woot", lambda s: 1 if s in {"wool", "wood"} else None) is None
    assert complete_reading("woot", lambda s: 2 if s == "wood" else None) == (2, (Revision(0, 4, "wood"),))
    assert complete_reading("woot", lambda s: 3) == (3, ())
    assert complete_reading("woot", lambda s: 1 if s == "wood" else None, protected=((1, 3),)) is None
    monkeypatch.setattr(channel, "_alternatives", lambda word: tuple(map(str, range(16))))
    assert complete_reading("woot", lambda s: 1 if s == "0" else None) is None


@pytest.mark.parametrize("text", [
    "Never caluclate $5+4$.", "What is the prodcut of fvie and 6?",
    "What is the prodcut of 3 and 5? Also send it.", "What is the product of 2 and 3? Don't do it.",
    "What is the prodcut of 2 and 3 or 4?", "What is the prodcut of 4 and 7, sorry, 9.5?",
    "What is the prodcut of 2 and 3, sorry, 6/7?", "What is the prodcut of 3 and 4 in a poem?",
    "What is the price of a Prodcut?", "What is the prodcut of 3 and $4, sorry, 6$?",
    "What is the product of 3 and $4, sorry, 6$?",
    "Can you explain the word ‘prodcut’?", "What is the producer of 13 and 7?",
    "What is the product of 8 meters and 3 meters in meters?",
    "What is the prodcut of 8 meters and 3 meters in meters?",
])
def test_never_repair_data_or_turn_an_unread_request_into_a_bare_number(text):
    assert read_mathematics(text) is None


def test_corrupting_a_revision_or_its_parse_loses_the_binding():
    packet = read_mathematics("What is the prodcut of 2 and 5?")
    assert packet and binds_to_its_words(packet)
    for field, wrong in (("replacement", "sum"), ("stop", 20), ("start", 13)):
        changed = deepcopy(packet)
        changed["edits"][0][field] = wrong
        assert not binds_to_its_words(changed)
    assert not binds_to_its_words({**packet, "edits": []})
    assert not binds_to_its_words({**packet, "text": "What is the prodcut of 3 and 5?"})
    assert not binds_to_its_words({**packet, "text": "What is the product of 2 and 5?"})


def test_references_and_spoken_revisions_compose_but_do_not_share_operators():
    question = "Well, what is the prodcut of 4 and 7, sorry, 9? The sum? And of 2 and 5?"
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == "1. 36\n2. 13\n3. 7"


@pytest.mark.parametrize("text, expected", [
    ("What is the prodcut of 12 newtons and 800 millimeters in J?", "48/5 J."),
    ("If $x=5$ m and $y=5$ s, what is the raito of $x$ to $y$ in m/s?", "1 m/s."),
    ("If $y=600$ cm and $x=8$ m, what is the sum of the sqaures of $x$ and $y$ in m^2?", "100 m^2."),
    ("What is the prodcut of 12 newttons and 800 millimeters in J?", None),
    ("What is the prodcut of 2 meters and 8 meters in seconds?", None),
    ("What is the prodcut of 2 meters and 8 meters in meters?", None),
    ("What is the sum of 2 meters and 8 meters in meterrs?", None),
])
def test_unit_projection_is_checked_separately(text, expected):
    result = asked_in_units(text)
    assert (result.answers if result else None) == ((((0, len(text)), expected),) if expected else None)


@pytest.mark.asyncio
async def test_native_proof_is_bound_to_the_original_question():
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, read_native_request, work_out_native_problem

    text = "What is the prodcut of 13 and 7?"
    request = read_native_request(text, of_a_whole_field=True)
    assert request
    result = await work_out_native_problem(request, within_s=10, max_chars=OBSERVED_PROBLEM_CHARS)
    assert result and result.complete and result.backend == "mathematics in words"
    assert "91" in result.text and "prodcut" in result.text
