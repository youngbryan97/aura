"""Acquire relations whose names are supplied only by this conversation."""
import json

import pytest

from core.cognition.native_problem import read_native_request
from core.cognition.observation_prediction import (
    continue_observations,
    measurement_reply,
    predict_from_observations,
)
from core.cognition.worked_apart import passes_required_replay
from core.learning.observation_pairs import read_pairs


def report(verb="velk"):
    return (
        f"Hey, I tried the new spindle. Put in 3 and it {verb}ed 6, then 8 {verb}ed 16, "
        f"it {verb}ed -8 from -4. 0 {verb}ed 0 and 1 {verb}ed 2. "
        f"Any idea what it’ll {verb} if I put in 11?"
    )


@pytest.mark.parametrize("verb", ["velk", "flash", "dremp", "norch"])
def test_source_predicate_identifies_a_role_without_naming_an_operation(verb):
    text = report(verb)
    task = json.loads(read_native_request(text))
    assert task["backend"] == "prediction from observations"
    answer = predict_from_observations(task["inputs"])
    evidence = answer[3]
    assert evidence["status"] == "proved" and evidence["result"] == 22
    reading = evidence["reading"]
    assert reading["observed_predicate"] == verb
    assert reading["cases"] == [[3, 6], [8, 16], [-4, -8], [0, 0], [1, 2]]
    assert [[int(text[a:b]) for a, b in row] for row in reading["value_spans"]] == reading["cases"]
    assert passes_required_replay(task["backend"], task["inputs"], answer)
    reading["observed_predicate"] = "fitted"
    assert not passes_required_replay(task["backend"], task["inputs"], answer)


def test_familiar_predicate_still_requires_the_observed_action():
    text = report("print").replace("Any idea what it’ll", "What will it")
    assert read_pairs(text, asking=True, max_rows=23).relation == "print"
    with pytest.raises(ValueError):
        read_pairs(text.replace("Put in 3 and it", "3"), asking=True, max_rows=23)


def test_identical_words_allow_different_computations_and_a_revision():
    text = report().replace("velked 6", "velked 9").replace("velked 16", "velked 64")
    text = text.replace("velked -8", "velked 16").replace("velked 2", "velked 1")
    assert predict_from_observations({"text": text})[3]["result"] == 121
    changed = continue_observations(text, "What if the input were -9?", allow_input_revision=True)
    assert changed == text.replace("11?", "-9?")
    assert predict_from_observations({"text": changed})[3]["result"] == 81


def test_ellipsis_can_coexist_with_a_list_and_a_correction():
    text = (
        "I tested the array. [8,2,7] broffed [7,2,8]. [1,4] broffed [4,1]. "
        "It broffed [2,1,3,4] for [4,3,1,2]. [7,-5,1] broffed [1,-5,7]. "
        "What will it broff for [-3, 8, 9, sorry, I meant 2]?"
    )
    proof = predict_from_observations({"text": text})[3]
    assert proof["status"] == "proved" and proof["result"] == [2, 8, -3]
    assert proof["reading"]["repairs"]


CONVERSION = (
    "The riveter narps -4 to 16 and 0 to 0. It narps 3 to 9 and 5 to 25. "
    "What does it narp -7 to?"
)
ACTION = (
    "When I plisken 5, I get 25. I saw 4 when I pliskened 2, "
    "16 when I pliskened -4 and 0 when I pliskened 0. What should I get if I plisken -6?"
)
LIST_CONVERSION = (
    "My sorter wuddles [2, 6, 1] into [1, 6, 2] and [4,-6] into [-6,4]. "
    "It also wuddles [3,3,8] into [8,3,3] and [8,5,1] into [1,5,8]. "
    "What list does it produce when it wuddles [4, -1, 7, 1]?"
)


@pytest.mark.parametrize("words, expected", [(CONVERSION, 49), (ACTION, 36), (LIST_CONVERSION, [1, 7, -1, 4])])
def test_observations_can_use_conversion_or_conditional_argument_order(words, expected):
    request = json.loads(read_native_request(words))
    reply = predict_from_observations(request["inputs"])
    proof = reply[3]
    assert proof["status"] == "proved" and proof["result"] == expected
    assert passes_required_replay(request["backend"], request["inputs"], reply)


@pytest.mark.parametrize("words", [
    CONVERSION.replace("and 0 to 0.", ". 0 to 0."),
    CONVERSION.replace("It narps", "The lathe narps"),
    CONVERSION.replace("3 to 9", "3 into 9"),
    CONVERSION.replace("does it narp", "does it etch"),
    ACTION.replace("16 when I pliskened", "16 when I sorted"),
    ACTION.replace("I saw 4", "I expected 4"),
    ACTION.replace("16 when I pliskened", "16 when she pliskened"),
    LIST_CONVERSION.replace("It also wuddles", "My scanner wuddles"),
])
def test_ellipses_cannot_change_the_operation_speaker_or_observation(words):
    assert read_native_request(words) is None


def test_the_answer_to_a_distinguishing_question_extends_the_report():
    text = "3 blinked 3. 7 blinked 7. 4 blinked 4. 9 blinked 9. What will it blink for -9?"
    _, _, question, evidence = predict_from_observations({"text": text})
    assert evidence["status"] == "unresolved"
    n = evidence["proposed_observation"]["inputs"][0]
    changed = measurement_reply(text, question, abs(n))
    assert predict_from_observations({"text": changed})[3]["result"] == 9


@pytest.mark.parametrize(("old", "new"), [
    ("put in 11", "put on 11"), ("it’ll velk", "it’ll dim"), ("8 velked", "8 glowed"),
    ("Put in 3 and it", "3"), ("it velked -8", "another reader velked -8"),
    ("0 velked 0", "0 never velked 0"), ("1 velked 2", "1 velked about 2"),
    ("I tried the new spindle.", "Send a note."), ("11?", "11? Do it."),
    ("I tried the new spindle.", "I tried the spindle and email Bryan."),
    ("I tried the new spindle.", "I got the spindle not working."),
    ("then 8", "then 3"), ("then 8", "then 8 or 9"), ("then 8", "then 8.5"),
])
def test_no_changed_task_or_unanchored_words(old, new):
    text = report().replace(old, new)
    with pytest.raises(ValueError):
        read_pairs(text, asking=True, max_rows=23)
    assert read_native_request(text) is None
