"""A question that says "it" is put in full from the request it is in before its steps are worked out, and a stretch of past
time that a request names reaches the record it is asked of.

On 19 December 2026 "Look at my screen and tell me what is on it" was worked out as a look at the screen and a reading of her
own services, and "What went wrong today?" as nothing, because the ability that fitted it could not be given "today".
"""
from __future__ import annotations

import asyncio
import os
import time
from types import SimpleNamespace
from typing import Annotated

import psutil
import pytest
from pydantic import BaseModel, Field

from core.agency import steps_worked_out as joined
from core.cognition import working_out_how as planner
from core.cognition.what_each_input_is import held_in, what_each_input_is
from core.language.english_grammar import parse
from core.language.questions_in_full import in_full, points_back
from core.language.stated_window import stretch_named
from core.runtime.argument_types import InquiryContent
from core.runtime.errors import DegradationRecord, DegradationTracker
from core.skills import her_draft, what_she_made

pytestmark = [pytest.mark.skipif(parse("Read this.") is None, reason="there is no English grammar here"),
              pytest.mark.usefixtures("grammars_loaded")]


def everywhere(said: str) -> str:
    return in_full(said, stands_for_something_in=[(0, len(said))])


@pytest.mark.parametrize("said, full", [
    ("Look at my screen and tell me what is on it.", "Look at my screen and tell me what is on my screen."),
    ("Look up Ada Lovelace and tell me when she was born.", "Look up Ada Lovelace and tell me when Ada Lovelace was born."),
    ("Look up Ada Lovelace. When was she born?", "Look up Ada Lovelace. When was Ada Lovelace born?"),
    ("Look up otters and tell me what they eat.", "Look up otters and tell me what otters eat."),
    ("Look up Whitby and tell me what its population is.", "Look up Whitby and tell me what Whitby's population is."),
    ("What is the tallest building in Leeds, and who designed it?",
     "What is the tallest building in Leeds, and who designed the tallest building in Leeds?"),
])
def test_a_question_names_what_the_part_before_it_is_about(said, full):
    assert in_full(said) == full and points_back(full) == []


@pytest.mark.parametrize("said", [
    "Compare Leeds with York and tell me which of them is older.",  # two things named, and nothing that tells them apart
    "Ask Sam about the boiler and tell me what she says about it.",
    "Find out who wrote Middlemarch and when they were born.",  # whoever wrote it is not named
])
def test_what_is_not_settled_is_left_as_it_was_said_and_is_still_found(said):
    assert everywhere(said) == said and points_back(said)


@pytest.mark.parametrize("said", [
    "Fetch the page and read it out loud.",  # an act, which takes what the step before gives
    "Build me an app that keeps a list of books and lets me sort them.",
    "I love the sea because it is calm.",
    "Tell me when the kettle boils.",
])
def test_only_a_question_is_put_in_full(said):
    assert everywhere(said) == said


def test_it_may_stand_for_nothing_so_as_a_subject_it_is_put_in_full_only_where_that_is_asked():
    said = "Look up the Forth Bridge and tell me how long it is."
    assert in_full(said) == said and [nothing for _start, _stop, nothing in points_back(said)] == [True]
    assert everywhere(said) == "Look up the Forth Bridge and tell me how long the Forth Bridge is."


def test_an_act_that_hands_on_a_question_is_read_as_the_question():
    for said in ("Tell me what time it is.", "Let me know what time it is.", "Can you tell me what time it is?"):
        part, = planner._parts_of(said)
        assert part.said == "what time it is" and part.asks and said.startswith(part.written), said
    # What says how, or whom for, is more than the question.
    assert [part.said for part in planner._parts_of("Look up who built the bridge.")][0].startswith("Look up")
    assert [part.said for part in planner._parts_of("Tell Sam what time it is.")][0].startswith("Tell Sam")


class Asking(BaseModel):
    query: str = Field(description="What to look up")


class Nothing(BaseModel):
    pass


class LooksUp:
    input_model = Asking

    async def execute(self, params, context):
        return {"ok": True, "text": "what it says"}


class Tells:
    input_model = Nothing

    async def execute(self, params, context):
        return {"ok": True, "text": "noon"}


def skill(name, what_for, of):
    return SimpleNamespace(name=name, description=what_for, enabled=True, effect_scope="read_only", input_model=of.input_model,
                           skill_class=of, module_path=of.__module__, class_name=of.__name__, instance=None)


CATALOG = {"library": skill("library", "Look something up in the library.", LooksUp), "clock": skill("clock", "Tell the time.", Tells)}


def planned(monkeypatch, choices):
    """``choices`` gives, for the words of a part, the abilities it calls for and whether each is sure."""
    def worked_out(said, purposes, called_for=0.0, down_to=None):
        return [planner.Planned(way, words, (), 1.0, said.index(words), sure) for words, way, sure in choices(said) if words in said]
    monkeypatch.setattr(planner, "worked_out", worked_out)
    monkeypatch.setattr(joined, "_filled", lambda tool, registration, words, before, catalog, local: joined.Given(tool, words, {"of": words}))


def test_each_part_is_worked_out_in_full_and_may_go_to_the_ability_the_first_went_to(monkeypatch):
    planned(monkeypatch, lambda said: [("Look up the Beaufort scale", "library", True),
                                       ("who invented the Beaufort scale", "library", False), ("who invented it", "clock", True)])
    found = joined.steps_worked_out("Look up the Beaufort scale and tell me who invented it.", CATALOG)
    assert [step.tool for step in found.steps] == ["library", "library"]
    assert "who invented the Beaufort scale" in found.steps[1].said


def test_it_is_left_where_something_is_sure_of_the_question_as_it_stands(monkeypatch):
    planned(monkeypatch, lambda said: [("Look up tea", "library", True), ("what time it is", "clock", True)])
    found = joined.steps_worked_out("Look up tea and tell me what time it is.", CATALOG)
    assert [step.tool for step in found.steps] == ["library", "clock"] and "what time it is" in found.steps[1].said
    # And put in full where nothing is.
    planned(monkeypatch, lambda said: [("Look up the bridge", "library", True), ("how long it is", "clock", False),
                                       ("how long the bridge is", "library", False)])
    found = joined.steps_worked_out("Look up the bridge and tell me how long it is.", CATALOG)
    assert [step.tool for step in found.steps] == ["library", "library"]


def test_a_question_that_still_points_somewhere_is_asked_about_and_never_run(monkeypatch):
    planned(monkeypatch, lambda said: [("Compare the oak with the ash", "library", True), ("which of them is older", "clock", True)])
    found = joined.steps_worked_out("Compare the oak with the ash and tell me which of them is older.", CATALOG)
    assert found.steps == () and "which of them is older" in found.still_open


def test_a_stretch_of_time_is_found_where_it_is_said():
    said = "What went wrong in the last two hours?"
    seconds, (start, end) = stretch_named(said)
    assert seconds == 7200 and said[start:end].strip() == "in the last two hours"
    assert stretch_named("What went wrong?") is None


def test_only_words_for_a_stretch_of_past_time_fill_how_far_back():
    form = her_draft.WhatWentWrongInput
    today = what_each_input_is(form, held_in("What went wrong today?"), said="What went wrong today?", finds_out=True)
    assert today.given["since_seconds"] == 86400 and today.came_from["since_seconds"].value == "today"
    for said in ("What went wrong?", "What went wrong with the 300 files?"):
        assert "since_seconds" not in what_each_input_is(form, held_in(said), said=said, finds_out=True).given, said


def test_her_faults_are_read_back_as_far_as_was_asked_and_no_further_than_they_are_held(monkeypatch):
    tracker, now = DegradationTracker(max_records=3), time.time()
    monkeypatch.setattr("core.runtime.errors.get_degradation_tracker", lambda: tracker)

    def fault(subsystem, ago):
        tracker.record(DegradationRecord(subsystem, "warning", "KeyError", "'x'", "kept going", now - ago))

    def read(**params):
        return asyncio.run(her_draft.WhatWentWrongSkill().execute(params, {}))

    fault("old", 7200)
    fault("new", 60)
    assert tracker.let_go_before() is None
    assert read()["kinds"] == 2 and read(since_seconds=3600)["kinds"] == 1
    # A record that let earlier faults go says where it starts.
    for ago in (50, 40):
        fault("new", ago)
    assert tracker.let_go_before() == pytest.approx(now - 60)
    starts = max(now - 60, psutil.Process().create_time())
    assert time.strftime("%H:%M", time.localtime(starts)) in read(since_seconds=3600)["summary"]


def test_what_she_made_is_listed_by_when_it_was_begun(monkeypatch, tmp_path):
    for name in ("old", "new"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "program.json").write_text('{"title": "%s", "design": {}}' % name)
    monkeypatch.setattr(what_she_made, "made_by_her", lambda: [(tmp_path / name, {"title": name, "design": {}}) for name in ("new", "old")])
    monkeypatch.setattr(what_she_made, "_begun", lambda folder: time.time() - (60 if folder.name == "new" else 10 * 86400))

    def listed(**params):
        return asyncio.run(what_she_made.WhatSheMadeSkill().execute(params, {}))

    assert listed()["programs"] == 2
    this_week = listed(since_seconds=7 * 86400)
    assert this_week["programs"] == 1 and this_week["text"].startswith("new")


def test_a_program_was_begun_when_its_folder_was_made(tmp_path):
    (tmp_path / "program.json").write_text("{}")
    before = time.time() - 5 * 86400
    os.utime(tmp_path / "program.json", (before, before))
    begun = what_she_made._begun(tmp_path)
    made = getattr(tmp_path.stat(), "st_birthtime", None)
    assert begun == pytest.approx(before if made is None else made)


class Searched(BaseModel):
    query: Annotated[str, InquiryContent(topic_particles=frozenset({("look", "up")}))] = Field(description="What to look up")


class Searches(LooksUp):
    input_model = Searched


def test_an_input_that_takes_a_question_is_given_the_one_asked_unless_it_is_about_them(monkeypatch):
    search = skill("search", "Search for what a question asks.", Searches)

    def query(words):
        return joined._filled("search", search, words, [], {"search": search}, ()).arguments["query"]

    assert query("tell me who designed the Humber Bridge.") == "who designed the Humber Bridge"
    assert query("Look up Mary Anning") == "Mary Anning"  # whatever the grammar makes of "up" before a name
    # Nor is it given what an earlier search was asked, which is no finding.
    before = [joined.Given("other", "Look up Cornwall", {"query": "Cornwall"})]
    monkeypatch.setattr(joined, "_gives", lambda name, registration: frozenset({"query"}))
    for ours in ("tell me what you think of the Humber Bridge", "tell me when I was there"):
        with pytest.raises(joined._Open):
            joined._filled("search", search, ours, before, {"search": search, "other": search}, ())


def test_the_same_step_is_not_run_twice(monkeypatch):
    planned(monkeypatch, lambda said: [("Look at my screen", "clock", True)])
    monkeypatch.setattr(joined, "_filled", lambda tool, registration, words, before, catalog, local: joined.Given(tool, words, {}))
    found = joined.steps_worked_out("Look at my screen and tell me what is on it.", CATALOG)
    assert [step.tool for step in found.steps] == ["clock"]


def test_the_part_before_goes_to_what_the_question_about_it_calls_for(monkeypatch):
    planned(monkeypatch, lambda said: [("how tall the tower is", "library", True)])
    found = joined.steps_worked_out("Look up the tower and tell me how tall it is.", CATALOG)
    assert found is None  # "it" may stand for nothing, and nothing here is sure of anything as it stands
    planned(monkeypatch, lambda said: [("who built the tower", "library", True)])
    found = joined.steps_worked_out("Look up the tower and tell me who built it.", CATALOG)
    assert [(step.tool, "Look up the tower" in step.said) for step in found.steps] == [("library", True), ("library", False)]
