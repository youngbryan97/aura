"""A request in ordinary words reaches the binder's own checks, and only where no exact reading named anything to do."""
from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from core.cognition import reading_a_request
from core.cognition.operation_requests import OperationReading
from core.conversation.supporting_evidence import (
    question_after_bound_sources,
    source_findings_for_delivery,
)
from core.language.pointing_at_words import Pointed
from core.runtime.pending_arguments import PendingArguments
from core.runtime.turn_outcome import TurnOutcome, bind_turn, current_turn
from core.runtime.what_is_wanted import wants_of
from core.skills.file_operation import FileOperationSkill
from core.skills.http_request import HttpRequestSkill
from core.skills.image_gen import ImageGenSkill
from core.skills.local_reference import LocalReferenceSearchSkill
from core.skills.notify_user import NotifyUserSkill
from interface.routes import chat_readings_compared, chat_registered_binding, chat_request_reading
from interface.routes.chat_http_shapes import OperationOutput
from tests.test_chat_binding_clarification import _owned_turn, _registration, _registry
from tests.test_reading_a_request import pointing

pytestmark = pytest.mark.usefixtures("grammars_loaded")

FILE, HTTP = wants_of(FileOperationSkill.input_model), wants_of(HttpRequestSkill.input_model)
NOTIFY, LIBRARY = wants_of(NotifyUserSkill.input_model), wants_of(LocalReferenceSearchSkill.input_model)


def _catalog(*skills, scope="state_mutation"):
    return {skill.name: _registration(skill, scope) for skill in skills}


def _points_at(monkeypatch, points):
    monkeypatch.setattr(chat_request_reading, "parts_of", lambda text, tools: reading_a_request.parts_of(text, tools, points=points))


def _one(said, readings):
    return (chat_request_reading.Asked((0, len(said)), readings),)


def _read(monkeypatch, said, catalog, answers):
    _points_at(monkeypatch, pointing(answers))
    return chat_request_reading.read_in_any_words(said, catalog)


def test_a_file_reading_carries_the_forms_own_defaults(monkeypatch):
    said = "/srv/notes/old.txt has served its purpose, bin it"
    _, file, inquiries = _read(monkeypatch, said, _catalog(FileOperationSkill, NotifyUserSkill),
                               {FILE[1]["delete"].sentence: (said, 6.0)})
    assert file is not None and not inquiries
    assert (file.arguments["action"], file.arguments["path"]) == ("delete", "/srv/notes/old.txt")
    assert file.pending is None


def test_what_is_missing_is_asked_for_by_the_forms_own_question(monkeypatch):
    said = "something needs putting in /srv/notes/new.txt"
    _, file, _ = _read(monkeypatch, said, _catalog(FileOperationSkill), {FILE[1]["write"].sentence: (said, 6.0)})
    assert file.arguments is None
    assert (file.pending.operation, set(file.pending.missing)) == ("write", {"content"})
    assert dict(file.pending.observed) == {"action": "write", "path": "/srv/notes/new.txt"}
    assert file.pending.question == FILE[2]["content"]


def test_competing_paths_do_not_become_a_file_move_in_chat(monkeypatch):
    from core.language.pointing_at_words import Pointed

    said = "Move between /srv/amber.txt and /srv/chalk.txt."
    paths = ("/srv/amber.txt", "/srv/chalk.txt")
    spans = tuple((said.index(path), said.index(path) + len(path)) for path in paths)
    elsewhere = Pointed((), (), (), 0.)
    action = reading_a_request.ASKED + FILE[1]["move"].sentence
    roles = {FILE[2]["path"], FILE[2]["destination"]}

    def points(text, questions):
        if text != said:
            return [elsewhere for _ in questions]
        return [Pointed(((0, len(said)),), (8.,), (8.,), 0.) if question == action
                else Pointed(spans, (5., 5.), (5., 5.), 0.) if question in roles else elsewhere for question in questions]

    _points_at(monkeypatch, points)
    result = chat_request_reading.read_in_any_words(said, _catalog(FileOperationSkill))
    assert result is not None
    _, file, _ = result
    assert file.arguments is None and file.pending is not None
    assert set(file.pending.missing) == {"path", "destination"}
    assert file.pending.observed == {"action": "move"}


def test_a_denied_act_is_never_read_as_asked_for(monkeypatch):
    said = "Do not delete /srv/notes/old.txt"
    assert _read(monkeypatch, said, _catalog(FileOperationSkill), {FILE[1]["delete"].sentence: (said, 9.0)}) is None


def test_an_operation_keeps_the_reach_its_tool_declares(monkeypatch):
    said = "what's at https://a.example/tides these days"
    operations, file, inquiries = _read(monkeypatch, said, _catalog(HttpRequestSkill, scope="external_io"),
                                        {HTTP[1]["GET"].sentence: (said, 6.0)})
    assert file is None and not inquiries
    reading, = operations
    assert (reading.name, reading.arguments["method"], reading.arguments["url"]) == ("http_request", "GET", "https://a.example/tides")
    assert reading.effect_scope and reading.pending is None


@pytest.mark.parametrize(("said", "topic", "place", "searched"), [
    ("Which book by Ann Teller is found in the Holm Collection?", "", "the Holm Collection", False),
    ("In what library are the papers of Edith Marrow kept?", "Edith Marrow", "", False),
    ("Which of my collections has the recipe in it?", "the recipe", "my collections", True),
    ("What do the kiln notes say about cone temperatures?", "cone temperatures", "the kiln notes", True),
    ("Search the garden collection.", "", "the garden collection", True),
])
def test_a_question_of_fact_is_not_asked_back_as_a_search(monkeypatch, said, topic, place, searched):
    monkeypatch.setattr(LocalReferenceSearchSkill, "inquiry_sources", staticmethod(lambda: (
        SimpleNamespace(parameters=()), SimpleNamespace(parameters=(("collection", "Kiln Notes"),)))))
    monkeypatch.setattr("core.cognition.inquiry_sources.InquirySource", SimpleNamespace)
    answers = {LIBRARY[1][""].sentence: (said, 6.0)}
    answers |= {LIBRARY[2][name]: (words, 5.0) for name, words in (("query", topic), ("collection", place)) if words}
    assert (_read(monkeypatch, said, _catalog(LocalReferenceSearchSkill, scope="read_only"), answers) is not None) is searched


@pytest.mark.parametrize(("said", "part", "skill", "scope", "form", "asked"), [
    ("According to the Holm wiki, how many years did the siege last?", "According to the Holm wiki,", LocalReferenceSearchSkill,
     "read_only", LIBRARY, False),
    ("When was the group chat opened, getting single notifications?", "getting single notifications", NotifyUserSkill,
     "state_mutation", NOTIFY, False),
    ("Who won the final, and send a notification?", "send a notification", NotifyUserSkill, "state_mutation", NOTIFY, True),
])
def test_part_of_a_question_of_fact_is_no_job_for_a_tool(monkeypatch, said, part, skill, scope, form, asked):
    _points_at(monkeypatch, pointing({next(iter(form[1].values())).sentence: (part, 6.0)}))
    read = chat_request_reading.all_in_any_words(said, _catalog(skill, scope=scope))
    assert read and any(one.readings is not None for one in read) is asked


PICTURE = wants_of(ImageGenSkill.input_model)


def _pictured(monkeypatch, said, *shown, **more):
    """What is read of ``said`` where the reader is sure that it asks for a picture of ``shown``."""
    answers = {PICTURE[1][""].sentence: (said, 18.0), PICTURE[2]["prompt"]: (shown[0], 9.0) if shown else None}
    answers |= {PICTURE[2][name]: (words, 9.0) for name, words in more.items()}
    return _read(monkeypatch, said, _catalog(ImageGenSkill), {question: answer for question, answer in answers.items() if answer})


@pytest.mark.parametrize("said, shown", [
    # From IFEval's public prompts, and read as a picture until 23 December 2026.
    ("Create a table with a 7 day trip itinerary for India", "a table with a 7 day trip itinerary for India"),
    ("Make a timetable for a week of piano lessons", "a timetable for a week of piano lessons"),
    ("Generate a riddle about the sea", "a riddle about the sea"),
    ("Create a brochure for a small zoo", "a brochure for a small zoo"),
])
def test_something_to_be_read_is_not_a_picture(monkeypatch, said, shown):
    assert _pictured(monkeypatch, said, shown) is None


@pytest.mark.parametrize("said, shown", [
    ("Create a castle on a hill at sunset", "a castle on a hill at sunset"),
    ("Make a poster for the school fair", "a poster for the school fair"),
    ("Draw a table with four chairs", "a table with four chairs"),
    ("Create a poem as an oil painting", "a poem"),
    ("Generate a star over a stable", "a star over a stable"),
])
def test_what_is_there_to_be_looked_at_is_still_a_picture(monkeypatch, said, shown):
    operations, _, _ = _pictured(monkeypatch, said, shown)
    assert [(one.name, one.arguments["prompt"]) for one in operations] == [("image_gen", shown)]


@pytest.mark.parametrize("said, shown", [
    ("Rosa draws a row of six kites on the pavement. How many ways can she color them?", "a row of six kites"),
    ("Five straight roads are drawn on a map. In how many places can they cross?", "Five straight roads"),
])
def test_what_is_told_in_a_question_about_others_is_no_order_for_a_picture(monkeypatch, said, shown):
    """24 December 2026: 1 of the first 82 competition problems waited for a yes to paint what it told of."""
    _points_at(monkeypatch, pointing({PICTURE[1][""].sentence: (said.split(". ")[0], 18.0), PICTURE[2]["prompt"]: (shown, 9.0)}))
    asked = chat_request_reading.all_in_any_words(said, _catalog(ImageGenSkill))
    assert asked and all(one.readings is None for one in asked)


@pytest.mark.parametrize("said, shown", [
    ("Can you draw a row of six kites?", "a row of six kites"),
    ("Draw a row of six kites. How many ways can they be colored?", "a row of six kites"),
    ("I would like a picture of a row of six kites. Is that possible?", "a row of six kites"),
    ("How about a 400 by 300 picture showing a row of six kites?", "a row of six kites"),
    ('How about an 800 by 600 picture showing "copper kettle resting on faded green linen"?', "copper kettle resting on faded green linen"),
    ("A picture of a row of six kites would help. Can it be done?", "a row of six kites"),
    ("Paint a row of six kites \u2014 also, what year did kite racing begin in?", "a row of six kites"),
])
def test_a_picture_that_is_asked_for_beside_a_question_is_still_one(monkeypatch, said, shown):
    _points_at(monkeypatch, pointing({PICTURE[1][""].sentence: (said.split(". ")[0], 18.0), PICTURE[2]["prompt"]: (shown, 9.0)}))
    asked = chat_request_reading.all_in_any_words(said, _catalog(ImageGenSkill))
    assert any(one.readings is not None for one in asked)


def test_a_question_about_a_file_is_still_one_for_the_file_tool(monkeypatch):
    said = "Does /tmp/kiln/repairs.txt exist?"
    answers = {FILE[1]["exists"].sentence: (said, 8.0), FILE[2]["path"]: ("/tmp/kiln/repairs.txt", 9.0)}
    _operations, file, _inquiries = _read(monkeypatch, said, _catalog(FileOperationSkill), answers)
    assert file is not None


def test_the_code_of_a_figure_orders_nothing(monkeypatch):
    said = "What is the area of the kite?\n\n[asy]\ndraw((0,0)--(3,4)--(0,9)--(-3,4)--cycle);\n[/asy]"
    answers = {PICTURE[1][""].sentence: ("draw((0,0)--(3,4)--(0,9)--(-3,4)--cycle)", 18.0), PICTURE[2]["prompt"]: ("(0,0)--(3,4)", 9.0)}
    assert _read(monkeypatch, said, _catalog(ImageGenSkill), answers) is None


def test_a_text_whose_size_or_style_is_given_is_painted(monkeypatch):
    operations, _, _ = _pictured(monkeypatch, "Create a poem about frost in watercolor", "a poem about frost", style="watercolor")
    assert operations[0].arguments["style"] == "watercolor"


@pytest.mark.parametrize("said, message, title", [
    ("Write a short notice telling residents that the garden gate will be locked at 9 pm.", "the garden gate will be locked at 9 pm", "short notice"),
    ("Could you write a message to the neighbours about the bins?", "the bins", "message to the neighbours"),
    ("Please write an email telling the team the meeting moved to noon. Use no commas.", "the meeting moved to noon", "email"),
])
def test_what_is_to_be_written_is_no_notification(monkeypatch, said, message, title):
    assert _read(monkeypatch, said, _catalog(NotifyUserSkill), {NOTIFY[1][""].sentence: (said, 6.0), NOTIFY[2]["message"]: (message, 5.0),
                                                                NOTIFY[2]["title"]: (title, 5.0)}) is None


@pytest.mark.parametrize("second, texts", [
    ("The notice must be entirely in lowercase, and it must end with the words mind the step.", {"notice"}),
    ("Delete the old notice.", set()),
])
def test_a_sentence_that_orders_nothing_is_about_the_text_that_was_ordered(second, texts):
    """In the running app the first sentence was left alone, and the second was read as a notification by itself (27 December 2026)."""
    from core.language.a_text_asked_for import the_texts_to_be_written

    said = f"Write a short notice telling visitors that the lift is out of order. {second}"
    assert the_texts_to_be_written(said, (said.index(second), len(said))) == texts


@pytest.mark.parametrize("said, message", [
    ("Write me a notification that lunch is ready.", "lunch is ready"),
    ("Pop up a notice saying lunch is ready.", "lunch is ready"),
    ("Write a reminder and send it to my screen: lunch is ready.", "lunch is ready"),
])
def test_a_notification_that_is_asked_for_is_still_one(monkeypatch, said, message):
    assert _read(monkeypatch, said, _catalog(NotifyUserSkill),
                 {NOTIFY[1][""].sentence: (said, 6.0), NOTIFY[2]["message"]: (message, 5.0)}) is not None


def test_a_tool_is_not_given_the_order_itself_to_work_with(monkeypatch):
    """The reader pointed at the asking where it was asked what the picture shows, so it found no picture."""
    assert _pictured(monkeypatch, "Create a tent for the school fair", "Create a tent") is None
    # Quoted words are somebody's own, whatever they order.
    said = 'Draw "Create a tent"'
    operations, _, _ = _pictured(monkeypatch, said, "Create a tent")
    assert operations[0].arguments["prompt"] == "Create a tent"


@pytest.mark.parametrize(("called", "collection"), [("my kiln notes", "Kiln Notes"), ("the boat papers", None)])
def test_a_collection_is_one_she_has_or_is_asked_about(monkeypatch, called, collection):
    monkeypatch.setattr(LocalReferenceSearchSkill, "inquiry_sources", staticmethod(lambda: (
        SimpleNamespace(parameters=()), SimpleNamespace(parameters=(("collection", "Kiln Notes"),)))))
    monkeypatch.setattr("core.cognition.inquiry_sources.InquirySource", SimpleNamespace)
    said = f"cone temperatures, they're somewhere in {called}"
    _, _, inquiries = _read(monkeypatch, said, _catalog(LocalReferenceSearchSkill, scope="read_only"), {
        LIBRARY[1][""].sentence: (said, 6.0), LIBRARY[2]["query"]: ("cone temperatures", 5.0), LIBRARY[2]["collection"]: (called, 4.0)})
    (name, _, source, arguments, gap), = inquiries
    assert (name, source) == (LocalReferenceSearchSkill.name, "local_corpus")
    if collection:
        assert (arguments["query"], arguments["collection"], gap) == ("cone temperatures,", collection, "")
    else:
        assert arguments is None and gap.missing == {"collection"}


@pytest.mark.asyncio
async def test_it_is_asked_only_where_no_exact_reading_was_found(monkeypatch):
    asked, run = [], []
    table = _registry(monkeypatch, *_catalog(NotifyUserSkill).values())

    async def served(said, *, readings):
        run.append(readings)
        return "served"

    def read(said, catalog):
        asked.append(said)
        assert catalog == table
        return _one(said, ([SimpleNamespace(name="notify_user")], None, []))

    monkeypatch.setattr(chat_registered_binding, "all_in_any_words", read)
    monkeypatch.setattr(chat_registered_binding, "run_bound_operation", served)
    with _owned_turn("ordinary"):
        assert await chat_registered_binding.run_registered_binding("the desktop ought to say the soup is ready") == "served"
    assert asked == ["the desktop ought to say the soup is ready"] and run[0][0].name == "notify_user"
    with _owned_turn("exact"):
        assert await chat_registered_binding.run_registered_binding('Send me a desktop notification saying "soup"') == "served"
    assert len(asked) == 1 and len(run) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("read_as", "settled"), [
    ({"message": "soup is ready", "title": "Kitchen"}, True),
    ({"message": "soup is ready", "title": "Garden"}, False),  # not what the exact reading had already found
    ({"title": "Kitchen"}, False),  # as open as it was
])
async def test_what_an_exact_reading_left_open_is_settled_only_by_a_whole_reading_that_agrees(monkeypatch, read_as, settled):
    table = _registry(monkeypatch, *_catalog(NotifyUserSkill).values())
    registration = table[NotifyUserSkill.name]

    def reading(given):
        whole = "message" in given
        pending = None if whole else PendingArguments("notify", given, frozenset({"message"}), "What should it say?")
        return OperationReading(NotifyUserSkill.name, registration, "notify", "state_mutation", given if whole else None, "", pending)

    exact, run = reading({"title": "Kitchen"}), []

    async def served(said, *, readings):
        run.append(readings)
        return "served"

    monkeypatch.setattr(chat_registered_binding, "_read", lambda said: ([exact], None, [], []))
    monkeypatch.setattr(chat_registered_binding, "all_in_any_words", lambda said, catalog: _one(said, ([reading(read_as)], None, [])))
    monkeypatch.setattr(chat_registered_binding, "run_bound_operation", served)
    with _owned_turn("open"):
        await chat_registered_binding.run_registered_binding("the desktop ought to say the soup is ready, under Kitchen")
    (ran,), = run
    assert (ran.arguments == read_as) if settled else (ran is exact)


POPUP, WHY = 'Put "soup is ready" on my desktop', "tell me why soup keeps so well"


@contextmanager
def _turn(name):
    with bind_turn(TurnOutcome(name)), _owned_turn(name):
        yield


SAYS = {next(iter(NOTIFY[1].values())).sentence: (POPUP, 8.0), NOTIFY[2]["message"]: ("soup is ready", 5.0)}


def _carrying_out(monkeypatch, outputs):
    """Each operation comes back with the next of ``outputs``; what was carried out, in order."""
    from interface.routes import chat_preflight

    ran = []

    async def execute(said, reading, **_):
        ran.append(reading.name)
        return outputs[len(ran) - 1]

    async def kept(*_, **__):
        return None

    monkeypatch.setattr(chat_registered_binding, "execute_bound_operation", execute)
    monkeypatch.setattr(chat_preflight, "_log_exchange", kept)
    return ran


SHOWN, GONE = OperationOutput("The notification was shown.", True), OperationOutput("The file was deleted.", True)


@pytest.mark.asyncio
@pytest.mark.parametrize("said", [f"{POPUP} and {WHY}", f"{WHY}. {POPUP}"])
async def test_what_no_tool_is_asked_for_is_left_to_her_reply_with_what_came_of_the_rest(monkeypatch, said):
    _registry(monkeypatch, *_catalog(NotifyUserSkill).values())
    _points_at(monkeypatch, pointing(SAYS))
    ran = _carrying_out(monkeypatch, [SHOWN])
    with _turn("beside"):
        assert await chat_registered_binding.run_registered_binding(said) is None
        assert ran == ["notify_user"]
        assert question_after_bound_sources(said).rstrip(".") == WHY
        reply, _ = source_findings_for_delivery(said, "Salt and heat keep it.")
    assert "The notification was shown." in reply and "Salt and heat keep it." in reply


@pytest.mark.asyncio
async def test_an_act_that_waits_for_a_yes_is_told_now_and_nothing_goes_on_as_if_it_were_done(monkeypatch):
    _registry(monkeypatch, *_catalog(NotifyUserSkill).values())
    _points_at(monkeypatch, pointing(SAYS))
    _carrying_out(monkeypatch, [OperationOutput("Say yes first.", status="approval_required", approval={"id": "a1"})])
    said = f"{POPUP} and {WHY}"
    with _turn("refused"):
        response = json.loads((await chat_registered_binding.run_registered_binding(said)).body)
        assert response["approval"] == {"id": "a1"} and "Say yes first." in response["response"]
        assert not question_after_bound_sources(said)


@pytest.mark.asyncio
async def test_what_is_read_goes_to_the_question_that_was_asked_with_it(monkeypatch):
    _registry(monkeypatch, *_catalog(FileOperationSkill).values())
    look, said = "Glance through /srv/notes/tides.txt", "Glance through /srv/notes/tides.txt and say whether it is any good"
    _points_at(monkeypatch, pointing({FILE[1]["read"].sentence: (look, 8.0)}))
    given = []

    async def group(said, members, **question):
        given.append((said, [(words, one.operation) for words, one in members], question))

    monkeypatch.setattr(chat_registered_binding, "_execute_operation_group", group)
    with _turn("read"):
        assert await chat_registered_binding.run_registered_binding(said) is None
    assert given == [(said, [(look, "read")], {"question_at": said.index("say whether"), "question_end": len(said)})]


@pytest.mark.asyncio
@pytest.mark.parametrize(("second", "acts"), [
    ("see what /srv/notes has in it", [("Read /srv/notes/tides.txt", "read"), ("see what /srv/notes has in it.", "list")]),
    ("start at the third line", [("Read /srv/notes/tides.txt and then start at the third line.", "read")]),
])
async def test_the_words_are_read_whole_and_each_thing_asked_in_them_is_done_once(monkeypatch, second, acts):
    """Each half was once put to the reader by itself, so one thing said in two sentences was done twice."""
    _registry(monkeypatch, *_catalog(FileOperationSkill).values())
    said, first = f"Read /srv/notes/tides.txt and then {second}.", "Read /srv/notes/tides.txt"
    whole = {FILE[1]["read"].sentence: (acts[0][0], 8.0), FILE[1]["list"].sentence: (acts[1][0], 6.0) if len(acts) > 1 else ("", -9.0)}
    heard = []

    def points(words, questions):
        heard.append(words)
        # By themselves, the last words of one request sound like another.
        alone = {FILE[1]["read"].sentence: (words, 6.0), FILE[2]["path"]: ("/srv/notes/tides.txt", 5.0)} if words.startswith("start") else {}
        return pointing(alone or {ask: at for ask, at in whole.items() if at[0] and at[0] in words})(words, questions)

    _points_at(monkeypatch, points)
    done = []

    async def group(said, members, **_):
        done.extend((words, one.operation) for words, one in members)
        return "served"

    async def alone(said, *, reading):
        done.append((said, reading.arguments["action"]))
        return "served"

    monkeypatch.setattr(chat_registered_binding, "_execute_operation_group", group)
    monkeypatch.setattr(chat_registered_binding, "run_bound_file_operation", alone)
    with _turn("whole"):
        assert await chat_registered_binding.run_registered_binding(said) == "served"
    assert heard[0] == said and first in done[0][0]
    assert [operation for _, operation in done] == [operation for _, operation in acts]


AWAY = "/srv/notes/old.txt can go in the bin"


@pytest.mark.asyncio
@pytest.mark.parametrize(("outputs", "ran_all"), [
    ([SHOWN, GONE], True),
    ([OperationOutput("The desktop is locked.", status="operation_unverified"), GONE], False),
    ([OperationOutput("Nobody can tell.", status="delivery_ambiguous"), GONE], False),
])
async def test_acts_are_done_in_the_order_asked_and_none_after_one_that_did_not_come_off(monkeypatch, outputs, ran_all):
    _registry(monkeypatch, *_catalog(NotifyUserSkill, FileOperationSkill).values())
    _points_at(monkeypatch, pointing({**SAYS, FILE[1]["delete"].sentence: (AWAY, 8.0)}))
    ran = _carrying_out(monkeypatch, outputs)
    with _turn("two"):
        response = json.loads((await chat_registered_binding.run_registered_binding(f"{POPUP}, then {AWAY}")).body)
        kinds = [row["kind"] for row in current_turn().receipts()]
    assert ran == (["notify_user", "file_operation"] if ran_all else ["notify_user"])
    assert outputs[0].text in response["response"] and ("The file was deleted." in response["response"]) is ran_all
    assert kinds.count("operation_group_member") >= len(ran)


@pytest.mark.asyncio
@pytest.mark.parametrize("settled", ["the soup is ready", "the bread is out"])
async def test_the_same_act_asked_for_twice_is_done_once_each_though_one_was_settled_already(monkeypatch, settled):
    """What the exact reader settled took the place of both, so one was done twice and the other never."""
    registration = _registry(monkeypatch, *_catalog(NotifyUserSkill).values())[NotifyUserSkill.name]
    first, second = "Pop up the soup is ready", "pop up the bread is out"

    def telling(message):
        return OperationReading(NotifyUserSkill.name, registration, "notify", "state_mutation", {"message": message}, "")

    given = []

    async def group(said, members, **_):
        given.extend((words, one.arguments["message"]) for words, one in members)
        return "served"

    monkeypatch.setattr(chat_registered_binding, "_execute_operation_group", group)
    said = f"{first}, {second}"
    asked = tuple(chat_request_reading.Asked((said.index(words), said.index(words) + len(words)), ([telling(message)], None, []))
                  for words, message in ((first, "the soup is ready"), (second, "the bread is out")))
    with _turn("twice"):
        assert await chat_registered_binding._serve_parts(said, asked, ([telling(settled)], None, [], [])) == (True, "served")
    assert given == [(first, "the soup is ready"), (second, "the bread is out")]


@pytest.mark.asyncio
async def test_two_acts_and_a_question_all_reach_the_reply(monkeypatch):
    _registry(monkeypatch, *_catalog(NotifyUserSkill, FileOperationSkill).values())
    _points_at(monkeypatch, pointing({**SAYS, FILE[1]["delete"].sentence: (AWAY, 8.0)}))
    ran, said = _carrying_out(monkeypatch, [SHOWN, GONE]), f"{POPUP}, then {AWAY}, and {WHY}"
    with _turn("three"):
        assert await chat_registered_binding.run_registered_binding(said) is None
        reply, _ = source_findings_for_delivery(said, "Salt and heat keep it.")
    assert ran == ["notify_user", "file_operation"]
    assert all(text in reply for text in ("The notification was shown.", "The file was deleted.", "Salt and heat keep it."))


@pytest.mark.asyncio
@pytest.mark.parametrize("said", [f"Delete the file and {WHY}", f"{WHY}. Delete the file"])
async def test_what_a_tool_still_has_to_be_told_is_asked_beside_her_answer_to_the_rest(monkeypatch, said):
    _registry(monkeypatch, *_catalog(FileOperationSkill).values())
    _points_at(monkeypatch, pointing({FILE[1]["delete"].sentence: ("Delete the file", 8.0)}))
    ran = _carrying_out(monkeypatch, [GONE])
    with _turn("both"):
        assert await chat_registered_binding.run_registered_binding(said) is None
        assert question_after_bound_sources(said).rstrip(".") == WHY
        reply, _ = source_findings_for_delivery(said, "Salt and heat keep it.")
    assert not ran
    assert FILE[2]["path"] in reply and "Salt and heat keep it." in reply


@pytest.mark.asyncio
async def test_where_something_else_could_be_done_the_missing_part_is_asked_for_first(monkeypatch):
    _registry(monkeypatch, *_catalog(NotifyUserSkill, FileOperationSkill).values())
    _points_at(monkeypatch, pointing({**SAYS, FILE[1]["delete"].sentence: ("delete the file", 8.0)}))
    ran, said = _carrying_out(monkeypatch, [SHOWN, GONE]), f"{POPUP}, then delete the file, and {WHY}"
    with _turn("held"):
        response = json.loads((await chat_registered_binding.run_registered_binding(said)).body)
        assert response["status"] == "operation_group_open" and not question_after_bound_sources(said)
    assert not ran


def test_a_pointer_says_how_much_better_than_silence_its_words_are():
    pointed = Pointed(((0, 3), (4, 8), (9, 12)), (0.0, 3.0, 1.0), (0.0, 1.0, 4.0), 2.0)
    assert pointed.best() == (5.0, 4, 12)
    assert pointed.of(4, 8) == 2.0
    assert pointed.best([(9, 12)])[1:] == (4, 8)
    assert pointed.of(20, 30) == float("-inf")


@pytest.mark.asyncio
async def test_a_reader_that_breaks_while_reading_costs_the_reading_and_not_the_turn(monkeypatch):
    from core.language import pointing_at_words

    def breaks(pairs):
        raise RuntimeError("[METAL] out of memory")

    monkeypatch.setattr(pointing_at_words, "_reader", lambda which: breaks)
    assert pointing_at_words.point("Close the window", ["What is closed?"]) is None
    _registry(monkeypatch, *_catalog(NotifyUserSkill).values())
    with _turn("broken"):
        assert await chat_registered_binding.run_registered_binding("the desktop ought to say the soup is ready") is None


def _reading(registration, given, missing=(), *, name=NotifyUserSkill.name, operation="notify"):
    pending = PendingArguments(operation, given, frozenset(missing), "What should it say?") if missing else None
    return OperationReading(name, registration, operation, "state_mutation", None if missing else given, "", pending)


@pytest.mark.parametrize(("operation", "completes"), [("notify_user", True), ("notify", True), ("dismiss", False)])
def test_a_tool_that_does_one_thing_is_the_same_whatever_verb_it_was_read_by(operation, completes):
    registration = _catalog(NotifyUserSkill)[NotifyUserSkill.name]
    exact = _reading(registration, {}, ["message"])
    assert chat_readings_compared.completes_arguments(exact, _reading(registration, {"message": "soup"}, operation=operation)) is completes


@pytest.mark.asyncio
@pytest.mark.parametrize(("read_as", "missing", "fuller"), [
    ({"title": "Kitchen", "message": "the soup is ready"}, (), True),
    ({"title": "Kitchen", "message": "the soup is ready"}, ("sound",), True),  # asks for one thing where two were open
    ({"title": "Kitchen"}, ("message",), False),  # leaves out words the exact readings had a place for
    ({"title": "Kitchen", "message": "the soup is ready"}, ("sound", "x", "y"), False),  # leaves more open
])
async def test_a_reading_of_all_the_words_stands_where_the_exact_ones_took_one_act_for_two(monkeypatch, read_as, missing, fuller):
    """"Mail Ada and tell her "it's done"" was a mail with nothing to say, and something to say aloud."""
    registration = _registry(monkeypatch, *_catalog(NotifyUserSkill).values())[NotifyUserSkill.name]
    said, run = "Under Kitchen, tell the desktop the soup is ready", []
    group = (False, (("Under Kitchen", _reading(registration, {"title": "Kitchen"}, ["message", "sound"])),
                     ("tell the desktop the soup is ready", _reading(registration, {"text": "the soup is ready"}, name="speak"))))

    async def one(said, *, readings):
        run.append(readings)
        return "one"

    async def both(said, denied, members):
        return "both"

    monkeypatch.setattr(chat_registered_binding, "_read", lambda said: _NOTHING)
    monkeypatch.setattr(chat_registered_binding, "_read_operation_group", lambda said: group)
    monkeypatch.setattr(chat_registered_binding, "_serve_members", both)
    monkeypatch.setattr(chat_registered_binding, "run_bound_operation", one)
    words = _reading(registration, read_as, missing)
    monkeypatch.setattr(chat_registered_binding, "all_in_any_words", lambda said, catalog: _one(said, ([words], None, [])))
    with _owned_turn("fuller"):
        assert await chat_registered_binding.run_registered_binding(said) == ("one" if fuller else "both")
    assert run == ([[words]] if fuller else [])


_NOTHING = ([], None, [], [])


@pytest.mark.asyncio
@pytest.mark.parametrize(("condition", "held"), [(-20.0, False), (-3.0, True), (12.0, True)])
async def test_what_is_only_put_like_a_condition_holds_nothing_back(monkeypatch, condition, held):
    said = 'Put "soup is ready" on my desktop if you don\'t mind'
    _registry(monkeypatch, *_catalog(NotifyUserSkill).values())
    points = pointing({NOTIFY[1][""].sentence: (said, 8.0), NOTIFY[2]["message"]: ("soup is ready", 5.0)})

    def waiting(text, questions):
        return [Pointed(((0, 17),), (condition,), (0.0,), 0.0) if question == reading_a_request.WAITS else one
                for question, one in zip(questions, points(text, questions), strict=True)]

    _points_at(monkeypatch, waiting)
    monkeypatch.setattr(reading_a_request, "waits_for_nothing",
                        lambda text, real=reading_a_request.waits_for_nothing: real(text, points=waiting))
    ran = _carrying_out(monkeypatch, [SHOWN])
    monkeypatch.setattr(chat_registered_binding, "run_bound_operation", _ran_by(ran))
    with _turn("polite"):
        await chat_registered_binding.run_registered_binding(said)
    assert ran == ([] if held else ["notify_user"])


def _ran_by(ran):
    async def run(said, *, readings):
        ran.extend(one.name for one in readings)
        return "served"
    return run


def test_without_a_reader_everything_put_like_a_condition_is_held():
    assert not reading_a_request.waits_for_nothing("If you don't mind, open it", points=lambda said, questions: None)
