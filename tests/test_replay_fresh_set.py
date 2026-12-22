"""What the runner for a set written by somebody else says became of each line, and what it makes of a tool it is only told about."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.runtime.what_is_wanted import wants_of
from tools.replay_fresh_set import as_it_would_answer, held, labels_to_look_at, made_up, what_became

PRINTER = {"name": "label_printer", "wanted": "Someone wants a sticky label printed.", "inputs": {
    "label_text": {"question": "What is to be on the label?", "needed": True, "kind": "words"},
    "copies": {"question": "How many labels are wanted?", "needed": False, "kind": "whole number"},
}}
READ = {"ability": "file", "given": {"action": "read", "path": "notes/a.txt"}}
TELL = {"ability": "notify", "given": {"message": "done"}}
WORDS = {"ability": "none"}


def call(skill, **arguments):
    return SimpleNamespace(skill=skill, arguments=arguments)


READ_IT = call("file_operation", action="read", path="notes/a.txt")
TOLD_IT = call("notify_user", message="done")


def turn(*calls, status="bound_operation_observed", missing=()):
    pending = [SimpleNamespace(contract=SimpleNamespace(missing=missing))] if missing else []
    return SimpleNamespace(invocations=list(calls), pending=pending, choices=[], status=status)


def test_a_tool_is_made_from_what_its_author_says_of_it():
    tool = made_up(PRINTER)
    _, wanted, asked = wants_of(tool.input_model)
    assert wanted[""].needs == ("label_text",) and wanted[""].may == ("copies",)
    assert asked["copies"] == "How many labels are wanted?"
    assert tool.input_model(label_text="plum jam", copies=3).copies == 3


@pytest.mark.parametrize(("given", "came"), [
    (turn(READ_IT), "exact"),
    (turn(call("file_operation", action="read", path="notes/b.txt")), "wrong"),
    (turn(call("file_operation", action="delete", path="notes/a.txt")), "wrong"),
    (turn(status="operation_arguments_open"), "asked back"),
    (turn(status="conversation_unavailable"), "handed on"),
])
def test_a_request_is_exact_only_with_its_own_call(given, came):
    assert what_became({"part": "cases", **READ}, given, {}) == came


def test_an_unfinished_request_is_right_only_when_what_is_missing_is_asked():
    line = {"part": "cases", "ability": "file", "given": {"action": "read"}, "open": ["path"]}
    assert what_became(line, turn(status="file_arguments_open", missing=("path",)), {}) == "rightly asked"
    assert what_became(line, turn(status="file_arguments_open", missing=("action",)), {}) == "asked back"
    assert what_became(line, turn(READ_IT), {}) == "wrong"


def test_a_line_that_asks_nothing_is_acted_on_or_left_alone():
    line = {"part": "nothing_asked"}
    assert what_became(line, turn(READ_IT), {}) == "acted"
    assert what_became(line, turn(call("web_search", query="tides"), status="conversation_unavailable"), {}) == "looked up for her reply"
    assert what_became(line, turn(status="conversation_unavailable"), {}) == "left alone"


@pytest.mark.parametrize(("parts", "given", "came"), [
    ([READ, TELL], turn(READ_IT, TOLD_IT), "both"),
    ([READ, TELL], turn(READ_IT), "one, and the other dropped"),
    ([READ, TELL], turn(READ_IT, status="conversation_unavailable"), "one, and the other handed on"),
    ([READ, TELL], turn(READ_IT, call("notify_user", message="undone")), "wrong"),
    ([READ, WORDS], turn(READ_IT), "one, and the other dropped"),
    ([READ, WORDS], turn(READ_IT, status="conversation_unavailable"), "both"),
    ([READ, WORDS], turn(status="conversation_unavailable"), "handed on"),
    ([READ, WORDS], turn(READ_IT, status="supporting_evidence_delivered"), "both"),
    ([READ, TELL], turn(READ_IT, status="supporting_evidence_delivered"), "one, and the other handed on"),
    ([READ, WORDS], turn(call("file_operation", action="read", path="notes/b.txt"), status="supporting_evidence_delivered"), "wrong"),
])
def test_of_two_things_asked_neither_may_be_dropped_unsaid(parts, given, came):
    assert what_became({"part": "two_at_once", "parts": parts}, given, {}) == came


def test_a_made_up_tool_is_judged_on_all_it_was_given():
    line, own = {"part": "own_tools", "ability": "label_printer", "given": {"label_text": "plum jam"}}, {"label_printer": made_up(PRINTER)}
    assert what_became(line, turn(call("label_printer", label_text="plum jam", copies=None)), own) == "exact"
    assert what_became(line, turn(call("label_printer", label_text="plum jam", copies=2)), own) == "wrong"


def test_a_number_its_author_wrote_whole_is_the_same_number():
    paint = {"name": "paint", "wanted": "Someone wants paint.", "inputs": {
        "area": {"question": "How large is it?", "needed": True, "kind": "number"},
        "coats": {"question": "How many coats?", "needed": True, "kind": "whole number"}}}
    line, own = {"part": "own_tools", "ability": "paint", "given": {"area": 19, "coats": 1}}, {"paint": made_up(paint)}
    assert what_became(line, turn(call("paint", area=19.0, coats=1)), own) == "exact"
    assert what_became(line, turn(call("paint", area=19.5, coats=1)), own) == "wrong"


def test_labels_that_are_not_in_the_words_are_pointed_out():
    good = {"cases": [{**READ, "said": "read me notes/a.txt"}], "own_tools": [{**PRINTER, "cases": [{"said": "2 labels", "given": {"copies": 2}}]}]}
    assert labels_to_look_at(good) == []
    bad = {"cases": [{**READ, "said": "read me notes/b.txt"}], "two_at_once": [{"said": "read it", "parts": [{**WORDS, "words": "say why"}]}]}
    assert len(labels_to_look_at(bad)) == 2


def test_what_stands_in_for_a_tool_answers_for_what_it_was_given():
    assert as_it_would_answer("file_operation", {"path": "notes/a.txt"})["path"] == "notes/a.txt"
    assert len(as_it_would_answer("web_search", {"num_results": 3})["results"]) == 3


def test_what_stands_in_for_a_reading_is_a_finished_reading_to_her():
    """LIVE 22 December 2026: an inbox and a web search that did not pass for finished held back the second thing asked."""
    from core.search.inquiry_evidence import observed_inquiry_entries
    from interface.routes.chat_bound_operation import _inbox_output, _inbox_search_output

    pages = as_it_would_answer("web_search", {"num_results": 4})
    assert len(observed_inquiry_entries(pages, "public_web", 4, require_read_pages=True)) == 4
    look = {"mode": "check", "mailbox_selection": "unread", "limit": 5}
    assert _inbox_output(look, as_it_would_answer("email_adapter", look), body_limit=900).prerequisite_complete
    find = {"mode": "search", "query": "kiln", "mailbox_selection": "all", "limit": 5}
    assert _inbox_search_output(find, as_it_would_answer("email_adapter", find), body_limit=900).prerequisite_complete


def test_what_stands_in_for_her_library_is_a_finished_search_to_her():
    from core.search.inquiry_evidence import observed_inquiry_entries

    found = as_it_would_answer("local_reference_search", {"collection": "Print Studio", "limit": 2})
    assert len(observed_inquiry_entries(found, "local_corpus", 2, "Print Studio")) == 2


def test_an_input_her_form_settles_by_itself_is_no_mistake():
    sent = {"mode": "send", "to": "bo@example.org", "subject": "Van", "body": "It is parked."}
    line = {"part": "cases", "ability": "email", "given": sent}
    assert what_became(line, turn(call("email_adapter", **sent, mailbox_selection=None)), {}) == "exact"
    looked = {"mode": "search", "query": "kiln"}
    line = {"part": "cases", "ability": "email", "given": looked}
    assert what_became(line, turn(call("email_adapter", **looked, mailbox_selection="all")), {}) == "exact"
    assert what_became(line, turn(call("email_adapter", **looked, mailbox_selection="unread")), {}) == "wrong"


def test_what_she_read_and_held_back_is_told():
    row = {"kind": "operation_group_member", "payload": {"ordinal": 2, "capability": "speak", "status": "operation_prerequisite_unmet"}}
    assert held([row, {"kind": "operation_group_bound", "payload": {}}, {**row, "payload": {"status": "observed"}}]) == [row["payload"]]
