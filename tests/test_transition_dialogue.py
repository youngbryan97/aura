"""The checked finite policy reaches chat without asking a generator."""

import json
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.cognition.native_problem import native_directive_input
from tests.test_transition_account import ACCOUNT

SHORTHAND_ACCOUNT = (
    'At “draft”, the only controls were “review” and “cancel”. '
    'At “draft” I tried “review” and reached “read” (“read” offa “draft” via “review”). '
    'At “read” I tried “sign” and reached “marked” (“marked” offa “read” via “sign”). '
    'At “draft” I tried “cancel” and reached “lost” (“lost” offa “draft” via “cancel”). '
    'At “read” I could only “sign”. At “marked” I could only “file”. '
    'At “lost” the trial ended. At “archived” the trial ended. '
    'Can I guarantee reaching “archived” from “draft”?'
)
SHORTHAND_ANSWER = '“archived” offa “marked” via “file”.'


def test_the_registered_reader_preserves_the_entire_problem():
    assert json.loads(native_directive_input(ACCOUNT))["inputs"] == {"text": ACCOUNT}
    assert native_directive_input("\n " + ACCOUNT + "  ") == native_directive_input(ACCOUNT)


@pytest.mark.asyncio
async def test_a_plain_chat_request_returns_policy_and_open_observations(tmp_path, monkeypatch):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *args, **kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))

    async def ask(text, session=None):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        response = await chat.api_chat(chat.ChatRequest(message=text, session_id=session or uuid4().hex), request, None, None)
        reply = json.loads(response.body)
        assert reply["live_turn_contract"]["model_generation_used"] is False, reply
        return reply

    checked = await ask(ACCOUNT)
    assert checked["status"] == "native_problem_checked", checked
    assert 'An optimal first action is "inspect".' in checked["response"]
    assert "```aura-policy" in checked["response"]
    open_result = await ask(ACCOUNT.replace("At “ready” I tried “file” and got to “archived”. ", ""))
    assert open_result["status"] == "native_problem_unresolved", open_result
    assert "unobserved choice is 'file' at 'ready'" in open_result["response"]
    assert open_result["response"].endswith("Which state did you reach when you tried 'file' at 'ready'?")

    from copy import deepcopy

    from interface.routes import chat_floor_analysis as route

    assess = route._continued_trials
    seen = []

    def verify(history, words, session):
        result = assess(history, words, session)
        if result:
            if words == SHORTHAND_ANSWER:
                assert json.loads(result[0])["inputs"]["text"] == SHORTHAND_ACCOUNT + " " + words
                assert assess(history, words.replace("“file”", "“sign”"), session) is None
                assert assess(history, words.replace("“archived”", "“elsewhere”"), session) is None
                assert assess(history, words.replace("“marked”", "“draft”"), session) is None
                assert assess(history, words.replace("offa", "never offa"), session) is None
                assert assess(history, 'As a joke, ' + words, session) is None
                assert assess(history, words, "another-session") is None
            for index in range(len(history)):
                for key, value in (
                    ("measurement_problem_sha256", "a" * 64), ("answer_provenance", {}),
                    ("session_id", "elsewhere"), ("principal_id", "somebody else"),
                    ("work_notices", ["another action"]), ("dialogue_binding", "a" * 64),
                    ("aura", "Which state?"), ("user", "I reached “other”."),
                ):
                    tampered = deepcopy(history)
                    tampered[index][key] = value
                    assert assess(tampered, words, session) is None, (index, key)
            if len(history) == 2:
                assert assess(history[1:], words, session) is None
                assert assess(history[::-1], words, session) is None
            seen.append(len(history))
        return result

    monkeypatch.setattr(route, "_continued_trials", verify)
    session = uuid4().hex
    partial = ACCOUNT.replace("At “ready” I could only “file”. ", "").replace(
        "At “ready” I tried “file” and got to “archived”. ", "",
    )
    missing = await ask(partial, session)
    assert missing["status"] == "native_problem_unresolved" and "Which controls" in missing["response"]
    trial = await ask("Only “file”.", session)
    assert trial["status"] == "native_problem_unresolved" and "Which state" in trial["response"]
    result = await ask("I got to “archived”.", session)
    assert result["status"] == "native_problem_checked" and "```aura-policy" in result["response"]
    assert seen == [1, 2]

    from tests.test_paired_wording import NOTES

    learned = await ask(NOTES)
    assert learned["status"] == "native_problem_checked", learned
    assert "after, before, action" in learned["response"] and "```aura-policy" in learned["response"]
    assert 'An optimal first action is "review".' in learned["response"]

    session = uuid4().hex
    pending = await ask(SHORTHAND_ACCOUNT, session)
    assert pending["status"] == "native_problem_unresolved", pending
    assert "Which state did you reach when you tried 'file' at 'marked'?" in pending["response"]
    final = await ask(SHORTHAND_ANSWER, session)
    assert final["status"] == "native_problem_checked", final
    assert "```aura-policy" in final["response"]
    assert 'An optimal first action is "review".' in final["response"]
    assert seen == [1, 2, 1]

    from tests.test_parallel_wording import EVENTS, account, note

    session = uuid4().hex
    separated = account([note(EVENTS[i]) for i in (1, 2, 0)])
    pending = await ask(separated.replace('At “marked” I could only “file”. ', ''), session)
    assert pending["status"] == "native_problem_unresolved" and "Which controls" in pending["response"]
    trial = await ask('Only “file”.', session)
    assert trial["status"] == "native_problem_unresolved" and "Which state" in trial["response"]
    result = await ask(note(EVENTS[3]), session)
    assert result["status"] == "native_problem_checked" and "matched 3 records" in result["response"]
    assert 'An optimal first action is "review".' in result["response"]
    assert seen == [1, 2, 1, 1, 2]

    from tests.test_constrained_wording import ROWS, line, report

    session = uuid4().hex
    pending = await ask(report(rows=ROWS[:3]), session)
    assert pending["status"] == "native_problem_unresolved" and "Which state" in pending["response"]
    result = await ask(line(ROWS[-1]), session)
    assert result["status"] == "native_problem_checked" and "first two entries" in result["response"]
    assert 'An optimal first action is "arm".' in result["response"]
    assert seen == [1, 2, 1, 1, 2, 1]

    from tests.test_constrained_wording import MIXED

    session = uuid4().hex
    pending = await ask(MIXED, session)
    assert pending["status"] == "native_problem_unresolved" and "'put away' at 'tagged'" in pending["response"]
    result = await ask("put away @ tagged got out tray.", session)
    assert result["status"] == "native_problem_checked" and "2 recurring wordings" in result["response"]
    assert 'An optimal first action is "cut".' in result["response"]
    assert seen == [1, 2, 1, 1, 2, 1, 1]

    from interface.routes import chat_trial_transfer
    from tests.test_transfer_trial_syntax import new_account

    transfer = chat_trial_transfer.transfer_trials
    checked_sources = []

    def inspect_transfer(entry, words, session, turn):
        result = transfer(entry, words, session, turn)
        if result is not None:
            checked_sources.append(entry["user"])
            for key, value in (
                ("answer_incomplete", True), ("work_notices", ["intervening work"]),
                ("principal_id", "another owner"), ("answer_provenance", {}),
                ("user", entry["user"].replace("arm", "swivel").replace("next", "advance")),
            ):
                changed = deepcopy(entry)
                changed[key] = value
                assert transfer(changed, words, session, turn) is None
            assert transfer(entry, words, "another-session", turn) is None
        return result

    monkeypatch.setattr(chat_trial_transfer, "transfer_trials", inspect_transfer)
    session = uuid4().hex
    source = report()
    assert (await ask(source, session))["status"] == "native_problem_checked"
    final = await ask(new_account(), session)
    assert final["status"] == "native_problem_checked", final
    assert "earlier field order" in final["response"] and 'An optimal first action is "ask".' in final["response"]

    session = uuid4().hex
    assert (await ask(source, session))["status"] == "native_problem_checked"
    unfinished = new_account().replace(
        'At “inside” the trial ended.',
        'At “inside” I could only “confirm”. At “all set” the trial ended.',
    ).replace('reaching “inside”', 'reaching “all set”')
    observations, question_start, tail = unfinished.partition("Can I guarantee")
    unfinished = question_start + tail + "\n" + observations.strip().removesuffix(".").replace(". ", "\n")
    reply = await ask(unfinished, session)
    assert reply["status"] == "native_problem_unresolved", reply
    assert "'confirm' at 'inside'" in reply["response"]
    final = await ask("welp, all set offa inside w/ confirm.", session)
    assert final["status"] == "native_problem_checked", final
    assert "earlier field order" in final["response"] and "aura-policy" in final["response"]
    assert checked_sources == [source, source]

    session = uuid4().hex
    assert (await ask(source, session))["status"] == "native_problem_checked"
    assert "'confirm' at 'inside'" in (await ask(unfinished, session))["response"]
    inventory = await ask("I reached “inspection”.", session)
    assert inventory["status"] == "native_problem_unresolved", inventory
    assert "Which controls were available at 'inspection'" in inventory["response"]
    next_trial = await ask("Only “approve”.", session)
    assert next_trial["status"] == "native_problem_unresolved", next_trial
    assert "Which state did you reach when you tried 'approve' at 'inspection'?" in next_trial["response"]
    complete = await ask("welp, all set offa inspection w/ approve.", session)
    assert complete["status"] == "native_problem_checked", complete
    assert "earlier field order" in complete["response"] and "in 4 actions" in complete["response"]

    from tests.test_continuous_trial_wording import account as record_log
    from tests.test_continuous_trial_wording import entry

    states = ("fresh copy", "fixed", "packed", "issued")
    records = [entry(a, b, (2, 0, 1)) for a, b in pairwise(states)]
    session = uuid4().hex
    question = await ask(record_log(states, records, "My trial log:"), session)
    assert question["status"] == "native_problem_unresolved", question
    assert records[0] in question["response"] and records[2] not in question["response"]
    reply = await ask('At “fresh copy” I tried “next” and reached “fixed”', session)
    assert reply["status"] == "native_problem_checked", reply
    assert "in 3 actions" in reply["response"] and "aura-policy" in reply["response"]
    recover = chat_trial_transfer.clarified_trial_source
    recovered = {}

    def check_clarification(history, following, session, turn):
        result = recover(history, following, session, turn)
        if result:
            assert "Entry 1 means" in result[0]
            assert recover(history[1:], following, session, turn) is None
            assert recover(history, following, "another-session", turn) is None
            for index in range(len(history)):
                for key, value in (("user", "At “fixed” I tried “next” and reached “packed”."),
                                   ("answer_provenance", {}), ("work_notices", ["other"]),
                                   ("principal_id", "someone else"), ("answer_incomplete", True)):
                    changed = deepcopy(history)
                    changed[index][key] = value
                    assert recover(changed, following, session, turn) is None
            # The outer verification also probes a damaged digest on the
            # subsequent task. Reconstructing the same source twice is fine,
            # but neither the source nor the accepted chain may change.
            identity = result[0], tuple(entry["dialogue_binding"] for entry in result[1])
            assert recovered.setdefault(following, identity) == identity
        return result

    monkeypatch.setattr(chat_trial_transfer, "clarified_trial_source", check_clarification)
    renamed = unfinished.replace("welp, ", "ok ").replace(" offa ", " via ").replace(" w/ ", " sorta ")
    pending = await ask(renamed, session)
    assert pending["status"] == "native_problem_unresolved" and "'confirm' at 'inside'" in pending["response"]
    reused = await ask("ok all set via inside sorta confirm", session)
    assert reused["status"] == "native_problem_checked", reused
    assert "earlier field order" in reused["response"] and 'first action is "ask"' in reused["response"]
    assert "fresh copy" not in reused["response"]
    assert list(recovered) == [0, 1] and recovered[0][0] == recovered[1][0]
    assert len(recovered[0][1]) == 2 and recovered[0][1] == recovered[1][1][:-1]
    checked = await ask(record_log(states, records))
    assert checked["status"] == "native_problem_checked", checked
    assert "continuous run" in checked["response"] and "in 3 actions" in checked["response"]

    from tests.test_mixed_trial_transfer import accounts

    source, target = accounts()
    session = uuid4().hex
    assert (await ask(source, session))["status"] == "native_problem_checked"
    result = await ask(target, session)
    assert result["status"] == "native_problem_checked", result
    assert "earlier field orders" in result["response"] and 'first action is "press"' in result["response"]
    assert checked_sources[-1] == source


@pytest.mark.parametrize("kind", ["observe", "observe_outcome"])
def test_learned_trial_reply_uses_the_requested_source_and_action(kind):
    from core.cognition.transition_account import learned_trial_reply

    gap = {"kind": kind, "state": "marked", "action": "file"}
    answer = learned_trial_reply(SHORTHAND_ANSWER, gap, SHORTHAND_ACCOUNT)
    assert answer == SHORTHAND_ANSWER
    assert learned_trial_reply(SHORTHAND_ANSWER, gap, ACCOUNT) is None
    assert learned_trial_reply(SHORTHAND_ANSWER, gap | {"kind": "observe_actions"}, SHORTHAND_ACCOUNT) is None


def test_a_new_destination_in_a_report_cannot_supply_a_label_for_transferred_shorthand():
    from core.cognition.transition_account import decode_account, learned_trial_reply
    from core.cognition.worked_apart import settle_transition_account
    from tests.test_constrained_wording import report
    from tests.test_transfer_trial_syntax import new_account

    source = report()
    target = new_account().replace('only “ask”', 'only “ask” or “wait”')
    gap = settle_transition_account({"text": target, "wording_source": source})[3]["next_observation"]
    short = "welp, lobby offa front desk w/ wait."
    assert learned_trial_reply(short, gap, target, wording_source=source) is None
    arrival = ' At “front desk” I tried “wait” and reached “lobby”.'
    expanded = target + arrival
    receipt = settle_transition_account({"text": expanded, "wording_source": source})[3]
    assert receipt["status"] == "unresolved" and receipt["missing_action_inventories"] == ["lobby"]
    assert decode_account(expanded + " " + short, wording_source=source) is None
    paired = expanded.removesuffix(".") + f" ({short.removesuffix('.')})."
    assert decode_account(paired, wording_source=source) is None
    wrong_action = target + arrival.replace("“wait”", "“check in”")
    assert decode_account(wrong_action, wording_source=source) is None
    stopped = expanded + ' At “lobby” the trial ended.'
    assert settle_transition_account({"text": stopped, "wording_source": source})[3]["status"] == "proved"
