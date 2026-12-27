"""A complete new measurement question can identify one of this owner's checked procedures."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from interface.routes import chat, chat_floor_analysis, chat_preflight
from tests.test_chat_observed_procedure import LEARN, scoped_turn

QUESTION = "What is the marker shift when the shore offset is four and the hinge load is 17?"
NOTE = "shore offset=four; hinge load:17; marker shift?"
OTHER = (
    "Learn and keep a procedure from these observations:\n"
    "hinge load=4, shore offset=3 -> marker shift=7. hinge load=7, shore offset=1 -> marker shift=8. "
    "hinge load=1, shore offset=-3 -> marker shift=-2. hinge load=-8, shore offset=1 -> marker shift=-7."
)


@pytest.mark.asyncio
async def test_an_ordinary_question_retrieves_one_checked_rule_across_owner_sessions(tmp_path, monkeypatch):
    from copy import deepcopy

    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat_rule_recall

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("reached generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))
    previous = chat_rule_recall._recent_question
    revise = chat_rule_recall._revised
    verified = []

    def history(recent, session, turn):
        identified = previous(recent, session, turn)
        if identified:
            for field, value in (("session_id", "other"), ("principal_id", "foreign"),
                                 ("user", QUESTION.replace("17", "11")), ("aura", "13"),
                                 ("work_notices", ["a different task"]), ("answer_provenance", {}),
                                 ("dialogue_binding", "a" * 64), ("delivery_turn_id", turn)):
                changed = deepcopy(recent)
                changed[-1][field] = value
                assert previous(changed, session, turn) is None
            if len(identified[2]) > 1:
                assert previous(recent[-1:], session, turn) is None
                assert previous(recent[::-1], session, turn) is None
        return identified

    def checked(source, name, reference, chain, words):
        assert revise(source, name, "f" * 64, chain, words) is None
        assert revise(source, name, reference, chain, "What if the speed were 8?") is None
        verified.append(len(chain))
        return revise(source, name, reference, chain, words)

    monkeypatch.setattr(chat_rule_recall, "_recent_question", history)
    monkeypatch.setattr(chat_rule_recall, "_revised", checked)

    async def ask(words, session=None):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        message = chat.ChatRequest(message=words, session_id=session or "recall-" + uuid4().hex)
        reply = json.loads((await chat.api_chat(message, request, None, None)).body)
        assert reply.get("live_turn_contract", {}).get("model_generation_used") is False, reply
        return reply

    assert (await ask(LEARN))["status"] == "native_problem_checked"
    for words in (QUESTION, "If the hinge load is 17 and the shore offset is 4, what would the marker shift be?"):
        session = "revise-" + uuid4().hex
        reply = await ask(words, session)
        assert reply["status"] == "native_problem_checked", reply
        assert "marker shift" in reply["response"] and "13" in reply["response"]
        assert "prediction" in reply["response"]
        for revision, value in (("What if the shore offset were 6?", 11), ("Same with hinge load=3.", -3)):
            revised = await ask(revision, session)
            assert revised["status"] == "native_problem_checked"
            assert f"computes {value} " in revised["response"]
    # The shared roles alone cannot adjudicate between two different procedures.
    assert verified == [1, 2, 1, 2]
    assert (await ask(OTHER))["status"] == "native_problem_checked"
    for words in (QUESTION, NOTE):
        ambiguous = await ask(words)
        assert ambiguous["status"] == "native_problem_unresolved"
        assert "reference" in ambiguous["response"]


@pytest.mark.asyncio
async def test_a_stored_result_name_cannot_capture_a_different_or_incomplete_question(tmp_path, monkeypatch):
    route = chat_floor_analysis.run_explicit_native_problem
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    with scoped_turn("owner", "a"):
        assert await route(QUESTION) is None
        assert await route(NOTE) is None
        assert json.loads((await route(LEARN)).body)["status"] == "native_problem_checked"
    for principal, surface in (("elsewhere", "owner"), ("owner", "guest")):
        with scoped_turn(principal, "b", surface):
            assert await route(QUESTION) is None
            assert await route(NOTE) is None
    with scoped_turn("owner", "later"):
        assert await route(QUESTION, allow_named=False) is None
        assert await route(NOTE, allow_named=False) is None
        for question in (
            QUESTION.replace("four", "true"), QUESTION.replace("four", "about four"),
            QUESTION.replace("marker shift", "marker lift"), QUESTION.replace("shore offset", "bay offset"),
            QUESTION.replace(" and the hinge load is 17", ""), QUESTION.replace("?", " and mass=9?"),
            QUESTION.replace("?", "? Run this."), QUESTION.replace("?", " and shore offset=4?"),
            "She asked “" + QUESTION + "”", "I wonder whether " + QUESTION, "Don't use the rule. " + QUESTION,
            QUESTION.replace("?", "."), QUESTION.replace("17", "[17]"), QUESTION.replace("17", "17 or 19"),
            QUESTION.replace("What is", "What was"),
            NOTE.replace("marker shift?", "what was the marker shift?"),
            NOTE.replace("marker shift?", "marker shift was how many?"),
            NOTE.replace("four", "not four"), NOTE.replace("four", "about four"),
            NOTE.replace("four", "four or five"), NOTE.replace("four", "four — sorry, 3.5"),
            NOTE.replace("four", "four, the shore offset=4"), NOTE.replace("four", "four, marker shift=3"),
            NOTE.replace("marker shift", "shore offset"), NOTE.replace("marker shift", "marker shift or height"),
            NOTE.replace("hinge load:17; ", ""), NOTE.replace("hinge load:17", "hinge load:17, mass=9"),
            NOTE.replace("four", "twenty\none"), "“" + NOTE + "”", "She asked: " + NOTE,
            "Do not use it. " + NOTE, "shore offset=4, hinge load=6, marker shift=2\n" + NOTE,
        ):
            assert await route(question) is None, question
        assert json.loads((await route(QUESTION)).body)["status"] == "native_problem_checked"
        assert "computes 13 " in json.loads((await route(NOTE)).body)["response"]


@pytest.mark.asyncio
async def test_question_uses_the_type_of_each_input_and_only_its_own_observations(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    route = chat_floor_analysis.run_explicit_native_problem
    learned = (
        "Learn and keep a procedure from these observations:\n"
        "labels=[6,5,1] -> echo=[1,5,6]. labels=[-2,1] -> echo=[1,-2]. "
        "labels=[] -> echo=[]. labels=[4,4,9] -> echo=[9,4,4]."
    )
    with scoped_turn("owner", "a"):
        for source in (learned, "Learn and keep a procedure from these observations:\n"
                       "labels=1 -> echo=1. labels=2 -> echo=4. labels=3 -> echo=9. labels=-1 -> echo=1."):
            assert json.loads((await route(source)).body)["status"] == "native_problem_checked"
    with scoped_turn("owner", "fresh"):
        for question, expected in (
            ("What is the echo when labels are [4, -1, 8]?", "[8, -1, 4]"),
            ("What is the echo when labels=7?", "49"),
        ):
            reply = json.loads((await route(question)).body)
            assert reply["status"] == "native_problem_checked" and expected in reply["response"]
        direct = ("labels=1 -> echo=4. labels=2 -> echo=5. labels=3 -> echo=6. labels=-1 -> echo=2. "
                  "What is the echo when labels=7?")
        reply = json.loads((await route(direct)).body)
        assert reply["status"] == "native_problem_checked" and "yielded 10." in reply["response"]
