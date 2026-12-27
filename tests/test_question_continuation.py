"""Reuse checked premises without copying an answer into the next computation."""

from uuid import uuid4

import pytest

from core.cognition.question_continuation import continue_question
from core.cognition.whole_question_problem import work_whole_question
from tests.test_kept_trial_chat import ask_trial  # noqa: F401
from tests.test_stated_labels import FACTS, LABELS

pytestmark = pytest.mark.usefixtures("grammars_loaded")

EQUATIONS = "If $p+q=12$ and $pq=27$, what is $p^3+q^3$?"
NEW_CASE = 'Omar painted "Sea". Ari framed "Sea". Would Omar qualify?'


@pytest.mark.parametrize(("source", "next_question", "answer"), [
    (EQUATIONS, "What is $p^2+q^2$?", "90"),
    (EQUATIONS, "What is $1/(p+q)$?", "1/12"),
    ("If $x^2=2$, what is $x^4$?", "What is $1/x^2$?", "1/2"),
    ("What is intake? Intake plus reserve is ten. Intake is four.", "What is reserve?", "6"),
    ("The sum of intake and reserve is ten. Intake is four.", "What is reserve?", None),
    ("The sum of intake and reserve is ten. Intake is four. What is intake?",
     "What is the product of intake and reserve?", "24"),
    (FACTS + LABELS, NEW_CASE, "includes Omar"),
    (FACTS + LABELS, 'Omar painted "Sea". Would Omar qualify?', "excludes Omar"),
])
def test_rebinding_replays_only_the_previous_premises(source, next_question, answer):
    merged = continue_question(source, next_question)
    if answer is None:
        assert merged is None
        return
    assert merged
    result = work_whole_question({"text": merged})
    assert answer in result[1] and result[-1]["status"] == "proved"


@pytest.mark.parametrize(("source", "next_question"), [
    (EQUATIONS, "What is $p^2+r^2$?"),
    (EQUATIONS, "What is $p+q$? Also email it."),
    (EQUATIONS, "What is $p+q$? What is $pq$?"),
    (EQUATIONS, "What is $42$?"),
    (EQUATIONS, "What is $1/(p-q)$?"),
    (EQUATIONS, "What is $p+q$, given $p=9$?"),
    (FACTS + LABELS, 'Omar painted "Kite". Would Omar qualify?'),
    (FACTS + LABELS, NEW_CASE.replace("qualify", "pass")),
    (FACTS + LABELS, NEW_CASE.replace("painted", "tested")),
    (FACTS + LABELS, '"Would Omar qualify?"'),
    (FACTS + LABELS, "Would Mira qualify?"),
    (FACTS + LABELS, "Would Sora qualify?"),
    (FACTS + LABELS, "Jon qualifies. " + NEW_CASE),
    (FACTS + LABELS, "Send this. " + NEW_CASE),
])
def test_mixed_ambiguous_or_unconnected_followups_remain_unbound(source, next_question):
    assert continue_question(source, next_question) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cases", [
    [(EQUATIONS, "756"), ("What is $p^2+q^2$?", "90"), ("What is $p^4+q^4$?", "6642")],
    [(FACTS + LABELS, "includes Sora"), (NEW_CASE, "includes Omar"),
     ('Luca painted "Shore". Would Luca qualify?', "excludes Luca")],
])
async def test_delivered_chain_rechecks_scope_wording_and_reply_on_every_turn(ask_trial, monkeypatch, cases):
    from interface.routes import chat_question_continuation as follow

    check = follow.continue_from_exchanges
    checked = []

    def trace(history, said, session, turn):
        result = check(history, said, session, turn)
        assert result is not None
        assert check(history, said, session + "-other", turn) is None
        assert check(history, said, session, history[-1]["delivery_turn_id"]) is None
        assert check(history, said, session, "") is None
        for position, original in enumerate(history):
            for key, value in (("user", "Different text."), ("aura", "An edited answer."),
                               ("answer_provenance", None), ("said_after", ["An interruption."])):
                edited = list(history)
                edited[position] = {**original, key: value}
                assert check(edited, said, session, turn) is None
        if len(history) > 1:
            assert check(history[1:], said, session, turn) is None
            assert check(history[::-1], said, session, turn) is None
        checked.append(result[1])
        return result

    monkeypatch.setattr(follow, "continue_from_exchanges", trace)
    session = uuid4().hex
    for words, expected in cases:
        reply = await ask_trial(words, session)
        assert reply["status"] == "native_problem_checked", reply
        assert expected in reply["response"]
    assert len(set(checked)) == 2
