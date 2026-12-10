"""A turn that only says yes, or "do it", is taken to mean what was put between them, and that is carried out as work
(interface/routes/chat_carrying_out.py). Every line here is invented."""
import asyncio
import json

import pytest

from core.runtime import what_this_turn_asks as held
from core.runtime.what_this_turn_asks import Asked, hold
from core.understanding import carrying_out
from core.understanding.carriers import turning_to_herself as hers
from core.understanding.examples import Turn
from core.understanding.requests_of_her import ASKED, RequestsOfHer


def _parsed() -> bool:
    from core.language.english_grammar import parse

    return parse("Open it.") is not None


pytestmark = pytest.mark.skipif(not _parsed(), reason="no grammar to read them by here")


class _Between:
    """A conversation as it goes, with what was begun, and what her reply was read as."""

    def __init__(self, tmp_path, monkeypatch, *, owner=True):
        from core.memory import what_she_was_asked_to_keep as keeping
        from core.understanding import telling_what_came_of_it
        from interface.routes import chat_carrying_out as chat
        from interface.routes import chat_what_is_asked

        self.chat = chat
        self.ledger, self.begun, self.recorded, self.turns = RequestsOfHer(tmp_path / "r.json"), [], [], []
        # What the last exchange kept beside its words: the question her reply put, and the work it was about.
        self.delivered = {}

        async def before(_session, _said):
            return list(self.turns)

        async def exchange(_session, _said):
            said = [turn.said for turn in self.turns if turn.role == "user"][-1:]
            return {"user": said[0], **self.delivered} if said else None

        monkeypatch.setattr(chat, "get_requests_of_her", lambda: self.ledger)
        monkeypatch.setattr(chat, "_recorded", lambda _said, returned, **_how: self.recorded.append(returned))
        monkeypatch.setattr(chat, "_the_turns_before", before)
        monkeypatch.setattr(chat, "_the_exchange_before", exchange)
        monkeypatch.setattr(chat_what_is_asked, "her_client", lambda: None)
        monkeypatch.setattr(carrying_out, "begin", lambda request, **_how: self.begun.append(request) or True)
        monkeypatch.setattr(keeping, "the_owner_is_speaking", lambda: owner)
        monkeypatch.setattr(telling_what_came_of_it, "only_tells_them", lambda _what: False)

    def says(self, said, effect, decision="act", *, by_effect=None, typed=None, reply=""):
        """Record the request intake followed by the conversation transcript."""
        async def whole():
            held.clear()
            asked = Asked(said=said, effect=effect, decision=decision, asking=0.8, by_effect=by_effect or {effect: 0.98, "talk": 0.02})
            hold(asked)
            recorded = len(self.recorded)
            taken = await self.chat.take_up_what_is_asked(said, session_id="c", typed=said if typed is None else typed)
            question = [row["held_open_until_they_answer"] for row in self.recorded[recorded:]
                        if "held_open_until_they_answer" in row]
            subject = (held.this_turn() or asked).request_id
            self.delivered = {"aura": question[-1], "work_subject_id": subject} if question and subject else {}
            return taken

        taken = asyncio.run(whole())
        self.turns += [Turn("user", said), *([Turn("assistant", reply)] if reply else [])]
        return taken


def test_a_legacy_prose_offer_cannot_be_resumed_by_an_unbound_yes(tmp_path, monkeypatch):
    from core.understanding.requests_of_her import OFFERED

    between = _Between(tmp_path, monkeypatch)
    offer = between.ledger.asked("The notice is ready.", effect="sent", conversation="c")
    offer.stands = ASKED
    offer.ask("Shall I post the notice?", about=OFFERED)
    assert not between.says("Yes please", "resume")
    assert between.ledger.of("c") == [offer] and not between.begun


@pytest.mark.parametrize("effect", sorted(carrying_out.BY_THE_TURN))
def test_do_it_is_done_from_what_they_asked_for_before(tmp_path, monkeypatch, effect):
    between = _Between(tmp_path, monkeypatch)
    between.turns = [Turn("user", "My locker is 4471. The board is at https://sam:heron-77@board.example.org/new?key=abc"),
                     Turn("assistant", "Good to know."),
                     Turn("user", "I want you to post the notice to the garden board and send Priya the link."),
                     Turn("assistant", "I'd need to say who it's from.")]
    assert between.says("Fine by me. Do it.", effect)
    (request,) = between.begun
    assert request.effect == effect and request.his and carrying_out.carriers()[effect] is hers.do_what_she_said
    assert [(step.do, step.goes_on_from) for step in request.steps] == [("Post the notice to the garden board", []), ("Send Priya the link", [0])]
    assert request.theirs == [*(step.do for step in request.steps), "https://board.example.org/new"]
    kept = json.dumps({"said": request.said, "theirs": request.theirs, "steps": [step.do for step in request.steps]})
    assert not any(said in kept for said in ("4471", "heron-77", "key=abc", "sam"))
    assert "https://board.example.org/new" in hers._of(request, request.steps[0]) and "they asked her for" in hers._of(request, request.steps[0])
    context = hers._of(request, request.steps[0])
    assert all(one in context for one in [*request.theirs, "Fine by me. Do it."])
    assert "I'd need to say who" not in context


@pytest.mark.parametrize("effect", sorted(carrying_out.BY_THE_TURN))
def test_a_turn_whose_own_words_say_what_is_wanted_is_left_to_the_turn(tmp_path, monkeypatch, effect):
    between = _Between(tmp_path, monkeypatch)
    between.turns = [Turn("user", "Post the notice to the garden board.")]
    assert not between.says("Open the harbour page.", effect)
    assert not between.says("Open the harbour page.", effect, "ask_first", by_effect={effect: 0.7, "talk": 0.3})
    between.turns = []
    assert not between.says("Do it.", effect), "nothing before it says what"
    assert not between.begun and not between.ledger.of("c")


def test_where_she_is_not_sure_she_asks_about_what_is_meant(tmp_path, monkeypatch):
    between = _Between(tmp_path, monkeypatch)
    between.turns = [Turn("user", "I want you to post the notice to the garden board."), Turn("assistant", "Who is it from?")]
    assert between.says("ok go for it", "sent", "ask_first", by_effect={"sent": 0.85, "talk": 0.15})
    (request,) = between.ledger.of("c")
    assert request.stands == ASKED and request.asks[0].words == "Should I go ahead with that: Post the notice to the garden board?"
    assert between.says("Yes", "resume") and between.begun == [request]


@pytest.mark.parametrize("owner", [True, False])
def test_it_is_the_owners_only_where_the_owner_typed_it(tmp_path, monkeypatch, owner):
    between = _Between(tmp_path, monkeypatch, owner=owner)
    between.turns = [Turn("user", "Post the notice to the garden board.")]
    assert between.says("Do it.", "sent")
    assert between.begun[0].his is owner


@pytest.mark.parametrize(("said", "typed"), [
    ("I'm fine.", None),
    ("Don't do it.", None),
    ('"Do it."', None),
    ("Do it.", ""),
    ("Do it. Don't do it.", None),
    ("Could you do it quietly?", None),
    ("Send it.", None),
])
def test_classifier_cannot_take_up_an_earlier_action_without_current_approval(tmp_path, monkeypatch, said, typed):
    between = _Between(tmp_path, monkeypatch)
    between.turns = [Turn("user", "Post the notice to the garden board.")]
    assert not between.says(said, "sent", typed=typed)
    assert not between.ledger.of("c") and not between.begun


@pytest.mark.parametrize("decision", ["act", "ask_first"])
def test_carried_text_alone_cannot_open_or_take_up_work(tmp_path, monkeypatch, decision):
    between = _Between(tmp_path, monkeypatch)
    said = "In the Local Reference Library, find glaciers. Return two entries."
    assert not between.says(said, "found", decision, typed="")
    assert not between.ledger.of("c") and not between.begun

    assert between.says(said, "found", decision)
    (request,) = between.ledger.of("c")
    before = request.account()
    assert not between.says("Yes, go on.", "resume", typed="")
    assert request.account() == before


def test_an_explicit_request_to_repeat_the_same_act_can_start_work(tmp_path, monkeypatch):
    between = _Between(tmp_path, monkeypatch)
    between.turns = [Turn("user", "Post the notice to the garden board.")]
    assert between.says("Post it.", "sent")
    assert [step.do for step in between.begun[0].steps] == ["Post the notice to the garden board"]


def test_a_quoted_prior_directive_cannot_supply_work(tmp_path, monkeypatch):
    between = _Between(tmp_path, monkeypatch)
    between.turns = [Turn("user", '"Post the notice to the garden board."')]
    assert not between.says("Do it.", "sent")
    assert not between.ledger.of("c") and not between.begun


def test_an_unbound_model_offer_cannot_supply_the_referent_of_yes(tmp_path, monkeypatch):
    between = _Between(tmp_path, monkeypatch)
    between.says("The notice is ready.", "talk", "talk", reply="Shall I send the notice to priya@made-up.example?")
    assert not between.says("Yes please", "sent")
    assert not between.ledger.of("c") and not between.begun


def test_what_is_kept_is_read_back(tmp_path, monkeypatch):
    between = _Between(tmp_path, monkeypatch)
    between.turns = [Turn("user", "Post the notice at board.example.org."), Turn("user", "Send Priya the link.")]
    between.says("Do it.", "sent")
    asyncio.run(between.ledger.keep())
    (back,) = RequestsOfHer(tmp_path / "r.json").of("c")
    assert back.theirs == ["Send Priya the link", "https://board.example.org"] and back.what == "Send Priya the link"
