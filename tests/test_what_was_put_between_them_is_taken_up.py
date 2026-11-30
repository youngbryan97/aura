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
from core.understanding.requests_of_her import ASKED, CUT_SHORT, SET_ASIDE, RequestsOfHer
from core.understanding.what_she_says_she_does import HERS


def _parsed() -> bool:
    from core.language.english_grammar import parse

    return parse("Open it.") is not None


pytestmark = pytest.mark.skipif(not _parsed(), reason="no grammar to read them by here")


class _Reads:
    """A reader that reads as it is told to."""

    def __init__(self, **kinds):
        self.kinds = kinds

    async def read(self, *_args, **_how):
        return self.kinds or None


class _Between:
    """A conversation as it goes, with what was begun, and what her reply was read as."""

    def __init__(self, tmp_path, monkeypatch, *, owner=True):
        from core.memory import what_she_was_asked_to_keep as keeping
        from core.understanding import telling_what_came_of_it, what_she_says_she_does
        from interface.routes import chat_carrying_out as chat
        from interface.routes import chat_what_is_asked

        self.chat, self.monkeypatch, self.reads = chat, monkeypatch, what_she_says_she_does
        self.ledger, self.begun, self.recorded, self.turns = RequestsOfHer(tmp_path / "r.json"), [], [], []

        async def before(_session, _said):
            return list(self.turns)

        async def words(_session, _said):
            return [turn.said for turn in self.turns if turn.role == "user"][-1:]

        async def nobody():
            return None

        monkeypatch.setattr(chat, "get_requests_of_her", lambda: self.ledger)
        monkeypatch.setattr(chat, "_recorded", lambda _said, returned, **_how: self.recorded.append(returned))
        monkeypatch.setattr(chat, "_the_turns_before", before)
        monkeypatch.setattr(chat, "_the_words_before", words)
        monkeypatch.setattr(chat, "nobody_waiting", nobody)
        monkeypatch.setattr(chat_what_is_asked, "her_client", lambda: None)
        monkeypatch.setattr(carrying_out, "begin", lambda request, **_how: self.begun.append(request) or True)
        monkeypatch.setattr(keeping, "the_owner_is_speaking", lambda: owner)
        monkeypatch.setattr(telling_what_came_of_it, "only_tells_them", lambda _what: False)

    def says(self, said, effect, decision="act", *, by_effect=None, typed=None, reply="", reads=None, undertakes=None):
        """A turn of theirs read so, and her reply, read as ``reads`` and what it undertakes; whether it was taken up."""
        self.monkeypatch.setattr(self.reads, "get_what_she_says_she_does", lambda: _Reads(**(reads or {"none": 1.0})))
        self.monkeypatch.setattr(self.reads, "get_what_she_undertakes", lambda: _Reads(**(undertakes or {HERS: 1.0})))

        async def whole():
            held.clear()
            asked = Asked(said=said, effect=effect, decision=decision, asking=0.8, by_effect=by_effect or {effect: 0.98, "talk": 0.02})
            hold(asked)
            taken = await self.chat.take_up_what_is_asked(said, session_id="c", typed=said if typed is None else typed)
            if reply and not taken:
                await self.chat._keep_her_word(reply, said, asked, session_id="c", his=True)
            return taken

        taken = asyncio.run(whole())
        self.turns += [Turn("user", said), *([Turn("assistant", reply)] if reply else [])]
        return taken


OFFERS = {"offers": 0.9, "none": 0.1}


def test_what_she_offers_is_held_and_a_yes_begins_it(tmp_path, monkeypatch):
    """LIVE 30 November 2026 an offer of hers was held nowhere, and an old program was taken up in its place."""
    between = _Between(tmp_path, monkeypatch)
    old = between.ledger.asked("Make a tide clock.", effect="program", conversation="c")
    old.stands = CUT_SHORT
    assert not between.says("The notice is ready.", "talk", "talk", reads=OFFERS,
                            reply="I could open the garden board and post the notice. Would you like me to?")
    (offer,) = [one for one in between.ledger.of("c") if one is not old]
    assert offer.stands == ASKED and offer.effect == HERS and offer.his and not between.begun
    assert [step.do for step in offer.steps] == ["Open the garden board", "Post the notice"]
    assert between.says("Sounds good to me", "resume", "ask_first", by_effect={"resume": 0.6, "talk": 0.4})
    assert between.begun == [offer] and offer.waits_on() is None and old.stands == CUT_SHORT
    assert between.recorded[-1]["for"] == "Open the garden board and Post the notice"


def test_a_yes_to_nothing_in_doubt_begins_nothing(tmp_path, monkeypatch):
    between = _Between(tmp_path, monkeypatch)
    between.says("The notice is ready.", "talk", "talk", reads=OFFERS, reply="Shall I post the notice?")
    assert not between.says("The soup's lovely.", "resume", "ask_first", by_effect={"resume": 0.26, "talk": 0.69})
    (offer,) = between.ledger.of("c")
    assert offer.stands == ASKED and not between.begun


def test_the_latest_offer_is_the_one_a_yes_is_to(tmp_path, monkeypatch):
    between = _Between(tmp_path, monkeypatch)
    between.says("The notice is ready.", "talk", "talk", reads=OFFERS, reply="Shall I post the notice?")
    between.says("Hm, the fern's dry.", "talk", "talk", reads=OFFERS, reply="Shall I set a reminder to water the fern?")
    first, second = between.ledger.of("c")
    assert first.stands == SET_ASIDE and second.stands == ASKED
    assert between.says("Yes", "resume") and between.begun == [second]


def test_an_offer_waits_as_long_as_she_can_see_where_she_made_it(tmp_path, monkeypatch):
    from core.conversation import delivered_history

    monkeypatch.setattr(delivered_history, "VISIBLE_CONVERSATION_EXCHANGES", 3)
    between = _Between(tmp_path, monkeypatch)
    between.says("The notice is ready.", "talk", "talk", reads=OFFERS, reply="Shall I post the notice?")
    (offer,) = between.ledger.of("c")
    for said in ("It rained.", "The soup's lovely.", "The fern's dry."):
        between.says(said, "talk", "talk")
        assert offer.stands == ASKED
    between.says("It stopped.", "talk", "talk")
    assert offer.stands == SET_ASIDE and offer.waits_on() is None


@pytest.mark.parametrize(("undertakes", "holds"), [({"other": 1.0}, False), ({"document_read": 1.0}, False), ({"program_changed": 1.0}, False),
                                                  ({"program": 1.0}, True), ({"found": 1.0}, True), ({HERS: 1.0}, True)])
def test_only_what_there_is_a_way_to_do_is_held(tmp_path, monkeypatch, undertakes, holds):
    between = _Between(tmp_path, monkeypatch)
    between.says("I'm bored.", "talk", "talk", reads=OFFERS, undertakes=undertakes, reply="Shall I make you a little game?")
    assert len(between.ledger.of("c")) == holds
    # What has steps of its own works them out.
    assert all(bool(one.steps) == (one.effect == HERS) for one in between.ledger.of("c"))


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
    kept = json.dumps(request.__dict__, default=lambda one: one.__dict__)
    assert not any(said in kept for said in ("4471", "heron-77", "key=abc", "sam"))
    assert "https://board.example.org/new" in hers._of(request, request.steps[0]) and "they asked her for" in hers._of(request, request.steps[0])
    # What they asked for, and an address they named, is ground for what an act is given, as what they say now is.
    ground = hers._not_hers(request, request.steps[0])
    assert all(one in ground for one in [*request.theirs, "Fine by me. Do it."])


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


@pytest.mark.parametrize(("owner", "typed", "his"), [(True, None, True), (True, "  ", False), (False, None, False)])
def test_it_is_the_owners_only_where_the_owner_typed_it(tmp_path, monkeypatch, owner, typed, his):
    between = _Between(tmp_path, monkeypatch, owner=owner)
    between.turns = [Turn("user", "Post the notice to the garden board.")]
    assert between.says("Do it.", "sent", typed=typed)
    assert between.begun[0].his is his


def test_what_she_offered_is_no_ground_for_what_an_act_is_given(tmp_path, monkeypatch):
    """Her model wrote the offer: an address in it, or a name, may be nobody's."""
    between = _Between(tmp_path, monkeypatch)
    between.says("The notice is ready.", "talk", "talk", reads=OFFERS, reply="Shall I send the notice to priya@made-up.example?")
    (offer,) = between.ledger.of("c")
    between.says("Yes please", "resume")
    assert offer.steps[0].do == "Send the notice to priya@made-up.example"
    assert "made-up" not in hers._not_hers(offer, offer.steps[0]) and "Yes please" in hers._not_hers(offer, offer.steps[0])


def test_what_is_kept_is_read_back(tmp_path, monkeypatch):
    between = _Between(tmp_path, monkeypatch)
    between.turns = [Turn("user", "Post the notice at board.example.org."), Turn("user", "Send Priya the link.")]
    between.says("Do it.", "sent")
    asyncio.run(between.ledger.keep())
    (back,) = RequestsOfHer(tmp_path / "r.json").of("c")
    assert back.theirs == ["Send Priya the link", "https://board.example.org"] and back.what == "Send Priya the link"
