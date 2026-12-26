"""Reports about a requested operation need the operation's own observation."""
import pytest

from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
from core.epistemics import what_her_record_refutes as checks
from interface.routes import chat_desktop_objective, chat_reply_repair


@pytest.fixture(autouse=True)
def no_judgment_by_entailment(monkeypatch):
    monkeypatch.setattr(checks, "_reader", lambda: pytest.fail("model judgment on the delivery path"))


@pytest.mark.parametrize(("request_text", "claim", "action", "target"), [
    ("Could you open the blue folder?", "I opened it.", "open_app", "blue folder"),
    ("Please close Calendar.", "I have closed it.", "close_app", "Calendar"),
    ("Please open Notes.", "It was opened by me.", "open_app", "Notes"),
    ("Could you move the ledger?", "I moved that.", "move_file", "ledger"),
])
def test_pronoun_binds_only_a_complete_direct_request(request_text, claim, action, target):
    attempt = {"tool": "desktop_task", "action": action, "object_ref": target, "ok": False}
    success = {**attempt, "ok": True, "effect_observed": True}
    unrelated = {**success, "object_ref": "other"}

    def check(receipts, asked=request_text, draft=claim):
        return checks.sentences_these_calls_refute(draft, receipts, asked, allow_inference=False)

    failed, = check([attempt, unrelated])
    assert failed.code == "failed_action_claim" and failed.inference_used is False
    pending, = check([attempt, {**attempt, "ok": True}])
    assert pending.code == "unconfirmed_action_claim"
    assert not check([attempt, success])
    assert not check([attempt], asked="Which folder do you mean?")
    assert not check([attempt], asked="She asked, “" + request_text + "”")
    assert not check([attempt], asked=request_text + " Then open the gate.")
    assert not check([attempt], draft="I found another one. " + claim)


@pytest.mark.asyncio
async def test_an_empty_desktop_run_cannot_supply_the_requested_effect():
    review = chat_desktop_objective._what_her_steps_leave
    for claim in ("I opened the ledger.", "I opened it."):
        assert await review("Open the ledger.", claim + " The code is 17.", []) == "The code is 17."
    assert await review("Open Notes.", "I opened Notes.", []) == ""
    for other in ("I opened the hatch.", "I opened it yesterday.", "I did not open it.",
                  "You opened it.", "If I opened it, the window would appear.", 'She said “I opened it.”'):
        assert await review("Open the ledger.", other, []) == other


def test_an_offer_is_not_a_checked_attempt_and_ambiguous_offers_stay_unbound():
    with bind_turn_evidence_custody(session_id="s", turn_id="t") as custody:
        assert custody.record_tools_offered(["open_app", "close_app"])
        def check():
            return checks.sentences_her_record_refutes("I opened it.", "Please open Notes.", allow_inference=False)
        missing, = check()
        assert missing.code == "unattempted_action_claim" and missing.record[0].tool == "open_app"
        assert custody.record_tools_offered(["open_url"])
        assert not check()


@pytest.mark.asyncio
async def test_delivery_rechecks_replaced_evidence_and_preserves_unrelated_prose():
    ask, claim, tail = "Please open Notes.", "I opened it.", "The idea is yours."
    draft = f"{claim} {tail}"
    attempt = {"tool": "desktop_task", "action": "open_app", "object_ref": "Notes", "ok": False}
    with bind_turn_evidence_custody(session_id="owner", turn_id="local-turn") as custody:
        assert custody.append_receipt(attempt)
        trace = {}
        assert await chat_reply_repair._what_her_record_leaves(ask, draft, trace) == tail
        assert trace["text_mutations"][-1]["method"] == "measured_sentence_excision"
        assert custody.append_receipt({**attempt, "ok": True, "effect_observed": True})
        assert await chat_reply_repair._what_her_record_leaves(ask, draft) == draft


@pytest.mark.asyncio
async def test_an_inference_alone_cannot_remove_a_sentence(monkeypatch):
    draft = "I found the example helpful."
    suggestion = checks.Refuted(draft, (checks.RecordLine("tool", "failed"),), inference_used=True)
    monkeypatch.setattr(checks, "sentences_her_record_refutes", lambda *args, **kwargs: [suggestion])
    assert await chat_reply_repair._what_her_record_leaves("Open the ledger.", draft) == draft


def test_a_refuted_pronoun_belongs_to_one_occurrence_even_when_the_words_repeat():
    from dataclasses import replace

    from interface.routes.chat_turn_evidence import _correct_unevidenced_action_claims as correct

    failed = {"tool": "desktop_task", "action": "open_app", "object_ref": "Notes", "ok": False}
    asked = "Please open Notes."
    claim = "I opened it."
    later = "A friend brought over a parcel. I opened it."
    for prefix in ("", "    ", "\n\t"):
        draft = prefix + claim + " " + later
        found = checks.sentences_these_calls_refute(draft, [failed], asked, allow_inference=False)
        assert len(found) == 1 and found[0].span == (len(prefix), len(prefix) + len(claim))
        assert correct(draft, asked, found) == prefix.lstrip("\n") + later
        assert correct(draft, asked, [replace(found[0], span=None)]) == draft
        changed = "Earlier today, " + draft
        assert correct(changed, asked, found) == changed


@pytest.mark.asyncio
async def test_a_changed_draft_is_read_again_before_an_old_finding_can_edit_it(monkeypatch):
    failed = {"tool": "desktop_task", "action": "open_app", "object_ref": "Notes", "ok": False}
    draft = "I opened it."
    corrected = "A friend brought over a parcel. I opened it."
    monkeypatch.setattr(chat_reply_repair, "_append_sensory_claim_correction", lambda *_: corrected)
    with bind_turn_evidence_custody(session_id="owner", turn_id="changed") as custody:
        assert custody.append_receipt(failed)
        assert await chat_reply_repair._through_the_record_off_the_loop("Please open Notes.", draft) == corrected
