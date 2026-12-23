"""A procedure she has proven answers a problem of its kind by itself, and says nothing where the problem was changed.

From 14 December 2026 a kept answer needed a checker that could reach it again from the request. There is none for most kinds, so
a plan she had worked out rightly in 0.1 seconds was dropped and her model spent 227 seconds on the problem.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from chat_lane_support import patch_chat_lane

from core.learning.procedures_from_solved_examples import ProcedureBook, Signature
from core.learning.what_a_proof_covers import Wording
from core.runtime.turn_outcome import TurnOutcome, bind_turn

RULES = "A row of cards can be put in order.\nYou can swap two cards that stand side by side.\nYou can not turn a card over.\n"
SHOWN = "Say how many swaps it takes.\nThe red row holds 2 1.\nSay how many swaps it takes.\n"
SOLVE = '''def solve(problem):
    row = [int(n) for n in problem.strip().split("\\n")[-1].split("holds")[1].replace(".", " ").split()]
    return str(sum(a > b for i, a in enumerate(row) for b in row[i + 1:]))
'''


def _problem(colour: str, row: str) -> str:
    return f"{RULES}{SHOWN}The {colour} row holds {row}."


KNOWN = [_problem(colour, row) for colour in ("red", "blue", "green") for row in ("3 1 2", "1 2", "5 4 1 3")]
NEW = _problem("green", "9 7 8 1")


def _book() -> ProcedureBook:
    return ProcedureBook({"swaps": Signature({"swaps": 1.0}, 0.99)}, {"swaps": [SOLVE]}, {"swaps": len(KNOWN)},
                         wordings={"swaps": Wording.of(KNOWN)})


@pytest.fixture
def her_book(monkeypatch):
    book = _book()
    monkeypatch.setattr("core.learning.procedures_from_solved_examples.kept_procedure_book", lambda: book)
    return book


CHANGED = {
    "a rule left out": NEW.replace("You can not turn a card over.\n", ""),
    "a not taken out": NEW.replace("You can not turn", "You can turn"),
    "a not put in": NEW.replace("You can swap", "You can not swap"),
    "a rule added": NEW.replace(SHOWN, "The first card may not be moved.\n" + SHOWN),
    "another rule": NEW.replace("side by side", "side"),
    "two rules the other way round": NEW.replace(
        "You can swap two cards that stand side by side.\nYou can not turn a card over.",
        "You can not turn a card over.\nYou can swap two cards that stand side by side."),
    "a line they all have twice, once": NEW[::-1].replace("Say how many swaps it takes.\n"[::-1], "", 1)[::-1],
    "a colour none of them had": NEW.replace("green", "purple"),
    "something said after it": NEW + " Then turn the last card over.",
}


def test_a_problem_worded_as_the_known_ones_are_is_covered_and_its_numbers_are_free():
    wording = Wording.of(KNOWN)
    assert NEW not in KNOWN and not wording.new_in(NEW)
    assert not wording.new_in(NEW.replace("\n", "\n\n"))


@pytest.mark.parametrize("what", CHANGED)
def test_a_problem_with_one_thing_changed_is_not_covered(what):
    assert CHANGED[what] != NEW
    assert Wording.of(KNOWN).new_in(CHANGED[what])


def test_what_is_new_is_said_in_the_words_of_the_request():
    assert "purple" in Wording.of(KNOWN).new_in(CHANGED["a colour none of them had"])


def test_the_book_keeps_how_its_kinds_are_worded():
    book = ProcedureBook.from_json(_book().to_json())
    assert book.wordings == _book().wordings
    for several in (ProcedureBook.merged([book]), ProcedureBook.combined([ProcedureBook({}, {}), book])):
        assert not several.new_to_the_proof("swaps", NEW)


def test_a_book_that_kept_no_wording_covers_nothing():
    book = _book()
    book.wordings.clear()
    assert book.new_to_the_proof("swaps", NEW) and book.proven_answer(NEW) is None


def test_her_proof_answers_a_new_problem_of_the_kind_and_two_that_disagree_answer_nothing():
    book = _book()
    assert book.proven_answer(NEW)["answer"] == "5"
    assert book.proven_answer(CHANGED["a not put in"]) is None
    book.procedures["other"], book.wordings["other"] = [SOLVE.replace("a > b", "a < b")], book.wordings["swaps"]
    assert book.proven_answer(NEW) is None


@pytest.mark.asyncio
async def test_the_answer_says_it_rests_on_the_proof_and_a_checker_that_finds_a_fault_stops_it(her_book, monkeypatch):
    from core.brain.verifiers.base import VerificationResult
    from core.phases import kept_procedures_in_a_turn as turn

    planted = await turn.kept_answer_for(NEW, router=None, origin="test", tier=None)
    assert planted["answer"] == "5" and "Nothing in the request is new" in planted["summary"]
    assert planted["receipt"]["promotion_authority"] == turn.PROVEN_ON_ITS_KIND

    async def finds_a_fault(objective, candidate):
        return VerificationResult(domain="cards", ok=False, checked=True, engine="cards", issues=["the row is not in order"])

    monkeypatch.setattr(turn, "_check_kept_answer", finds_a_fault)
    assert await turn.answer_her_proof_covers(NEW) is None


def test_an_answer_that_was_only_near_its_kind_is_still_not_given():
    from types import SimpleNamespace

    from core.phases.kept_procedures_in_a_turn import (
        COVERED_BY_ITS_PROOF,
        PROVEN_ON_ITS_KIND,
        planted_for,
    )

    def given(authority, outcome):
        receipt = {"promotion_authority": authority, "verification_outcome": outcome}
        kept = {"objective": NEW, "answer": "5", "receipt": receipt}
        return planted_for(SimpleNamespace(response_modifiers={"kept_procedure": kept}), NEW) is not None

    assert given(PROVEN_ON_ITS_KIND, COVERED_BY_ITS_PROOF) and given("checked_verifier", "verified")
    assert not given("kept_procedure", "not_applicable") and not given("checked_verifier", COVERED_BY_ITS_PROOF)


async def _settled(request: str) -> tuple[str, tuple]:
    from core.conversation.supporting_evidence import (
        checked_specialist_observations,
        complete_supported_reply,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from interface.routes import chat_supporting_evidence as route

    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="proven", turn_id=turn.turn_id):
        await route._keep_what_her_procedures_answer(request)
        return complete_supported_reply(request), checked_specialist_observations()


@pytest.mark.asyncio
async def test_a_problem_she_has_proven_is_answered_before_her_model_is_asked(her_book):
    reply, found = await _settled(f"  {NEW}\n")
    assert reply.split("\n\n") == ["5", "Worked out by a procedure that agreed with all 9 known answers to problems of this kind."]
    assert found[0]["evidence_roots"]


@pytest.mark.asyncio
async def test_what_is_said_after_a_problem_is_left_for_the_reply_with_the_answer_at_hand(her_book):
    reply, found = await _settled(f"{NEW}\n\nGive the answer as a word.")
    assert not reply
    assert found[0]["observation"] == "5" and "no account of what is said after the problem" in found[0]["scope"]
    assert not found[0].get("clause_completed_by_specialist")


@pytest.mark.asyncio
@pytest.mark.parametrize("cards", [4, 1200])
async def test_her_app_sends_the_proven_answer_however_long_the_problem_is(her_book, monkeypatch, cards):
    """LIVE 23 December 2026: a problem of 11,213 characters was solved in 0.2 seconds and went to her model all the same."""
    from interface import server as server_module

    async def forbidden(*_args, **_kwargs):
        pytest.fail("A problem she has proven reached the conversation model.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", forbidden)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", forbidden)
    problem = _problem("green", " ".join(str(one) for one in range(cards, 0, -1)))
    assert (len(problem) > 4096) is (cards > 1000)
    response = await server_module.api_chat(
        server_module.ChatRequest(message=problem, session_id=f"proven-{cards}"),
        SimpleNamespace(headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
                        client=SimpleNamespace(host="test")), None, None)
    payload = json.loads(response.body)
    assert payload["response"].split("\n")[0] == str(cards * (cards - 1) // 2)
    assert payload["live_turn_contract"]["model_generation_used"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("found, sent", [
    ("It takes 5 swaps.", True), ("It takes 10/2 swaps.", True), ("It takes 6 swaps.", False), ("It takes 5.5 swaps.", False),
    ("It takes 15 swaps.", False), ("It takes -5 swaps.", False), ("It takes 5/2 swaps.", False),
])
async def test_her_procedure_is_asked_when_another_part_of_her_found_something_first(her_book, monkeypatch, found, sent):
    """The question alone was answered elsewhere, so the reply was not whole and her model wrote for minutes (23 December 2026)."""
    from core.conversation.supporting_evidence import (
        checked_specialist_observations,
        complete_supported_reply,
        record_supporting_reply_evidence,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from interface.routes import chat_supporting_evidence as route

    question = NEW.split("\n")[-1].rstrip(".")

    async def another_part(request, *, allow_named):
        record_supporting_reply_evidence(request, producer="another part of her", source=question, observed=found,
                                         scope="Counted one by one.", evidence_roots=("a" * 64,), completes_clause=True)

    async def nothing(_request):
        return None

    monkeypatch.setattr(route, "_record_what_she_works_out", another_part)
    monkeypatch.setattr(route, "keep_what_her_library_says", nothing)
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="proven", turn_id=turn.turn_id):
        await route.record_computational_support(NEW)
        assert complete_supported_reply(NEW).startswith("5\n\nWorked out by a procedure") is sent
        assert len(checked_specialist_observations()) == 1 + sent


@pytest.mark.asyncio
@pytest.mark.parametrize("what", CHANGED)
async def test_a_changed_problem_is_left_to_the_rest_of_the_turn(her_book, what):
    assert await _settled(CHANGED[what]) == ("", ())


@pytest.mark.asyncio
async def test_a_problem_written_out_for_a_procedure_is_not_taken_for_something_she_says():
    from core.brain.llm.token_sentinel import InterventionType, TokenSentinel
    from core.phases.kept_procedures_in_a_turn import _restated_as

    asked = {}

    class Router:
        async def think(self, **given):
            asked.update(given)
            return ""

    await _restated_as(NEW, "swaps", [{"problem": KNOWN[0], "answer": "2"}], router=Router(), origin="test", tier=None)
    assert asked["read_by_a_machine"] is True

    def stopped(read_by_a_machine):
        watch = TokenSentinel(check_interval=1, user_surface=True, read_by_a_machine=read_by_a_machine, prompt=NEW)
        said = "As initial conditions I have that, my hand is empty and I can feel my fingers."
        kinds = [watch.feed(word + " ").type for word in said.split()] + [watch.finalize().type]
        return InterventionType.ABORT_ONTOLOGY_VIOLATION in kinds

    assert stopped(False) and not stopped(True)
