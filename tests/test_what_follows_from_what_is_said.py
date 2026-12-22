"""What statements about people and things come to is worked out by her, and she knows that it is something she can do."""
from __future__ import annotations

import asyncio
from itertools import permutations

import pytest

from core.cognition.settled_from_the_words import PUT_TOGETHER, settled_parts
from core.cognition.what_follows_from_it import what_is_said
from core.reasoning.what_is_said import NOT_SETTLED, Statements

VALVES = "Every valve is either open or closed. "
GUARDS = "Each guard either always tells the truth or always lies. "
BOATS = (
    "There are four boats next to each other in a row in positions 1, 2, 3, 4. "
    "Every boat has a different colour: red, green, white, black. Every boat carries a different load: salt, corn, wool, iron. "
)


@pytest.fixture(autouse=True)
def _her_own_state(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))


def _answers(request):
    return [part.answer for part in settled_parts(request, [PUT_TOGETHER])]


@pytest.mark.parametrize(("request_", "answer"), [
    (VALVES + "If the red valve is open, the blue valve is closed. The red valve is open. Is the blue valve open?", "The blue valve is not open."),
    (VALVES + "Exactly one of the red valve and the blue valve is open. The red valve is not open. Is the blue valve open?", "The blue valve is open."),
    (GUARDS + "Bo says Cal lies. Cal says Di tells the truth. Di lies. Does Bo tell the truth?", "Bo does tell the truth."),
    (GUARDS + "Bo says that at least two of Cal, Di and Eve lie. Cal lies. Di lies. Does Bo tell the truth?", "Bo does tell the truth."),
    (GUARDS + "Bo tells the truth. Bo says either Cal lies or Di lies. Cal tells the truth. Do Cal and Di tell the truth?",
     "Cal does tell the truth. Di does not tell the truth."),
])
def test_what_has_to_be_so_is_found(request_, answer):
    assert _answers(request_) == [answer]


def test_where_one_stands_agrees_with_every_order_gone_through_by_hand():
    clues = (
        "The red boat is the boat that carries salt. The red boat is immediately to the left of the green boat. "
        "The boat that carries iron is at one of the ends. The white boat is somewhere to the left of the red boat. "
        "The black boat is not at one of the ends. "
    )
    fits = {order.index("green") + 1 for order in permutations(("red", "green", "white", "black"))
            if order.index("green") - order.index("red") == 1 and order.index("white") < order.index("red")
            and order.index("black") in (1, 2)}
    assert len(fits) == 1
    assert _answers(BOATS + clues + "What position is the green boat at?") == [f"The green boat is at position {fits.pop()}."]


def test_what_the_statements_leave_open_is_said_to_be_open():
    request = GUARDS + "Bo says Cal lies. Cal says Bo lies. Does Bo tell the truth?"
    assert _answers(request) == [f"Whether Bo does tell the truth is {NOT_SETTLED}."]


def test_a_statement_that_was_not_read_forbids_saying_it_is_open_and_not_what_is_forced():
    strange = "The guard at the gate thinks that Bo is lying again. "
    assert _answers(GUARDS + "Bo says Cal lies. Cal says Bo lies. " + strange + "Does Bo tell the truth?") == []
    assert _answers(GUARDS + "Bo says Cal lies. Cal lies. " + strange + "Does Bo tell the truth?") == ["Bo does tell the truth."]


def test_nothing_follows_from_statements_that_cannot_all_hold():
    assert _answers(VALVES + "The red valve is open. The red valve is closed. Is the red valve open?") == []


def test_a_name_that_is_a_value_too_is_the_one_that_is_written():
    said = what_is_said(
        "Three neighbours stand next to each other in a row in positions 1, 2, 3. Every neighbour has a different name: Rose, Bo, Cal. "
        "Every neighbour likes a different flower: roses, tulips, lilies. Rose is next to the neighbour who likes roses. "
        "What position is Rose at?")
    (_, whom, _), = [claim for claim in said.claims if claim[0] == "place"]
    assert whom == ["rose of have name neighbour", "roses of flower like neighbour"] or [one.split(" of ")[0] for one in whom] == ["rose", "roses"]


def test_a_value_of_two_lists_is_known_by_how_the_others_of_each_are_spoken_of():
    lists = (
        "Three neighbours stand next to each other in a row in positions 1, 2, 3. Every neighbour eats a different fruit: kiwis, pears, plums. "
        "Every neighbour has a different favourite bird: kiwis, wrens, larks. The neighbour who eats pears is the neighbour who likes wrens. "
    )
    said = what_is_said(lists + "The neighbour who eats kiwis is at one of the ends. What position is the neighbour who eats plums at?")
    ends, = [claim for claim in said.claims if claim[0] == "place"]
    assert "fruit" in ends[1][0] and not said.unread
    # With nothing in the text to tell the two apart, it is one or the other, and that alone leaves the rest open.
    either = what_is_said(lists.replace("eats", "likes") + "The neighbour who likes kiwis is at one of the ends. What position is the "
                          "neighbour who likes plums at?")
    assert [claim[0] for claim in either.claims].count("count") == 1 and either.unread


def test_whoever_is_only_said_to_be_another_still_has_a_place_of_their_own():
    lists = [["a", "b", "c"], ["x", "y", "z"]]
    claims = [["one", "a", "x", True], ["one", "b", "y", True], ["place", ["a"], ["at", [0]]], ["place", ["b"], ["at", [1]]]]
    assert Statements(claims, places=3, apart=lists).where("z") == "3"


def test_she_offers_it_herself_for_a_concern_in_the_middle_of_a_task():
    from core.cognition.invoking_herself import Concern, available_ways

    def offered(words):
        ready, _ = available_ways(Concern(words, "something to work out", task="keeping the boiler room"))
        return {way.name for way in ready}

    assert PUT_TOGETHER.producer in offered(VALVES + "The red valve is open. Is the red valve open?")
    assert PUT_TOGETHER.producer not in offered("The boiler room was quiet. Is anyone there?")


def test_every_way_that_reads_words_is_a_registered_way_of_hers():
    from core.cognition.her_ways_of_thinking import ways_that_read_words
    from core.cognition.invoking_herself import Concern, her_ways

    known = {way.name for way in her_ways(Concern("", "", task=""))}
    names = [reader.producer for reader in ways_that_read_words()]
    assert len(names) == len(set(names)) >= 4 and known.issuperset(names)


def test_a_long_problem_reaches_her_engine_from_a_task_of_hers():
    from core.cognition.native_problem import native_directive_input, work_out_native_directive
    from core.epistemics.checked_answer import answer_from_specialist

    names = [f"{first}{last}" for first in ("Bar", "Cor", "Dan", "Fer", "Gil", "Hol", "Mar", "Nor", "Tam", "Wil")
             for last in ("ton", "win", "mund", "ric", "leth", "by", "dor", "gar")]
    chain = " ".join(f"{one} says {other} tells the truth." for one, other in zip(names, names[1:], strict=False))
    goal = f"{GUARDS}{chain} {names[-1]} lies. Does {names[0]} tell the truth?"
    assert len(native_directive_input(goal)) > 4096
    came_to = asyncio.run(work_out_native_directive(goal, within_s=20.0))
    assert came_to.complete and came_to.receipt["answer"] == "no" and came_to.receipt["way"] == PUT_TOGETHER.producer
    evidence = answer_from_specialist(goal, came_to.receipt)
    assert evidence is not None and evidence.matches(goal)


def test_a_use_of_it_in_conversation_is_in_her_record_of_what_turning_to_it_came_to():
    from core.cognition.invoking_herself import came_to_before
    from core.conversation.supporting_evidence import complete_supported_reply
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    request = VALVES + "If the red valve is open, the blue valve is closed. The red valve is open. Is the blue valve open?"

    async def turn():
        outcome = TurnOutcome(origin="user_chat")
        with bind_turn(outcome), bind_turn_evidence_custody(session_id="boiler", turn_id=outcome.turn_id):
            await record_computational_support(request)
            whole = complete_supported_reply(request)
        for _ in range(100):
            if PUT_TOGETHER.producer in came_to_before("conversation"):
                break
            await asyncio.sleep(0.05)
        return whole, came_to_before("conversation")

    whole, record = asyncio.run(turn())
    assert whole.startswith("The blue valve is not open.") and record[PUT_TOGETHER.producer] == (1, 1)
