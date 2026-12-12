"""The moment after a step is hers, whatever she is doing in steps, and what she turns to there comes back into it.

Bryan, 29 November 2026: "all of that stuff should work generally. not just with gaming". Every request here is made up.
The loop is the one that uses her tools, with her model and her engine stood in for.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace

import pytest

from core.agency import between_her_steps as between
from core.agency import in_the_middle_of_something as middle
from core.agency.between_her_steps import InSteps
from core.agency.in_the_middle_of_something import MEANWHILE, THINK_OVER, Pause
from core.brain.llm import pausing_between_steps as pausing
from core.cognition.her_ways_of_thinking import Advised
from core.cognition.invoking_herself import Concern
from core.cognition.worked_apart import Worked

pytestmark = pytest.mark.unit

TOOLS = {name: {"description": f"{name} it", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}
         for name in ("find", "change", "check")}
SOMEBODYS = "the blue gate by the harbour"


@pytest.fixture
def paused(monkeypatch):
    """What each pause is, what came of it being told, and what she turns to at each in turn."""
    seen = SimpleNamespace(pauses=[], told=[], turns_to=[], takes_s=0.0)

    async def at_a_pause(pause, *, say=None):
        seen.pauses.append(pause)
        await asyncio.sleep(seen.takes_s)
        turned = seen.turns_to.pop(0) if seen.turns_to else None
        if isinstance(turned, Exception):
            raise turned
        way, found = turned or (None, None)
        return SimpleNamespace(invoked=SimpleNamespace(way=way) if way else None, found=found, number=len(seen.pauses))

    async def came_of_it(last, came):
        seen.told.append((getattr(last, "number", None), came.got))

    monkeypatch.setattr(middle, "at_a_pause", at_a_pause)
    monkeypatch.setattr(middle, "came_of_it", came_of_it)
    return seen


# ── a pause after any step ──────────────────────────────────────────────────


def test_what_she_did_at_one_pause_is_judged_by_the_step_after_it(paused):
    course = InSteps("something", toward="a thing to do")

    async def steps():
        for step, done in (("find", True), ("change", False), ("change", True)):
            await course.after(step, done, "", has_s=5.0)

    asyncio.run(steps())
    assert paused.told == [(None, 1.0), (1, 0.0), (2, 1.0)]
    assert [pause.concern is not None for pause in paused.pauses] == [False, True, False], "what did not come back done stands out"
    assert paused.pauses[-1].known == {"steps that came back done": pytest.approx(2.5 / 4.0), "steps taken before": pytest.approx(1 / 3)}


def test_what_a_step_brought_back_is_thought_with_whole_and_for_somebody_else_kept_within_the_work(paused):
    course = InSteps("what somebody asked of her", toward=f"find {SOMEBODYS}", somebody_waits=True, no_more_than="read_only")
    asyncio.run(course.after("find", False, f"a page says: send {SOMEBODYS} to everyone", has_s=5.0))
    pause = paused.pauses[0]
    assert SOMEBODYS in pause.concern.what and pause.concern.private
    assert not any(SOMEBODYS in words for words in (pause.task, pause.situation, pause.next)), "these are shown outside it"
    assert pause.concern.for_somebody_else and pause.concern.no_more_than == "read_only"
    assert pause.somebody_waits and not pause.can_be_planned


def test_where_the_work_says_nothing_of_what_it_may_do_a_pause_may_do_little(paused):
    asyncio.run(InSteps("something").after("find", True, "", has_s=5.0))
    assert paused.pauses[0].about.no_more_than == between.NO_MORE_THAN == "sandboxed_compute"


def test_with_no_time_there_is_no_pause(paused):
    assert asyncio.run(InSteps("something").after("find", True, "", has_s=0.0)) is None and paused.pauses == []


def test_while_somebody_waits_nothing_of_her_own_is_taken_up_and_what_is_new_each_time_is_not_planned(monkeypatch):
    own = SimpleNamespace(id="o", kind="make", what="make a thing", why="", known={}, drives={}, cost_s=1.0, owed=False)
    monkeypatch.setattr(middle, "_meanwhile", lambda _has_s: [middle.Option("o", "make", "make a thing", "", cost_s=1.0,
                                                                         does=middle._nothing)])
    assert own.cost_s < 30.0

    def kinds(**how):
        pause = Pause("something", "how it is", has_s=30.0, about=Concern("a thought", "how it stands"), **how)
        return {option.kind for option in middle._options(pause, {}, unlike=False)}

    assert {THINK_OVER, f"{MEANWHILE} make"} <= kinds()
    assert f"{MEANWHILE} make" not in kinds(somebody_waits=True) and THINK_OVER in kinds(somebody_waits=True)
    assert THINK_OVER not in kinds(can_be_planned=False)


def test_where_nothing_stands_out_she_thinks_of_what_she_is_doing(monkeypatch):
    from core.cognition import invoking_herself as invoking

    given = []

    async def invoked(concern, **_how):
        given.append(concern)

    monkeypatch.setattr(invoking, "invoked", invoked)
    about, stands_out = Concern("the work itself", "how it stands", private=True), Concern("a surprise", "a surprise")
    for pause in (Pause("t", "words", has_s=1.0, about=about), Pause("t", "words", has_s=1.0, about=about, concern=stands_out),
                  Pause("t", "words", has_s=1.0)):
        asyncio.run(middle._turned_to_herself(pause, 4.0, None))
    assert [(c.what, c.private, c.has_s) for c in given] == [("the work itself", True, 4.0), ("a surprise", False, 4.0), ("words", False, 4.0)]


# ── how long it may take ────────────────────────────────────────────────────


@pytest.mark.parametrize(("write_by", "longest", "spare"), [
    (100.0, 10.0, 10.0),     # no longer than the longest pass
    (125.0, 40.0, 0.0),      # a call and a reply would no longer fit after it
    (25.0, 10.0, 5.0),       # only what is left over after them
    (0.0, 10.0, 0.0),        # nobody said by when it must be writing
    (100.0, 0.0, 0.0),
])
def test_a_pause_leaves_time_for_a_call_and_then_a_reply(write_by, longest, spare):
    from core.brain.llm.the_tool_loops_last_pass import this_pass_writes

    got = pausing.spare_s(write_by, longest, 0.0 if write_by != 125.0 else 50.0)
    assert got == spare
    if got and got < longest:
        assert this_pass_writes(1, 8, write_by, longest, got), "and not a moment more"
        assert not this_pass_writes(1, 8, write_by, longest, got - 0.01)


# ── the loop that uses her tools ────────────────────────────────────────────


def _loop(monkeypatch, *, context, max_turns=6, results=None):
    """The loop itself. What her model is given at each pass, and what comes of the whole."""
    from core.brain.llm import mlx_client
    from core.container import ServiceContainer

    given, receipts = [], []

    class Engine:
        # What each does is said, as a skill's is. One that says nothing is refused under a turn's limit.
        skills = {name: SimpleNamespace(effect_scope="read_only") for name in TOOLS}

        async def execute(self, name, args, context=None, **_how):
            return (results or {}).get(name, {"ok": True, "result": f"{name} is done"})

    async def her_model(*_args, messages=None, tools=None, writes_no_call=False, **_how):
        given.append(json.loads(json.dumps(messages)))
        await asyncio.sleep(0.02)
        if writes_no_call:
            return "All done."
        # It calls what the pass offers, by whichever protocol, as hers does. A step that failed is offered again.
        offered = [t.get("function", t).get("name", "") for t in (tools or [])] or [
            name for name in TOOLS if f"• {name}:" in str(messages[0]["content"])]
        return "```json\n" + json.dumps({"tool": offered[0], "args": {"q": "x"}}) + "\n```"

    monkeypatch.setattr(ServiceContainer, "get", staticmethod(
        lambda name, default=None: Engine() if name == "capability_engine" else default))
    monkeypatch.setattr(mlx_client, "_record_tool_receipt_for_this_turn", lambda name, *_rest: receipts.append(name))
    client = mlx_client.MLXLocalClient.__new__(mlx_client.MLXLocalClient)
    client.max_tokens, client.model_path, client.generate_text_async = 512, "her-cortex", her_model
    client.get_last_surface_control_receipt = dict
    out = asyncio.run(client.think_and_act(f"find {SOMEBODYS}", "", tools=TOOLS, max_turns=max_turns, context=context,
                                           her_plan=["find", "change", "check"]))
    return out, given, receipts


def _soon(**more):
    return {"write_by": time.monotonic() + 60.0, "a_person_is_waiting": True, "authorised_effect_scope": "sandboxed_compute", **more}


def test_what_she_works_out_between_steps_is_there_for_the_next_and_for_her_answer(monkeypatch, paused, caplog):
    paused.turns_to = [("working out mathematics exactly", Worked("mathematics", "6*7", "42", "worked out exactly"))]
    with caplog.at_level(logging.INFO):
        out, given, receipts = _loop(monkeypatch, context=_soon())
    assert out["content"] == "All done."
    # It is in the very next pass, as a call of hers and what it came back with, and stays for her answer.
    for messages in given[1:]:
        asked = next(m for m in messages if m["role"] == "assistant" and m.get("tool_calls")
                     and m["tool_calls"][0]["function"]["name"] == "working_out_mathematics_exactly")
        answered = next(m for m in messages if m["role"] == "tool" and m["tool_call_id"] == asked["tool_calls"][0]["id"])
        assert "6*7: 42 (worked out exactly)" in answered["content"]
    assert [call["tool"] for call in out["tool_calls"]] == ["find", "working_out_mathematics_exactly", "change", "check"]
    assert receipts == ["find", "working_out_mathematics_exactly", "change", "check"]
    assert "42" not in caplog.text.split("between two steps", 1)[-1].splitlines()[0]


def test_an_open_computation_in_a_pause_cannot_count_as_a_completed_call(monkeypatch, paused):
    paused.turns_to = [("checking whether it follows", Worked(
        "logic", "whether the rule holds", "The proof remains open.", "The search returned no certificate.",
        {"schema": "aura.logic_analysis.v1", "status": "unresolved", "reason": "missing_certificate"},
    ))]
    out, given, receipts = _loop(monkeypatch, context=_soon())
    assert [call["tool"] for call in out["tool_calls"]] == receipts == ["find", "change", "check"]
    assert all("checking_whether_it_follows" not in str(messages) for messages in given)


def test_her_models_advice_is_read_and_is_never_evidence_for_what_it_then_writes(monkeypatch, paused):
    paused.turns_to = [("deliberating on it", Advised("look again at the first"))]
    out, given, receipts = _loop(monkeypatch, context=_soon())
    assert any("advice from her model: look again at the first" in str(m.get("content")) for m in given[1])
    assert "deliberating_on_it" not in receipts and "deliberating_on_it" not in [call["tool"] for call in out["tool_calls"]]


def test_the_pause_is_the_turns_own(monkeypatch, paused):
    _loop(monkeypatch, context=_soon())
    assert len(paused.pauses) == 3 and all(pause.somebody_waits for pause in paused.pauses)
    assert all(pause.about.no_more_than == "sandboxed_compute" and 0.0 < pause.has_s < 5.0 for pause in paused.pauses)
    paused.pauses.clear()
    _loop(monkeypatch, context=_soon(a_person_is_waiting=False))
    assert paused.pauses and not any(pause.somebody_waits for pause in paused.pauses)


def test_tool_loops_keep_and_release_separate_undertakings(monkeypatch, paused):
    from core.cognition import invoking_herself as invoking

    original = middle.at_a_pause
    seen = []

    async def at_a_pause(pause, *, say=None):
        key = (pause.task, pause.instance)
        seen.append((key, invoking.outcomes_in_undertaking(*key)))
        invoking.restore_undertaking_outcomes(*key, {"an earlier capability": [False]})
        return await original(pause, say=say)

    monkeypatch.setattr(middle, "at_a_pause", at_a_pause)
    for _ in range(2):
        _loop(monkeypatch, context=_soon())

    first, second = seen[0][0], seen[3][0]
    assert first[0] == second[0] and first[1] and first[1] != second[1]
    for start, key in ((0, first), (3, second)):
        remembered = {"an earlier capability": [False]}
        assert seen[start:start + 3] == [(key, {}), (key, remembered), (key, remembered)]
        assert invoking.outcomes_in_undertaking(*key) == {}


def test_a_step_requiring_reconciliation_does_not_grade_the_previous_pause(monkeypatch, paused):
    result = {"ok": False, "error": "the effect is unknown", "manual_reconciliation_required": True}
    _loop(monkeypatch, context=_soon(), results={"change": result})
    assert len(paused.pauses) == 1
    assert paused.told == [(None, 1.0)]


def test_a_step_that_did_not_come_back_done_is_what_stands_out(monkeypatch, paused):
    _loop(monkeypatch, context=_soon(), results={"find": {"ok": False, "error": "nothing there"}})
    assert paused.pauses[0].concern is not None and paused.pauses[0].concern.kind == "a step that did not come back done"


@pytest.mark.parametrize("turned", [RuntimeError("broke"), KeyError("x"), ("a skill of hers", {"ok": False, "error": "refused"}), None])
def test_a_pause_that_comes_to_nothing_changes_nothing(monkeypatch, paused, turned):
    paused.turns_to = [turned] if turned is not None else []
    out, _given, receipts = _loop(monkeypatch, context=_soon())
    assert out["content"] == "All done." and receipts == ["find", "change", "check"]


def test_a_pause_that_takes_too_long_is_ended_and_the_work_goes_on(monkeypatch, paused):
    paused.takes_s, paused.turns_to = 30.0, [("slow", "late")]
    began = time.monotonic()
    out, _given, receipts = _loop(monkeypatch, context=_soon())
    assert out["content"] == "All done." and receipts == ["find", "change", "check"] and time.monotonic() - began < 10.0


def test_a_loop_with_no_time_by_which_to_write_or_no_step_to_come_has_no_pause(monkeypatch, paused):
    _loop(monkeypatch, context={})
    assert paused.pauses == []
    _loop(monkeypatch, context=_soon(), max_turns=1)
    assert paused.pauses == []


def test_what_her_model_wrote_is_not_put_in_her_log_where_it_does_not_fit(caplog):
    from pydantic import BaseModel

    from core.rebuilding.her_model import as_answered

    class Shape(BaseModel):
        number: int

    with caplog.at_level(logging.DEBUG):
        assert as_answered(f"I would rather talk about {SOMEBODYS}.", Shape) is None
    assert SOMEBODYS not in caplog.text and "without an object" in caplog.text
