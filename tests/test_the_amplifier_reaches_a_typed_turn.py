"""The verifier-backed amplifier runs on the chat turns people type.

It lived only in the phase pipeline, and desktop chat answers without a phase,
so it stood down as "not a user-facing turn" about 300 times from 4 to 17
October. These check the chat entry: it adopts an answer only under the same
authority the phase requires, keeps her draft otherwise, and spends only the
time left on the turn.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from core.brain import reasoning_amplifier_v2 as amp
from core.brain.cognitive_engine_quick_reply import _AnswersTheDesktopDirectly

_amplify = _AnswersTheDesktopDirectly._direct_desktop_quick_reply_amplify
QUESTION = "What is 7919 multiplied by 104729?"


class _Router:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def think(self, **kwargs):
        self.calls.append(kwargs)
        return "829348951"


def _result(authority: str, answer: str, *, verified: bool | None = None):
    receipt = SimpleNamespace(
        to_dict=lambda: {"promotion_authority": authority, "mode": "deep", "num_candidates": 3}
    )
    return SimpleNamespace(
        receipt=receipt, answer=answer, source_answer=answer,
        verified=authority == "checked_verifier" if verified is None else verified,
    )


@pytest.fixture
def priced(monkeypatch):
    from core.brain import cognitive_engine

    monkeypatch.setattr(cognitive_engine, "_time_the_answer_needs", lambda q: 20.0)
    monkeypatch.setattr(amp, "is_amplifiable", lambda q: "math")


def _context(seconds_left: float) -> dict:
    return {"cognitive_cycle_deadline_monotonic": time.monotonic() + seconds_left}


def test_a_checked_answer_replaces_the_draft(priced, monkeypatch):
    seen: dict = {}

    async def _amplify_turn(objective, generate, **kwargs):
        seen.update(kwargs)
        await generate("work it out", 0.5)
        return _result("checked_verifier", "829,348,951")

    monkeypatch.setattr(amp, "amplify_turn", _amplify_turn)
    router = _Router()
    kwargs = {"messages": [{"role": "user", "content": QUESTION}], "max_tokens": 512}
    out = asyncio.run(_amplify(None, QUESTION, "829348950", router, kwargs, _context(300.0)))

    assert out == "829,348,951"
    assert seen["extra_context"]["seed_candidates"] == ["829348950"]
    assert seen["time_budget_s"] <= 300.0
    # A candidate goes through her own turn's lane with the amplifier's prompt.
    assert router.calls[0]["messages"][-1]["content"] == "work it out"
    assert kwargs["messages"][-1]["content"] == QUESTION


@pytest.mark.parametrize("authority", ["none", "independent_executable_consensus", "checked_verifier"])
def test_an_unchecked_answer_leaves_her_draft(priced, monkeypatch, authority):
    async def _amplify_turn(objective, generate, **kwargs):
        return _result(authority, "something else", verified=False)

    monkeypatch.setattr(amp, "amplify_turn", _amplify_turn)
    out = asyncio.run(
        _amplify(None, QUESTION, "829348950", _Router(), {"messages": []}, _context(300.0))
    )
    assert out is None


def test_no_time_left_means_no_search(priced, monkeypatch):
    async def _amplify_turn(objective, generate, **kwargs):
        raise AssertionError("searched with no time left")

    monkeypatch.setattr(amp, "amplify_turn", _amplify_turn)
    out = asyncio.run(
        _amplify(None, QUESTION, "829348950", _Router(), {"messages": []}, _context(10.0))
    )
    assert out is None


def test_the_elapsed_draft_and_route_clock_bound_optional_search(priced, monkeypatch):
    from core.runtime.the_turn_clock import close_the_turn_clock, open_a_turn_clock

    async def unexpected(*args, **kwargs):
        pytest.fail("a second decode cannot fit before delivery")

    monkeypatch.setattr(amp, "amplify_turn", unexpected)

    async def run():
        open_a_turn_clock(55.0)
        try:
            return await _amplify(None, QUESTION, "draft", _Router(), {"messages": []},
                                  _context(300.0), first_generation_s=70.0)
        finally:
            close_the_turn_clock()

    assert asyncio.run(run()) is None


def test_ordinary_chat_is_not_searched(monkeypatch):
    monkeypatch.setattr(amp, "is_amplifiable", lambda q: None)

    async def _amplify_turn(objective, generate, **kwargs):
        raise AssertionError("searched an ordinary turn")

    monkeypatch.setattr(amp, "amplify_turn", _amplify_turn)
    out = asyncio.run(
        _amplify(None, "how was your day?", "fine", _Router(), {"messages": []}, _context(300.0))
    )
    assert out is None


def test_a_candidate_is_priced_as_the_turns_answer_not_with_a_private_channel(monkeypatch):
    """LIVE 2026-11-12: "Reasoning amplifier in chat stood down for math: 52 s left on the turn, one candidate costs
    741 s": a candidate was priced with her whole private channel, which a typed turn's lane does not open, and the
    amplifier had never run on a typed turn. It is priced in the unit the turn's room was granted in."""
    from core.brain import cognitive_engine

    monkeypatch.setattr(amp, "search_allowance", lambda *a, **k: (741.0, 1482.0))  # the old price, no longer asked
    monkeypatch.setattr(cognitive_engine, "_time_the_answer_needs", lambda q: 30.0)
    monkeypatch.setattr(amp, "is_amplifiable", lambda q: "math")
    ran = []

    async def _amplify_turn(objective, generate, **kwargs):
        ran.append(kwargs["time_budget_s"])
        return _result("checked_verifier", "829348951")

    monkeypatch.setattr(amp, "amplify_turn", _amplify_turn)
    out = asyncio.run(_amplify(None, QUESTION, "829348950", _Router(), {"messages": []}, _context(60.0)))
    assert ran and 45.0 < ran[0] < 53.0
    assert out == "829348951"


def test_a_candidate_costs_what_her_draft_just_cost(monkeypatch):
    """The draft is measured on the turn's receipt; a candidate through the same lane is priced at that."""
    from core.brain import cognitive_engine
    from core.verify.turn_receipt import record_latency, recording_turn

    monkeypatch.setattr(cognitive_engine, "_time_the_answer_needs", lambda q: 5.0)  # the model, not asked
    monkeypatch.setattr(amp, "is_amplifiable", lambda q: "math")
    ran = []

    async def _amplify_turn(objective, generate, **kwargs):
        ran.append(kwargs["time_budget_s"])
        return _result("checked_verifier", "829348951")

    monkeypatch.setattr(amp, "amplify_turn", _amplify_turn)
    with recording_turn("t", phases_available=()):
        record_latency("prefill", 22.7)
        record_latency("decode", 9.0)
        assert asyncio.run(_amplify(None, QUESTION, "x", _Router(), {"messages": []}, _context(38.0))) is None
        assert ran == []  # 30 s left after the margin, and the draft cost 31.7
        assert asyncio.run(_amplify(None, QUESTION, "x", _Router(), {"messages": []}, _context(52.0))) == "829348951"


def test_what_a_candidate_is_asked_for_is_written_and_no_tool_is_called_for_it(priced, monkeypatch):
    async def _amplify_turn(objective, generate, **kwargs):
        await generate("write a program", 0.2)
        await generate("answer it another way", 0.6)
        return _result("none", "")

    monkeypatch.setattr(amp, "amplify_turn", _amplify_turn)
    router, kwargs = _Router(), {"messages": [{"role": "user", "content": QUESTION}], "max_tokens": 512, "allow_tools": True}
    asyncio.run(_amplify(None, QUESTION, "a draft", router, kwargs, _context(300.0)))
    assert [call["allow_tools"] for call in router.calls] == [False, False]
    assert kwargs["allow_tools"] is True, "her own reply can still call for what it needs"


# ── by the amplifier and its sandbox as they are ────────────────────────────

COINS = "How many different ways could you make exactly 2 pounds out of 1p, 2p, 5p, 10p, 20p, 50p, 1 pound and 2 pound coins?"
PROGRAM = "Solve the task by authoring a self-contained pure-Python scratch program."


class _AsShe:
    """As her lane was live: with tools she runs the code herself and says what it came to; without, she writes it."""

    def __init__(self, program: str) -> None:
        self.program, self.asked = program, []

    async def think(self, **kwargs):
        self.asked.append(kwargs["messages"][-1]["content"])
        if kwargs.get("allow_tools", True) or not self.asked[-1].startswith(PROGRAM):
            return "I worked it out, and it is what I said."
        return f"```python\n{self.program}\n```"

    @property
    def programs(self) -> list[str]:
        return [one for one in self.asked if one.startswith(PROGRAM)]


def _search(router, question: str, draft: str, monkeypatch, tmp_path):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    kwargs = {"messages": [{"role": "user", "content": question}], "max_tokens": 512}
    return asyncio.run(_amplify(None, question, draft, router, kwargs, _context(120.0)))


def test_a_program_puts_right_a_draft_that_is_wrong_where_its_answer_can_be_checked(priced, monkeypatch, tmp_path):
    router = _AsShe("print(7919 * 104729)")
    out = _search(router, QUESTION, "It is 829,348,950.", monkeypatch, tmp_path)
    assert out is not None and "829348951" in out.replace(",", "")
    assert len(router.asked) == 1, "the first program settles it, and nothing more is asked"


def test_with_tools_called_for_the_same_draft_was_never_put_right(priced, monkeypatch, tmp_path):
    """By the same means, with a tool called for each time as it was live: a sentence each time, and no program."""

    class _WithTools(_AsShe):
        async def think(self, **kwargs):
            return await super().think(**{**kwargs, "allow_tools": True})

    router = _WithTools("print(7919 * 104729)")
    assert _search(router, QUESTION, "It is 829,348,950.", monkeypatch, tmp_path) is None
    assert len(router.programs) == 3 and len(router.asked) >= 6, "three ways, each asked for twice"


def test_where_nothing_can_check_an_answer_no_more_programs_are_asked_for(priced, monkeypatch, tmp_path):
    """Agreement counts only between answers that were checked, so nothing more could change what she says."""
    ways = ("ways = [1] + [0] * 200\nfor coin in (1, 2, 5, 10, 20, 50, 100, 200):\n    for total in range(coin, 201):\n"
            "        ways[total] += ways[total - coin]\nprint(ways[200])")
    router = _AsShe(ways)
    assert _search(router, COINS, "There are 73,682 ways.", monkeypatch, tmp_path) is None, "her draft is kept"
    assert len(router.programs) == 1 and not any("rejected earlier computations" in one for one in router.asked)


def test_only_an_answer_that_was_refuted_is_said_to_have_been(priced, monkeypatch, tmp_path):
    router = _AsShe("print(7919 * 104728)")
    _search(router, QUESTION, "It is 829,348,950.", monkeypatch, tmp_path)
    assert len(router.programs) >= 2 and "rejected earlier computations" not in router.programs[0]
    assert "rejected earlier computations" in router.programs[-1]
