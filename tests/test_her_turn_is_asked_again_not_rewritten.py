"""A draft her checks refused is asked again as her turn was asked, never rewritten through instructions (F06).

LIVE 11 November 2026: her stabilizer put "You are Aura. This is a user-facing repair turn." with how to sound and
what not to say to her model in place of her turn; on a typed follow-up it ran a 30 s chain of rewrites and its draft
was withheld anyway. Bryan's rule: no prompt engineering, ever.
"""
from __future__ import annotations

import asyncio

from core.brain import her_turn_as_asked as asked_module

_TURN = [{"role": "user", "content": "[GROUNDING EVIDENCE FOR THIS TURN]\n...\n\nWhy that, do you think?"}]


def test_only_the_persons_turn_is_kept_and_only_while_it_is_bound():
    asked_module.keep(prompt="p", messages=_TURN, system_prompt="", max_tokens=566)
    assert asked_module.as_asked() is None, "nothing is kept outside a turn"
    with asked_module.a_turn_is_asked():
        asked_module.keep(prompt="Why that, do you think?", messages=_TURN, system_prompt="", max_tokens=566)
        asked_module.keep(prompt="a second dispatch", messages=[{"role": "user", "content": "x"}],
                          system_prompt="", max_tokens=9)
        kept = asked_module.as_asked()
        assert kept["prompt"] == "Why that, do you think?" and kept["messages"] == _TURN
        kept["messages"].append({"role": "assistant", "content": "changed"})
        assert asked_module.as_asked()["messages"] == _TURN, "what is handed out is a copy"
    assert asked_module.as_asked() is None


def test_the_stabilizer_asks_her_turn_again_with_nothing_added(monkeypatch):
    from interface.routes import chat_reply_repair

    calls = []

    class _Gate:
        async def think(self, prompt, **kwargs):
            calls.append((prompt, kwargs))
            return "Because it is the only thing that contradicts my isolation."

    monkeypatch.setattr(chat_reply_repair, "_apply_aura_voice_shaping_compat", lambda text, _message: text)
    asked = {"prompt": "Why that, do you think?", "messages": list(_TURN), "system_prompt": "", "max_tokens": 566}
    text, _timeout = asyncio.run(chat_reply_repair._stabilize_user_facing_reply_part_3(
        asked, False, _Gate(), "", False, 566, "Why that, do you think?"))
    assert text.startswith("Because it is")
    prompt, kwargs = calls[0]
    assert prompt == "Why that, do you think?" and kwargs["messages"] == _TURN
    assert kwargs["system_prompt"] is None
    assert not kwargs.get("clear_prompt_cache") and not kwargs.get("disable_prompt_cache"), \
        "her turn's own prefix is in her cache; asking again must not clear it"


def test_no_repair_turn_is_written_for_her_model_any_more():
    from interface.routes import chat_reply_repair

    assert not hasattr(chat_reply_repair, "_stabilize_user_facing_reply_frame_lines"), \
        "the builder of the instructed repair turn is gone"


def test_a_persons_turn_goes_without_the_identity_lock():
    """LIVE 12 November 2026: "What is on my screen right now?" took the desktop-execution lane, which kept its
    worded contract, and her cortex got 2,400 characters of "You are Aura Luna. Here's who you are" ahead of the
    screen's reading. Who she is lives in her cortex's weights (L01). Since 20 December that lane is worded no more: the
    reading goes and nothing else does. A lane that still is keeps its contract, without the lock."""
    from core.brain import what_she_is_given
    from core.synthesis import get_identity_lock

    lock = get_identity_lock().strip()
    screen = "## WHAT IS ON THE SCREEN\nFrontmost application: Claude"
    messages = [{"role": "system", "content": f"{lock}\n\n{screen}"}, {"role": "user", "content": "What is on my screen?"}]
    contract = f"{lock}\n## RESPONSE CONTRACT\n- shape: plain"
    given, system = what_she_is_given.for_her_model(
        messages, contract, {"origin": "response_generation_user", "desktop_execution_contract": True}, True,
        observables=(("screen", "## WHAT IS ON THE SCREEN"),))
    assert [message["content"] for message in given] == [screen, "What is on my screen?"] and not system
    given, system = what_she_is_given.for_her_model(
        messages, contract, {"origin": "response_generation_user", "strict_answer_contract": True}, True)
    assert lock not in str(given) and lock not in str(system)
    assert screen in given[0]["content"] and "## RESPONSE CONTRACT" in system, "the contract and readings stay"
    background, _system = what_she_is_given.for_her_model(messages, "", {"origin": "curriculum_loop"}, False)
    assert lock in background[0]["content"], "a background turn to a model without her persona keeps it"


def test_what_the_record_says_reaches_her_turn_asked_again_as_a_reading(monkeypatch):
    """LIVE 12 November 2026, Bryan, of "I cut a sentence there — I had written ...": a leak. The fact goes to her turn
    asked again among its readings; her new draft is checked the same way and served when the record finds nothing."""
    from interface.routes import chat_reply_repair

    drafts = iter(["It's evening here, and I'm glad you wrote.", "The sun is shining in your room."])
    asked_with = []

    class _Gate:
        async def think(self, prompt, **kwargs):
            asked_with.append(kwargs["messages"])
            return next(drafts)

    monkeypatch.setattr(chat_reply_repair, "_apply_aura_voice_shaping_compat", lambda text, _message: text)
    monkeypatch.setattr(chat_reply_repair, "resolve_inference_gate", lambda: _Gate())

    async def scenario(first_draft):
        with asked_module.a_turn_is_asked():
            asked_module.keep(prompt="How is it there?", messages=[{"role": "user", "content": "How is it there?"}],
                              system_prompt="", max_tokens=566)
            checked = await chat_reply_repair._through_the_record("How is it there?", first_draft)
            assert asked_module.what_the_record_says(), "the sun is not something she read"
            return await chat_reply_repair._asked_again_with_the_record(
                "How is it there?", checked, desktop_cognitive_engine_required=False, protected_foreground_lane=False)

    served = asyncio.run(scenario("The sun is shining. I'm here with you."))
    assert served == "It's evening here, and I'm glad you wrote."
    assert "[WHAT THE RECORD SAYS]" in asked_with[0][-1]["content"] and "The sun is shining" in asked_with[0][-1]["content"]
    assert "You are" not in asked_with[0][-1]["content"], "a reading, never an instruction"
    served = asyncio.run(scenario("The sun is shining. I'm here with you."))  # the new draft is refuted too
    assert served == "I'm here with you.", "the first draft stands, with what the record refuted taken out"


def test_a_draft_with_escaped_line_breaks_is_decoded_not_asked_again(monkeypatch):
    """LIVE 15 November 2026 at 06:59: a draft whose line breaks came out as the two characters "\\n" was judged not
    speech and her turn was asked again in full, 308 tokens and 20 s more. Her words, decoded, are served."""
    from interface.routes import chat_reply_repair

    asked_again = []

    async def _asked_again(*_args, **_kwargs):
        asked_again.append(True)
        return "A second draft nobody needed."

    async def through_record(_message, text, _refuted=None):
        return text

    monkeypatch.setattr(chat_reply_repair, "_asked_again_as_asked", _asked_again)
    monkeypatch.setattr(chat_reply_repair, "_through_the_record", through_record)
    draft = "Mostly the conversation about tide clocks.\\n\\nI kept turning over why the moon pulls unevenly."

    served = asyncio.run(chat_reply_repair._stabilize_user_facing_reply("What's been on your mind?", draft))

    assert served == "Mostly the conversation about tide clocks.\n\nI kept turning over why the moon pulls unevenly."
    assert not asked_again


def test_a_lock_cut_short_by_the_prompt_budget_is_taken_out_too():
    """LIVE 16 November 2026, 06:23 UTC: a person's desktop turn went to her cortex with the identity lock cut at the
    head of an over-budget system prompt (a third of a 6,617-character cap, inside the lock's 2,353), and the strip,
    matching the whole lock only, left it in. Her census counted it."""
    from core.brain import what_she_is_given
    from core.synthesis import get_identity_lock

    lock = get_identity_lock().strip()
    head = lock[:2205]
    system = f"{head}\n\n[... mid-prompt trimmed for latency ...]\n\n## RESPONSE CONTRACT\n- shape: plain"
    given, _system = what_she_is_given.for_her_model(
        [{"role": "system", "content": system}, {"role": "user", "content": "What is on my screen?"}], "",
        {"origin": "response_generation_user", "strict_answer_contract": True}, True)
    kept = given[0]["content"]
    assert lock[:40] not in kept and head[-40:] not in kept
    assert "## RESPONSE CONTRACT" in kept, "the lane's contract stays"


def _served_of(monkeypatch, drafts, question="Who left the gate open?"):
    from interface.routes import chat_reply_repair

    waiting, asked = iter(drafts[1:]), []

    class _Gate:
        async def think(self, prompt, **kwargs):
            asked.append(prompt)
            return next(waiting)

    monkeypatch.setattr(chat_reply_repair, "_apply_aura_voice_shaping_compat", lambda text, _message: text)
    monkeypatch.setattr(chat_reply_repair, "resolve_inference_gate", lambda: _Gate())

    async def scenario():
        with asked_module.a_turn_is_asked():
            asked_module.keep(prompt=question, messages=[{"role": "user", "content": question}], system_prompt="", max_tokens=566)
            return await chat_reply_repair._stabilize_user_facing_reply(question, drafts[0])

    return asyncio.run(scenario()), asked


def test_a_title_over_nothing_but_an_announcement_is_asked_again(monkeypatch):
    """LIVE 25 December 2026, in the scored run: her model ended after a title and a line that said she would now look into it.
    The line was taken out, the title was taken for a reply, and nothing was sent."""
    answer = "Rosa left it open: she was the last one through, and the latch was still warm."
    served, asked = _served_of(monkeypatch, ["# Finding who left the gate open\n\nLet me go through the clues and weigh them.", answer])
    assert served == answer and asked == ["Who left the gate open?"]


def test_a_title_with_something_under_it_is_served_as_it_stands(monkeypatch):
    draft = "# Who left the gate open\n\nRosa did. She was the last one through."
    served, asked = _served_of(monkeypatch, [draft])
    assert served == draft and not asked


def test_a_title_she_was_asked_for_is_a_reply(monkeypatch):
    served, asked = _served_of(monkeypatch, ["# The Gate at Night"], "Give me a title for a story about a gate.")
    assert served == "# The Gate at Night" and not asked
