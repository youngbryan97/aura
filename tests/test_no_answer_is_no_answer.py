"""Where nothing answered, what her code is given is no answer, and never words it could take for one.

Aura, 30 November 2026, of where her model is asked: which "were actually live versus silently falling back". Her router
gave "ROUTER_ERROR: ..." or a sentence meant for a person as what her model had said. What stood in for her model
before it had loaded answered everything with "I'm Aura.".
"""
from __future__ import annotations

import asyncio
import inspect

import pytest

from core.brain import llm_health_router as module
from core.brain.generation_provenance import generation_metadata_of
from core.brain.llm_health_router import HealthAwareLLMRouter
from core.skills.desktop_task import _is_still_coming_up

pytestmark = pytest.mark.unit

A_PERSON = {"origin": "desktop_user", "foreground_request": True}
HER_CODE = {"origin": "autonomous_task_engine", "foreground_request": True}


def _router(came: dict, *, background: bool = False) -> HealthAwareLLMRouter:
    router = HealthAwareLLMRouter.__new__(HealthAwareLLMRouter)

    async def generate_with_metadata(*_args, **_kwargs):
        return dict(came)

    router.generate_with_metadata = generate_with_metadata
    router._publish_generation_metadata = lambda *_args, **_kwargs: None
    router.get_last_generation_metadata = lambda: {}
    router._is_background_request = lambda **_kwargs: background
    return router


def _asked(way: str, came: dict, how: dict, **more):
    router = _router(came)
    return asyncio.run(getattr(router, way)("Is this so? Say YES or NO.", **how, **more))


NOTHING = [{"ok": False, "text": "", "error": "client_returned_no_text", "endpoint": "Cortex"},
           {"ok": False, "text": "", "error": "worker_not_alive", "endpoint": "all_failed"},
           {"ok": False, "text": "   ", "error": "unknown", "endpoint": "none"}]


@pytest.mark.parametrize("way", ["generate", "think"])
@pytest.mark.parametrize("came", NOTHING)
def test_what_her_code_asks_for_and_does_not_get_is_nothing(way, came) -> None:
    assert not str(_asked(way, came, HER_CODE) or "").strip()


@pytest.mark.parametrize("way", ["generate", "think"])
@pytest.mark.parametrize("more", [{"schema": {"type": "object"}}, {"output_shape": "json_object"},
                                  {"internal_inference": True}, {"_non_chat_inference": True}])
def test_something_asked_for_in_a_persons_turn_to_be_read_by_code_is_not_a_reply_to_them(way, more) -> None:
    assert not str(_asked(way, NOTHING[0], A_PERSON, **more) or "").strip()


@pytest.mark.parametrize("way", ["generate", "think"])
@pytest.mark.parametrize("came", NOTHING)
def test_a_person_waiting_for_a_reply_is_given_no_words_for_her(way, came) -> None:
    """Until 16 December 2026 they were told "I lost the reply lane for a moment. Ask that again and I'll answer
    cleanly.", as her reply, in her voice and kept as hers."""
    assert not str(_asked(way, came, A_PERSON) or "").strip()


def test_the_window_shows_the_runtimes_notice_where_nothing_came_back() -> None:
    from core.conversation.runtime_notice import RUNTIME, no_reply_fields
    from interface.routes.chat_reply_assessment import _looks_semantically_glitched

    came = _asked("generate", NOTHING[0], A_PERSON)
    assert generation_metadata_of(came)["string_surface_fallback"] is True
    assert _looks_semantically_glitched("Is this so?", came) == (True, "empty_reply")
    shown = no_reply_fields("No reply formed for this message. Send it again to retry.")
    assert (shown["response"], shown["said_by"]) == ("", RUNTIME) and shown["notice"]


@pytest.mark.parametrize("way", ["generate", "think"])
def test_nothing_is_said_for_her_in_a_turn_of_her_own(way) -> None:
    assert not str(_asked(way, NOTHING[0], A_PERSON, her_own_turn=True) or "").strip()


@pytest.mark.parametrize("way", ["generate", "think"])
def test_what_her_model_did_say_is_given_as_it_was(way) -> None:
    assert _asked(way, {"ok": True, "text": "NO, it is not."}, HER_CODE) == "NO, it is not."


def test_how_it_ended_is_carried_on_the_answer_with_nothing_in_it() -> None:
    came = _asked("generate", NOTHING[1], HER_CODE)
    assert came == "" and not came
    ended = generation_metadata_of(came)
    assert (ended["error"], ended["endpoint"], ended["string_surface_fallback"]) == ("worker_not_alive", "all_failed", True)


def test_a_lane_that_is_coming_up_is_still_told_from_one_that_refused() -> None:
    assert _is_still_coming_up(_asked("generate", NOTHING[1], HER_CODE))
    assert not _is_still_coming_up(_asked("generate", NOTHING[2], HER_CODE))
    assert not _is_still_coming_up("") and not _is_still_coming_up("The lane was worker_not_alive that evening.")


def test_her_router_has_no_error_in_words_to_give() -> None:
    assert "ROUTER_ERROR:" not in inspect.getsource(HealthAwareLLMRouter.generate)
    assert "RESPONSE GUARANTEE" not in inspect.getsource(module)


def test_what_stands_in_for_her_model_gives_no_answer() -> None:
    from core.brain.llm import autonomous_brain_integration
    from core.brain.llm.autonomous_brain_integration import ReflexClient
    from core.kernel.organ_fallbacks import FallbackLLM
    from core.providers.cognitive_provider import ProxyLLMRouter

    for stand_in in (FallbackLLM(), ProxyLLMRouter(), ReflexClient()):
        assert asyncio.run(stand_in.think("Are you drifting? Say DRIFTING or not.")) == ""
    assert asyncio.run(ProxyLLMRouter().generate("x")) == ""
    assert not hasattr(autonomous_brain_integration, "NOTHING_CAN_ANSWER")
    assert not hasattr(module, "UNANSWERED")
