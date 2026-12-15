"""What her senses read for a chat turn before she answers: her microphone, for a spoken turn, and her sight when the
person asks something only looking can answer.

Moved out of interface/routes/chat_preflight.py whole, so that module shrinks rather than grows (tools/lint_module_size.py).
"""
from __future__ import annotations

import asyncio  # noqa: F401  (read by the sight step)
import time
from typing import Any

from core.runtime.errors import record_degradation  # noqa: F401  (read by the sight step)
from interface.routes.chat_common import (
    _CHAT_RECOVERABLE_ERRORS,  # noqa: F401
    _INTERNAL_SURFACE_HEARD_AT,
    logger,  # noqa: F401
)


def _heard_at(request: Any) -> float:
    """When this turn's words came through her microphone, or 0.0 for a turn that was not spoken.

    Her voice session sets it in-process. Her server wake lane posts over loopback with the voice surface header, and
    only a loopback post is believed: a header is something any client can send.
    """
    heard_at = float(_INTERNAL_SURFACE_HEARD_AT.get() or 0.0)
    if heard_at > 0.0:
        return heard_at
    headers = getattr(request, "headers", None)
    client = getattr(request, "client", None)
    host = str(getattr(client, "host", "") or "")
    if headers is None or host not in {"127.0.0.1", "::1", "localhost"}:
        return 0.0
    return time.time() if str(headers.get("X-Aura-Surface") or "").strip().lower() == "voice" else 0.0


def _record_the_microphone_reading(words: Any, request: Any = None) -> dict[str, Any] | None:
    """A turn that came through her microphone carries that reading, as a camera read does.

    LIVE 13 November 2026 he asked aloud "can you hear me?" and she answered that her audio input was inactive and
    his text was landing directly with her: the turn's evidence had no microphone channel in it, so the only reading
    she had of her ears was her own guess. A typed turn records nothing here.
    """
    heard_at = _heard_at(request)
    if heard_at <= 0.0:
        return None
    from core.conversation.turn_evidence_custody import (
        record_turn_grounding,
        record_turn_sensory_evidence,
    )
    from core.senses.turn_evidence import (
        build_microphone_turn_evidence,
        sensory_evidence_grounding_block,
    )

    reading = build_microphone_turn_evidence(words, source="voice_governed_turn", heard_at=heard_at)
    record_turn_sensory_evidence(reading)
    record_turn_grounding(sensory_evidence_grounding_block(reading))
    return reading


def camera_control_reading(turn_on: bool, state: dict[str, Any]) -> str:
    """What came of switching her camera this turn, as data: what was asked, whether it was done, and what failed."""
    lines = ["[CAMERA CONTROL THIS TURN]", f"asked: switch {'on' if turn_on else 'off'}"]
    if state.get("ok"):
        lines += [f"done: yes, by the {state.get('mode') or 'camera'} path", f"camera now: {'on' if turn_on else 'off'}"]
    else:
        lines += ["done: no", f"failure: {state.get('error') or 'unknown'}",
                  f"camera now: {'on' if state.get('enabled') else 'off'}"]
    return "\n".join(lines)


async def _run_chat_preflight_sight_how_many(_original_user_message: str, _turn_sensory_evidence: dict[str, Any] | None, body: Any) -> dict[str, Any] | None:
    # Sight. "How many fingers am I holding up" is answerable only by
    # looking, now, at this resolution — the presence lane's thumbnail
    # cannot count fingers and may be seconds old. So the frame is
    # captured for this turn and read by the multimodal model, and
    # what it saw is injected as an observation she then speaks from.
    #
    # It is injected as a *reading*, not as an answer: the vision
    # model's job is to say what is in the image, and hers is to
    # answer the person. A 2B model asked to also be conversational
    # starts hedging in assistant register instead of saying what is
    # in front of it.
    from interface.routes import chat_preflight as _chat_preflight

    try:
        from core.language.sight_intent import classify as _classify_sight

        # This step handles direct requests. It has no use for a semantic
        # suggestion that carries no camera authority. The stage took
        # 15.9s on a text-only turn when it still computed suggestions.
        _sight = await asyncio.to_thread(_classify_sight, _original_user_message, action_only=True)
        if _sight.kind == "look":
            from core.senses.sight import look as _look

            # Asking what is physically present is consent for this one
            # capture. It does not enable ambient vision or alter the
            # persisted privacy setting.
            _seen = await _look(
                _sight.question,
                explicit_user_consent=True,
            )
            from core.conversation.turn_evidence_custody import (
                record_turn_grounding,
                record_turn_sensory_evidence,
            )
            from core.senses.turn_evidence import (
                build_camera_turn_evidence,
                sensory_evidence_grounding_block,
            )

            _turn_sensory_evidence = build_camera_turn_evidence(
                _sight.question,
                ok=bool(_seen.ok),
                observation=_seen.answer,
                cause=_seen.cause,
                detail=_seen.detail,
                observed_at=(
                    _seen.frame.captured_at if _seen.frame is not None else time.time()
                ),
            )
            record_turn_sensory_evidence(_turn_sensory_evidence)
            record_turn_grounding(sensory_evidence_grounding_block(_turn_sensory_evidence))
            # What she saw, or why she could not, reaches her turn as the evidence recorded above
            # (core/brain/what_she_brings_to_a_turn.py), beside what the person said and not inside it. Here it was also
            # written in front of their words with orders on how to speak of it (F06).
        elif _sight.kind in ("camera_on", "camera_off"):
            _camera_state = await _chat_preflight._apply_camera_control(_sight.kind == "camera_on")
            # What came of it travels as a reading beside what the person said, as what was read for a turn does
            # (core/conversation/turn_evidence_custody.py). It was written in front of their words with orders: "Do not
            # claim it did", "Say so briefly the way a person confirms an action" (F06).
            from core.conversation.turn_evidence_custody import record_turn_world_evidence

            record_turn_world_evidence(camera_control_reading(_sight.kind == "camera_on", _camera_state))
    except _CHAT_RECOVERABLE_ERRORS as _sight_exc:
        record_degradation("chat.sight", _sight_exc)
        logger.debug("Chat sight preflight skipped: %s", _sight_exc)
    return _turn_sensory_evidence
