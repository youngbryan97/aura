"""interface/routes/ambient.py
────────────────────────────
The bubble's only server surface: read her state, dismiss a message, tell
her where she was parked, and ask her what she already saw.

Everything that DECIDES is behind these — whether she observes, whether she
speaks, and whether a window is private. This module reads and forwards; it
never grants. A route that could make her speak would be a second authority
for unprompted speech, and there is exactly one.

The recall endpoint is the latency payoff and the reason the loop exists: a
question about the screen is answered from what she saw a moment ago instead
of from a capture that starts when the question arrives.
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from core.runtime.errors import record_degradation
from interface.auth import _require_internal

logger = logging.getLogger("Aura.Server.Ambient")

router = APIRouter()

_AMBIENT_ERRORS = (ImportError, AttributeError, RuntimeError, TypeError, ValueError)


class BubblePosition(BaseModel):
    x: float = Field(default=0.0)
    y: float = Field(default=0.0)
    sequence: int = Field(default=0, ge=0)


class RecallRequest(BaseModel):
    question: str = Field(default="", max_length=2000)


class UtteranceReceipt(BaseModel):
    receipt_id: str = Field(default="", max_length=32)


def _presence() -> Any:
    from core.perception.ambient_presence import get_ambient_presence

    return get_ambient_presence()


@router.get("/api/ambient/state")
async def ambient_state(surface: str = "") -> JSONResponse:
    """What the surface should show. Safe to poll.

    ``surface`` names the caller — only the AppKit-hosted bubble passes
    ``surface=native-bubble``. It does two things, and both are about the
    overlay rather than the message:
    it marks the bubble as a live host that can draw, and it collects a queued
    highlight exactly once. The restrained chat window reads the same endpoint
    without a surface and so never takes a rectangle it cannot draw.
    """
    try:
        return JSONResponse(_presence().state(surface=surface))
    except _AMBIENT_ERRORS as exc:
        record_degradation(
            "ambient_routes", exc, severity="warning",
            action="bubble state unavailable; the surface keeps its last render",
        )
        # 200 with an explicit unavailable flag, not 500: the bubble treats a
        # failed poll as "keep showing what she last said", and a 500 here
        # would be indistinguishable from her having withdrawn it.
        return JSONResponse(
            {
                "mode": "unknown",
                "has_utterance": False,
                "utterance": "",
                "available": False,
                "reason": type(exc).__name__,
            }
        )


@router.post("/api/ambient/clear", dependencies=[Depends(_require_internal)])
async def ambient_clear(payload: UtteranceReceipt | None = None) -> JSONResponse:
    """The person dismissed the message. It does not come back."""
    try:
        return JSONResponse({"ok": _presence().clear_utterance(payload.receipt_id if payload else "")})
    except _AMBIENT_ERRORS as exc:
        record_degradation("ambient_routes", exc, severity="warning",
                           action="dismissal not applied")
        return JSONResponse({"ok": False, "error": type(exc).__name__}, status_code=503)


@router.post("/api/ambient/rendered", dependencies=[Depends(_require_internal)])
async def ambient_rendered(payload: UtteranceReceipt) -> JSONResponse:
    """The surface presented this occurrence of an utterance."""
    try:
        return JSONResponse({"ok": await _presence().acknowledge_utterance(payload.receipt_id)})
    except _AMBIENT_ERRORS as exc:
        record_degradation("ambient_routes", exc, severity="warning", action="display receipt could not be kept")
        return JSONResponse({"ok": False, "error": type(exc).__name__}, status_code=503)


@router.post("/api/ambient/companion-turn", dependencies=[Depends(_require_internal)])
async def ambient_companion_turn(payload: dict) -> JSONResponse:
    """What the companion window is doing, for the bubble it collapses into.

    The companion page keeps running when its window is ordered out, so a
    message sent and then collapsed is answered into a window nobody is
    looking at. The bubble showed neither that she was working nor that an
    answer had landed — reported live 2026-08-10: "no typing indicator, no
    indicator when a message has arrived or is waiting".
    """
    try:
        presence = _presence()
        state = str((payload or {}).get("state") or "").strip().lower()
        if state == "working":
            presence.note_companion_turn(working=True)
        elif state == "reply_waiting":
            presence.note_companion_reply_waiting()
        elif state in {"idle", "read"}:
            presence.note_companion_turn(working=False)
            presence.clear_companion_reply_waiting()
        else:
            return JSONResponse(
                {"ok": False, "error": "unknown_state", "state": state},
                status_code=400,
            )
        return JSONResponse({"ok": True, "state": state})
    except _AMBIENT_ERRORS as exc:
        record_degradation(
            "ambient_routes",
            exc,
            severity="warning",
            action="companion turn state not reflected on the bubble",
        )
        return JSONResponse({"ok": False, "error": type(exc).__name__}, status_code=503)


@router.post("/api/ambient/position", dependencies=[Depends(_require_internal)])
async def ambient_position(payload: BubblePosition) -> JSONResponse:
    """Where she was parked, so it survives a restart.

    The disk write is awaited on the async lane rather than done inside
    ``move_bubble``: that runs on the event loop, and a sync fsync there once
    froze the live runtime for twenty minutes. ``persisted`` is reported
    rather than assumed, because "position persists" was the claim that did
    not hold — it was held in memory and lost on every restart.
    """
    try:
        presence = _presence()
        x, y = presence.move_bubble(payload.x, payload.y)
        acknowledged = bool(
            payload.sequence
            and presence.acknowledge_bubble_move(
                sequence=payload.sequence, x=x, y=y
            )
        )
        persisted = await presence.persist_bubble_position()
        return JSONResponse(
            {
                "ok": True,
                "position": [x, y],
                "persisted": persisted,
                "acknowledged": acknowledged,
                "sequence": payload.sequence,
            }
        )
    except _AMBIENT_ERRORS as exc:
        record_degradation("ambient_routes", exc, severity="debug",
                           action="bubble position not retained")
        return JSONResponse({"ok": False}, status_code=503)


@router.post("/api/ambient/visibility", dependencies=[Depends(_require_internal)])
async def ambient_visibility(payload: dict) -> JSONResponse:
    """Hide or show her. Hiding stops observation, not just display.

    This is the one control that must not be cosmetic: a "hidden" companion
    that keeps reading the screen is worse than a visible one.
    """
    from core.perception.ambient_presence import PresenceMode

    wanted = str((payload or {}).get("mode") or "").strip().lower()
    if wanted not in {mode.value for mode in PresenceMode}:
        return JSONResponse(
            {"ok": False, "error": f"unknown mode {wanted!r}"}, status_code=400
        )
    try:
        applied = _presence().set_mode(wanted)
        return JSONResponse({"ok": True, "mode": applied.value})
    except _AMBIENT_ERRORS as exc:
        record_degradation("ambient_routes", exc, severity="warning",
                           action="visibility change not applied")
        return JSONResponse({"ok": False}, status_code=503)


@router.post("/api/ambient/recall", dependencies=[Depends(_require_internal)])
async def ambient_recall(payload: RecallRequest) -> JSONResponse:
    """What she already saw that bears on this question.

    Returns ``fresh: false`` with an empty body when she has not looked —
    which the caller must read as "capture now", never as "there is nothing
    on the screen". Those are different answers and only one of them is a
    fact about the world.
    """
    question = str(payload.question or "").strip()
    if not question:
        return JSONResponse({"ok": False, "error": "question required"}, status_code=400)
    try:
        recalled = _presence().recall_for(question)
    except _AMBIENT_ERRORS as exc:
        record_degradation("ambient_routes", exc, severity="warning",
                           action="ambient recall failed; caller must capture fresh")
        recalled = ""
    return JSONResponse(
        {
            "ok": True,
            "fresh": bool(recalled),
            "observation": recalled,
            "note": (
                ""
                if recalled
                else "she has not looked recently; capture before answering"
            ),
        }
    )
