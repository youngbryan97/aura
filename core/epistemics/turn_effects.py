"""The evidence side of the honesty check, as a runtime fact rather than a read.

Every guard in the honesty layer needs the same input: did anything verifiably
happen in the world on THIS turn? Until now each guard answered that question
differently. ``unverified_effect_correction`` (gone since 19 November 2026) was handed the desktop task's own
receipt list, which exists only inside the desktop lane, so on every other lane
— the fast conversational path, the protected foreground route, a reply
composed after a planner declined — the answer defaulted to "no receipts" by
absence of a channel rather than by absence of an effect. And the general
reply path had no access to it at all: the only effect check that reached
``_stabilize_user_facing_reply`` was the filesystem one, which can see a
claimed *path* and nothing else.

``core/runtime/turn_outcome.py`` already defines the right structure. It has
``declare_effect`` and ``observe_effect``, a ``VerificationGrade`` that
distinguishes "a component said so" from "something looked", a ContextVar so
concurrent turns cannot read each other's evidence, and a ``TurnOutcome`` bound
around the live chat turn in core/brain/cognitive_engine.py.

Neither method had a single production caller. The structure was correct and
empty — a writer with no reader, which is the defect class this codebase has
now hit often enough to name. This module is the wiring: lanes that cause
effects record them here, and guards that need to know ask here.

The grade matters and is not cosmetic. ``receipt["ok"]`` from the desktop lane
is genuinely strong — it is true only when the tool returned success AND
``_verify_step_effect`` independently confirmed the effect — so it lands as
OBSERVED. A tool that merely returned success lands as ASSERTED, and
``is_confirmed`` refuses to count it. That distinction is the reason a false
completion claim is catchable at all.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from core.runtime.tool_result_contracts import tool_receipt_is_unconfirmed
from core.runtime.turn_outcome import VerificationGrade, current_turn

__all__ = [
    "record_verified_effects",
    "step_effect_custody",
    "receipt_verifies_effect",
    "turn_effect_evidence",
    "turn_has_verified_effect",
    "request_expects_action",
]

logger = logging.getLogger(__name__)


def receipt_verifies_effect(receipt: Mapping[str, Any], *, adapter_output: bool = False) -> bool:
    """Check a verified step receipt or an adapter's explicit observation."""
    if receipt.get("ok") is not True or (adapter_output and receipt.get("effect_verified") is not True):
        return False
    if tool_receipt_is_unconfirmed(receipt):
        return False
    layer: Any = receipt
    seen: set[int] = set()
    while isinstance(layer, Mapping):
        if (id(layer) in seen or layer.get("ok") is False or layer.get("effect_verified") is False
                or layer.get("effect_observed") is False or layer.get("input_dispatched") is False
                or layer.get("simulated") is True
                or layer.get("dry_run") is True or layer.get("already_true_at_the_start")):
            return False
        seen.add(id(layer))
        layer = layer.get("result")
    return True


def step_effect_custody(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Project the checked action, object and disposition out of a step receipt."""
    action = str(receipt.get("action") or "").strip()
    evidence = str(receipt.get("effect_evidence") or "").strip()
    verified = receipt_verifies_effect(receipt, adapter_output=True)
    # A terminal success flag alone is insufficient. Older receipts with
    # no affirmative postcondition measurement leave the effect open.
    unsettled = tool_receipt_is_unconfirmed(receipt) or (
        receipt.get("ok") is True and type(receipt.get("effect_verified")) is not bool
    )
    result = receipt.get("result") if isinstance(receipt.get("result"), dict) else {}
    try:
        from core.epistemics.effect_registry import effect_spec

        spec = effect_spec(action)
        fields = tuple(spec.evidence_fields) if spec is not None else ()
    except (ImportError, AttributeError, TypeError, ValueError):
        fields = ()
    # What the step names as its object, where it names one; then the registry's evidence fields.
    object_ref = str(receipt.get("object") or "")
    for field in () if object_ref else fields:
        candidate = result.get(field, receipt.get(field))
        if candidate not in (None, "", [], {}):
            object_ref = str(candidate)
            break
    observed_content = ""
    if action in {"read_screen_text", "inspect_screen"}:
        observed_content = str(
            result.get("text")
            or result.get("summary")
            or receipt.get("text")
            or receipt.get("summary")
            or ""
        )
    failure_detail = str(
        receipt.get("error")
        or result.get("error")
        or receipt.get("effect_evidence")
        or result.get("status")
        or ("step outcome unconfirmed" if unsettled else "step did not verify")
    ).strip()
    dispatched = receipt.get("input_dispatched", result.get("input_dispatched"))
    return {
        "action": action,
        "object_ref": object_ref,
        "ok": verified,
        "effect_observed": verified,
        "input_dispatched": dispatched,
        "verification": "postcondition_verified" if verified else "unconfirmed" if unsettled else "failed",
        "evidence": evidence if verified else failure_detail,
        "observed_content": observed_content,
    }


def record_verified_effects(receipts: Any, *, lane: str = "desktop_task") -> int:
    """Put this lane's step receipts onto the current turn's effect ledger.

    Returns how many verified effects were recorded, so a caller can log the
    number without re-deriving it. Absent a bound turn the ledger is left
    alone: a background tick has no user-facing reply to keep honest. The
    receipt still goes to the turn's evidence custody, which has its own
    binding and refuses it where there is no turn; returning before it, as
    this did, kept a step's receipt from every turn bound without an outcome,
    and left that turn's record with the skill's bare error in its place.
    """

    from core.conversation.turn_evidence_custody import current_turn_evidence_custody

    if not isinstance(receipts, list):
        return 0
    outcome = current_turn()
    custody = current_turn_evidence_custody()
    if custody is not None and outcome is not None and custody.turn_id != outcome.turn_id:
        outcome = None
    recorded = 0
    for index, receipt in enumerate(receipts):
        if not isinstance(receipt, dict):
            continue
        action = str(receipt.get("action") or "").strip()
        if not action:
            continue
        dispatch_id = receipt.get("dispatch_id") or receipt.get("durable_receipt_id") or ""
        identity = dispatch_id or receipt.get("index", index)
        name = f"{lane}:{action}:{identity}"
        fields = step_effect_custody(receipt)
        verified = fields["effect_observed"]
        unsettled = fields["verification"] == "unconfirmed"
        result = receipt.get("result") if isinstance(receipt.get("result"), dict) else {}
        evidence = fields["evidence"]
        admitted = custody is None
        try:
            from core.conversation.surface_disposition import record_tool_receipt

            # The ledger below owns this effect. Custody supplies the same
            # account to chat even when the ledger is absent.
            admitted = record_tool_receipt(
                lane, **fields, mirror_to_turn=False, dispatch_id=str(dispatch_id),
            ) or admitted
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("turn surface receipt unavailable for %s: %s", action, exc)
        if outcome is None or not admitted:
            continue
        try:
            if verified:
                # The adapter's terminal status and its explicit verified
                # postcondition together support the observed grade.
                outcome.observe_effect(
                    name,
                    evidence or f"{action} verified",
                    verification=VerificationGrade.OBSERVED,
                )
                recorded += 1
            else:
                outcome.declare_effect(name, action)
                outcome.observe_effect(
                    name,
                    evidence,
                    verification=VerificationGrade.ASSERTED,
                )
                # A failed postcondition is still an observation of what
                # happened. Put its retry class on the same turn record so the
                # finalizer reports a known failure instead of "never
                # observed". Missing retryability remains retryable: another
                # attempt may succeed unless the child contract says it cannot.
                if not unsettled:
                    outcome.record_error(
                        evidence,
                        retryable=result.get("retryable") is not False,
                    )
        except RuntimeError:
            # The turn finalized underneath us. Late evidence cannot change a
            # decided turn, and refusing it is the ledger working as designed.
            logger.debug("turn outcome already finalized; effect %s not recorded", name)
            break
    return recorded


def turn_effect_evidence() -> dict[str, Any]:
    """What this turn can prove it did, for a guard about to trust a reply."""

    outcome = current_turn()
    if outcome is None:
        return {
            "bound": False,
            "verified_effects": 0,
            "declared_effects": 0,
            "has_verified_effect": False,
            "confirmed": [],
        }
    effects = outcome.effects()
    confirmed = [effect for effect in effects if effect.is_confirmed]
    return {
        "bound": True,
        "verified_effects": len(confirmed),
        "declared_effects": len(effects),
        "has_verified_effect": bool(confirmed),
        "confirmed": [
            {"name": effect.name, "observed": str(effect.observed or "")[:200]}
            for effect in confirmed[:32]
        ],
    }


def turn_has_verified_effect() -> bool:
    """Whether anything on this turn is entitled to be reported as done.

    False when no turn is bound, which is the conservative direction: a guard
    asking this is about to decide whether a completion claim has evidence, and
    "we lost the ledger" is not evidence.
    """

    outcome = current_turn()
    if outcome is None:
        return False
    return any(effect.is_confirmed for effect in outcome.effects())


def request_expects_action(user_message: Any) -> bool:
    """Whether the person asked for something to be DONE, not answered.

    Delegates to the runtime's own turn classifier rather than matching
    phrasings here. ``analyze_turn`` is what routing already consults, so the
    honesty guard and the router agree about what kind of turn this is by
    construction — a second opinion in a second module is how the two drift.
    """

    text = str(user_message or "").strip()
    if not text:
        return False
    try:
        from core.runtime.turn_analysis import analyze_turn

        analysis = analyze_turn(text)
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
        logger.debug("turn analysis unavailable for action-expectation check: %s", exc)
        return False
    if str(getattr(analysis, "intent_type", "")).upper() in {"SKILL", "TASK"}:
        return True
    try:
        from core.conversation.request_mood import assess_request_mood

        return bool(assess_request_mood(text).asks_for_action)
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
        logger.debug("request mood unavailable for action-expectation check: %s", exc)
        return False
