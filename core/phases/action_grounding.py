"""Reconcile authored action claims with receipts from the current turn.

A marker or claim in a response is text. Dispatch receipts come from the
runtime that actually executed the action and can establish what happened.
"""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# Regexes that catch the most common marker forms Aura's LLM has been
# emitting. The match captures the skill name plus any tail text on the
# same line — the tail is discarded because the skill output will replace
# it.
_MARKER_RE = re.compile(
    r"\[(?:SKILL_RESULT|SKILL|ACTION|TOOL|SKILL_INVOCATION)\s*:\s*([a-zA-Z_][a-zA-Z0-9_]*)(?:\(([^)]*)\))?\s*\]"
    r"\s*([^\n]*)",
    re.IGNORECASE,
)

# First-person action claims the model tends to hallucinate when no skill
# actually ran. These only fire the "unverified" audit path — they do not
# edit the user-visible text, because the user is the one demanding
# grounding evidence.
_ACTION_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bI\s+(just\s+)?(?:opened|launched|started)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9 _.-]+?)(?:\.| app| application)?\b", re.I),
    re.compile(r"\bI\s+(?:just\s+)?(?:typed|wrote|entered)\s+['\"`]", re.I),
    re.compile(r"\bI\s+(?:just\s+)?(?:clicked|pressed)\s+", re.I),
    re.compile(r"\bI\s+(?:just\s+)?(?:created|wrote)\s+(?:a\s+)?(?:new\s+)?(?:note|file|document)", re.I),
    re.compile(r"\bI\s+(?:just\s+)?(?:ran|executed)\s+(?:the\s+)?(?:command|terminal|script)", re.I),
    re.compile(r"\bI\s+(?:just\s+)?(?:searched|looked\s+up|browsed)\s+(?:for\s+)?", re.I),
    re.compile(r"\bthe\s+note\s+is\s+there\b", re.I),
)


@dataclass
class GroundingResult:
    """Result of grounding a single response."""

    grounded_text: str
    marker_hits: list[dict[str, Any]] = field(default_factory=list)
    claims_without_receipts: list[str] = field(default_factory=list)
    observed_actions: list[dict[str, Any]] = field(default_factory=list)
    replaced: int = 0

    @property
    def had_markers(self) -> bool:
        return bool(self.marker_hits)

    def as_dict(self) -> dict[str, Any]:
        return {
            "grounded_text": self.grounded_text,
            "marker_hits": list(self.marker_hits),
            "claims_without_receipts": list(self.claims_without_receipts),
            "observed_actions": list(self.observed_actions),
            "replaced": int(self.replaced),
            "had_markers": self.had_markers,
        }


def _observed_actions() -> list[dict[str, Any]]:
    from core.conversation.surface_disposition import turn_tool_receipts

    records = []
    for receipt in turn_tool_receipts():
        tool = str(receipt.get("tool") or "").strip()
        ok = receipt.get("ok") is True
        confirmed = ok and receipt.get("effect_observed") is True
        failed = not ok and receipt.get("input_dispatched") is True
        if tool and (confirmed or failed):
            records.append({
                "skill": tool, "action": str(receipt.get("action") or tool),
                "status": "executed" if confirmed else "executed_failed",
                "evidence": str(receipt.get("evidence") or "")[:240],
                "error": str(receipt.get("evidence") or "")[:240] if failed else "",
            })
    return records


async def ground_response(
    response: str, *, audit_callback: Callable[[dict[str, Any]], None] | None = None,
) -> GroundingResult:
    """Replace response markers using turn-owned evidence. This path has no executor."""
    text = str(response or "")
    observed = _observed_actions()
    result = GroundingResult(grounded_text=text, observed_actions=observed)

    for match in reversed(list(_MARKER_RE.finditer(text))):
        skill = match.group(1).casefold()
        held = [row for row in observed if row["skill"].casefold() == skill]
        if len(held) == 1 and held[0]["status"] == "executed":
            evidence = held[0]["evidence"] or held[0]["action"]
            replacement = f"Runtime verified the result of `{skill}`: {evidence}"
            status = "receipt_reported"
        elif len(held) == 1 and held[0]["status"] == "executed_failed":
            replacement = f"Runtime recorded that `{skill}` did not complete."
            status = "failure_reported"
        else:
            replacement = f"Runtime found no unique verified result for `{skill}` on this turn."
            status = "unverified"
        result.marker_hits.append({"skill": skill, "span": list(match.span()), "status": status, "replaced": True})
        result.replaced += 1
        text = text[:match.start()] + replacement + text[match.end():]

    result.marker_hits.reverse()
    result.claims_without_receipts = _unverified_claims(
        text, [item for item in observed if item["status"] == "executed"],
    )
    result.grounded_text = text
    if audit_callback is not None:
        try:
            audit_callback(result.as_dict())
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("The grounding audit callback raised and the turn carried on (%s)", type(exc).__name__)
    return result


def receipts_from_context(context: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Extract any skill receipts the pipeline already recorded."""
    if not context:
        return []
    receipts = context.get("skill_receipts") or context.get("skill_invocations")
    if not receipts:
        return []
    if isinstance(receipts, dict):
        receipts = [receipts]
    return [r for r in receipts if isinstance(r, dict)]


def check_unverified_action_claims(
    response: str,
    *,
    skill_receipts: Iterable[dict[str, Any]] = (),
) -> list[str]:
    """Return every hallucinated-action phrase that lacks a matching receipt.

    This is the memory/belief gate: code that writes "I took action X" to
    the life ledger or belief graph should refuse if this list is
    non-empty, unless there's a matching receipt.
    """
    return _unverified_claims(response, list(skill_receipts))


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


#: Grounding outcomes where a skill was really dispatched and did not succeed.
_FAILED_DISPATCHES: frozenset[str] = frozenset({"executed_failed", "dispatch_error"})


def remember_last_action(world: Any, result: GroundingResult) -> dict[str, Any] | None:
    """Tell the world model what she just did, in the shape it reads.

    `observe_cycle` shows the world model an action read off
    `world.facts["last_action"]`: whether there was one, whether it was
    verified, and whether she was the one who did it. Only the subject-core
    driver wrote that fact. In the running organism nothing did, so the world
    model was shown that she never acted, and what she did could not change
    what it predicted.

    The newest action with a current-turn receipt counts, succeeded or failed.
    """
    facts = getattr(world, "facts", None)
    if not isinstance(facts, dict):
        return None
    dispatched = [
        hit for hit in result.observed_actions
        if hit.get("status") == "executed" or hit.get("status") in _FAILED_DISPATCHES
    ]
    if not dispatched:
        return None
    hit = dispatched[-1]
    ok = hit.get("status") == "executed"
    record = {
        "intended": str(hit.get("skill") or ""),
        "verified": ok,
        "at": time.time(),
        "actor": "self",
        "kind": str(hit.get("skill") or ""),
        "outcome": "succeeded" if ok else "failed",
    }
    facts["last_action"] = record
    return record


def perceive_failed_actions(world: Any, result: GroundingResult) -> int:
    """Put each skill that ran and failed into the percept stream as an error.

    Her own action failing is something she perceives, the way a message
    arriving is. The affect phase maps an `error` percept to fear and
    frustration, and until this nothing in production emitted one, so that
    route was exercised only by the subject-core harness. A marker that
    dispatched nothing is not a failure she saw, and is left out.
    """
    from core.state.percepts import emit_percept

    emitted = 0
    for hit in result.observed_actions:
        if hit.get("status") not in _FAILED_DISPATCHES:
            continue
        record = emit_percept(
            world,
            "error",
            content=f"{hit.get('skill')} failed: {hit.get('error') or 'no reason given'}",
            source="action_grounding",
            skill=hit.get("skill"),
            status=hit.get("status"),
        )
        emitted += record is not None
    return emitted


def _unverified_claims(
    text: str, skill_receipts: list[dict[str, Any]]
) -> list[str]:
    receipt_skills = {str(r.get("skill") or "").lower() for r in skill_receipts}
    lowered = text.lower()
    if receipt_skills:
        # If any receipts exist, only flag claims for different categories.
        if "computer_use" in receipt_skills or "os_manipulation" in receipt_skills:
            return []
    flagged: list[str] = []
    for pattern in _ACTION_CLAIM_PATTERNS:
        for match in pattern.finditer(lowered):
            flagged.append(match.group(0))
    return flagged
