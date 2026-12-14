"""Review exact claims through independently checked evidence and local inquiry."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict
from typing import Any

from core.runtime.errors import FallbackClassification, record_degradation
from core.utils.concurrency import cancel_and_join
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.BeliefChallenger")


_BELIEF_CHALLENGER_RECOVERABLE_ERRORS = (
    ImportError,
    OSError,
    AttributeError,
    RuntimeError,
    TypeError,
    ValueError,
    TimeoutError,
)
_STOP_TIMEOUT_S = 5.0


def _record_belief_challenger_degradation(
    exc: BaseException,
    *,
    action: str,
    severity: str = "degraded",
    extra: dict[str, Any] | None = None,
) -> None:
    record_degradation(
        "belief_challenger",
        exc,
        severity=severity,
        action=action,
        classification=FallbackClassification.SAFE_FALLBACK,
        receipt_required=True,
        extra=extra,
    )


class BeliefChallenger:
    """Offer beliefs for independent review without treating a debate as evidence."""

    name = "belief_challenger"
    _CHALLENGE_COOLDOWN = 3600.0

    def __init__(self):
        self._epistemic = None
        self._inquiry = None
        self.running = False
        self._challenge_task: asyncio.Task | None = None
        self._last_challenged_at: dict[str, float] = {}
        self._lifecycle_lock = asyncio.Lock()

    async def start(self):
        async with self._lifecycle_lock:
            if self.running and self._challenge_task and not self._challenge_task.done():
                return {
                    "ok": True,
                    "already_running": True,
                    "event_registered": False,
                    "dependencies": self._dependency_status(),
                }

            self._resolve_dependencies()
            self.running = True
            self._challenge_task = get_task_tracker().create_task(
                self._challenge_loop(),
                name="BeliefChallenger",
            )

            event_registered = False
            try:
                from core.event_bus import get_event_bus

                await get_event_bus().publish(
                    "mycelium.register",
                    {
                        "component": "belief_challenger",
                        "hooks_into": [
                            "epistemic_tracker",
                            "inquiry_engine",
                        ],
                    },
                )
                event_registered = True
            except (ImportError, AttributeError, RuntimeError) as exc:
                _record_belief_challenger_degradation(
                    exc,
                    action="started belief challenger loop without mycelium event-bus registration",
                    severity="warning",
                    extra={"event": "mycelium.register"},
                )
                logger.warning("BeliefChallenger event-bus registration failed: %s", exc)

            logger.info("BeliefChallenger online for independent claim review.")
            return {
                "ok": True,
                "already_running": False,
                "event_registered": event_registered,
                "dependencies": self._dependency_status(),
            }

    async def stop(self):
        async with self._lifecycle_lock:
            self.running = False
            if self._challenge_task and not self._challenge_task.done():
                await cancel_and_join(
                    self._challenge_task, owner="core.epistemics.belief_challenger", timeout=_STOP_TIMEOUT_S
                )

    def _resolve_dependencies(self) -> None:
        try:
            from core.container import ServiceContainer

            self._epistemic = ServiceContainer.get("epistemic_tracker", default=None)
            self._inquiry = ServiceContainer.get("inquiry_engine", default=None)
        except (ImportError, AttributeError, RuntimeError) as exc:
            self._epistemic = None
            self._inquiry = None
            _record_belief_challenger_degradation(
                exc,
                action="started belief challenger with dependencies unavailable until next restart",
                severity="warning",
            )

    def _dependency_status(self) -> dict[str, bool]:
        return {
            "epistemic_tracker": self._epistemic is not None,
            "inquiry_engine": self._inquiry is not None,
        }

    async def _challenge_loop(self):
        """Periodically submit a held claim for independent review."""
        while self.running:
            try:
                # Sleep in small increments to allow responsive shutdown
                for _ in range(120):  # 120 * 10s = 1200s
                    if not self.running:
                        break
                    await asyncio.sleep(10)

                if self.running:
                    await self.review_next_claim()
            except asyncio.CancelledError:
                logger.debug("BeliefChallenger loop cancelled")
                break
            except _BELIEF_CHALLENGER_RECOVERABLE_ERRORS as e:
                _record_belief_challenger_degradation(
                    e,
                    action="kept belief challenger loop alive after challenge cycle failure",
                    severity="warning",
                )
                logger.error("Error in BeliefChallenger loop: %s", e)
                await asyncio.sleep(60)  # Back off on error

    async def review_next_claim(self) -> dict[str, Any]:
        if self._epistemic is None or self._inquiry is None:
            return {"ok": False, "reason": "dependencies_unavailable"}

        moment = time.monotonic()
        claims = tuple(dict.fromkeys(
            " ".join(node.concept.split()) for node in self._epistemic.get_profile().strong_nodes
            if isinstance(node.concept, str) and node.concept.strip()
        ))
        self._last_challenged_at = {
            claim: at for claim, at in self._last_challenged_at.items()
            if claim in claims
        }
        never = float("-inf")
        eligible = (
            claim for claim in claims
            if moment - self._last_challenged_at.get(claim, never) >= self._CHALLENGE_COOLDOWN
        )
        claim = min(eligible, key=lambda text: self._last_challenged_at.get(text, never), default=None)
        if claim is None:
            return {"ok": False, "reason": "no_unreviewed_claim"}
        self._last_challenged_at[claim] = moment
        review = await self._review(claim)
        return {"ok": review["state"] in {"checked", "open"}, "review": review}

    async def challenge_pair(self, a: str, b: str) -> dict[str, Any]:
        """Check each claim on its own evidence before drawing any conclusion."""
        if self._inquiry is None:
            return {"ok": False, "reason": "dependencies_unavailable"}
        claims = tuple(dict.fromkeys(" ".join(text.split()) for text in (a, b)))
        if len(claims) != 2 or not all(claims):
            return {"ok": False, "reason": "two_distinct_claims_required"}
        reviews = [await self._review(claim) for claim in claims]
        return {
            "ok": all(review["state"] in {"checked", "open"} for review in reviews),
            "checked": all(review["state"] == "checked" for review in reviews),
            "reviews": reviews,
        }

    async def _review(self, claim: str) -> dict[str, Any]:
        try:
            review = await self._inquiry.review_claim_async(claim)
        except _BELIEF_CHALLENGER_RECOVERABLE_ERRORS as exc:
            _record_belief_challenger_degradation(exc, action="left the claim unresolved after review failed")
            return {"claim": claim, "state": "unavailable", "reason": type(exc).__name__}
        if review is None:
            return {"claim": claim, "state": "unavailable", "reason": "review_not_admitted"}
        evidence = review.answer_evidence
        if evidence is not None and evidence.claim_value is not None and evidence.matches(review.question):
            return {"claim": review.question, "state": "checked", "inquiry_id": review.id,
                    "evidence": asdict(evidence)}
        state = "suspended" if review.status == "suspended" else "open"
        return {"claim": review.question, "state": state, "inquiry_id": review.id}

    def get_status(self) -> dict[str, Any]:
        dependencies = self._dependency_status()
        task_alive = self._challenge_task is not None and not self._challenge_task.done()
        return {
            "status": "active" if self.running else "idle",
            "healthy": self.running and task_alive and all(dependencies.values()),
            "dependencies": dependencies,
            "challenge_task_alive": task_alive,
            "last_reviewed_claims": len(self._last_challenged_at),
        }
