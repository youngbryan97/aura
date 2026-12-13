"""Bounded deliberation over supplied candidates and observed value evidence."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from core.brain.trace_logger import TraceLogger
from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service

if TYPE_CHECKING:
    from core.reasoning.native_system2 import System2Action


@dataclass
class Decision:
    action: str
    reason: str
    raw: str
    confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DeliberationController:
    """Return a candidate only when the computation can justify the choice."""

    DELIBERATION_TIMEOUT_S = 45.0

    def __init__(self, llm: Any = None, trace: TraceLogger | None = None):
        # Some callers still provide their voice client at construction.
        self.trace = trace

    async def deliberate(
        self, context: str, actions: Sequence[str | System2Action], temperature: float = 0.2, **opts: Any,
    ) -> Decision:
        names = [action if isinstance(action, str) else action.name for action in actions]
        decision = None
        reason = "No declared candidate can be selected."
        if names and opts.get("use_native_system2", True):
            try:
                seconds = opts.get("deliberation_timeout_s", self.DELIBERATION_TIMEOUT_S)
                decision = await asyncio.wait_for(
                    self._native_system2_deliberate(context, actions, **opts),
                    timeout=min(self.DELIBERATION_TIMEOUT_S, max(0.001, float(seconds))),
                )
                reason = "Native deliberation is unavailable."
            except (TimeoutError, RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
                reason = f"Native deliberation failed ({type(exc).__name__})."
                record_degradation("deliberation", exc, severity="warning", action="kept the choice open",
                                   enforce_failure_policy=False)
        elif names:
            reason = "Native deliberation was disabled."
        if decision is None:
            decision = Decision("", reason, "", 0.0, {"deliberated": False})
        if self.trace:
            self.trace.log({
                "type": "native_system2_deliberation",
                "context": context[:300],
                "actions": names,
                "decision": decision.__dict__,
            })
        return decision

    async def _native_system2_deliberate(
        self, context: str, actions: Sequence[str | System2Action], **opts: Any,
    ) -> Decision | None:
        from core.reasoning.native_system2 import SearchAlgorithm, System2SearchConfig

        system2 = get_runtime_service("native_system2", default=None)
        if system2 is None:
            return None
        config = System2SearchConfig(
            algorithm=SearchAlgorithm.HYBRID,
            budget=int(opts.get("system2_budget", max(12, min(72, len(actions) * 12)))),
            max_depth=int(opts.get("system2_depth", 2)),
            branching_factor=len(actions),
            beam_width=min(5, len(actions)),
            seed=opts.get("seed"),
            confidence_threshold=float(opts.get("system2_confidence_threshold", 0.56)),
        )
        ranked = await system2.rank_actions(
            context=context, actions=actions, config=config, source="deliberation_controller",
        )
        path = ranked.best_path_nodes
        chosen = path[1].action.name if len(path) > 1 and path[1].action is not None else None
        names = {action if isinstance(action, str) else action.name for action in actions}
        receipt = ranked.receipt
        estimates = receipt.candidate_evidence
        sources = {estimate["source"] for estimate in estimates.values()}
        common_source = len(sources) == 1 and sources <= {"caller", "learned", "learned_contextual"}
        own = estimates.get(chosen) if chosen is not None else None
        unique = own is not None and common_source and all(
            name == chosen or estimate["value"] < own["value"] for name, estimate in estimates.items()
        )
        evidence = receipt.preference_selection is not None or unique
        bounded = ranked.confidence >= config.confidence_threshold and ranked.uncertainty <= config.uncertainty_threshold
        holds = isinstance(chosen, str) and chosen in names and evidence and bounded
        encoded = receipt.to_dict()
        return Decision(
            action=chosen if holds else "",
            reason=receipt.commitment_reason if holds else "The available evidence did not settle a declared candidate.",
            raw=json.dumps(encoded, sort_keys=True),
            confidence=ranked.confidence if holds else 0.0,
            metadata={
                "deliberated": True,
                "native_system2": True,
                "system2_search_id": ranked.search_id,
                "system2_algorithm": ranked.algorithm.value,
                "system2_receipt": encoded,
                "will_receipt_id": receipt.will_receipt_id,
            },
        )
