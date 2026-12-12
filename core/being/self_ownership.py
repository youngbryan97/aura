from __future__ import annotations

from typing import Any

from core.runtime.turn_outcome import current_turn

from .aura_now import OwnershipState


class OwnershipTracker:
    """Read execution evidence from the active turn's runtime ledger."""

    def assess(
        self,
        *,
        intended_action: str = "",
        predicted_outcome: str = "",
        actual_outcome: str = "",
        tool_failed: bool = False,
        external_override: bool = False,
        memory_influence: bool = False,
    ) -> OwnershipState:
        # The sample carries caller descriptions for legacy consumers. Neither
        # matching descriptions nor remembering an intent observes an effect.
        del intended_action, predicted_outcome, actual_outcome, memory_influence
        turn = current_turn()
        executions = turn.verified_execution_count() if turn is not None else 0
        if external_override:
            return OwnershipState(mineness=0.0, agency_confidence=0.0, attribution="external_override",
                                  mismatch_reason="external override reported", verified_executions=executions)
        if tool_failed:
            return OwnershipState(mineness=0.0, agency_confidence=0.0, attribution="tool_mismatch",
                                  mismatch_reason="tool failure reported", verified_executions=executions)
        return OwnershipState(verified_executions=executions)


def assess_ownership(**kwargs: Any) -> OwnershipState:
    return OwnershipTracker().assess(**kwargs)
