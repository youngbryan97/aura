from __future__ import annotations

from core.runtime.expectation_feedback import (
    expectation_feedback_fingerprint,
    format_expectation_repair_guidance,
    recent_expectation_repair_signals,
)
from core.runtime.receipts import (
    ToolExecutionReceipt,
    get_receipt_store,
    reset_receipt_store,
)


def _failed_expectation_receipt(
    *,
    receipt_id: str,
    objective: str,
    created_at: float | None = None,
) -> ToolExecutionReceipt:
    kwargs = {"created_at": created_at} if created_at is not None else {}
    return ToolExecutionReceipt(
        receipt_id=receipt_id,
        cause=objective,
        tool="web_search",
        status="success_unverified",
        verification_evidence={
            "expectation_verdict": {
                "passed": False,
                "status": "success_unverified",
                "missing_criteria": [],
                "missing_evidence": ["sources"],
                "next_step": "rerun_web_research_with_sources",
            }
        },
        metadata={
            "source": "capability_engine.action_expectation",
            "expectation_objective": objective,
            "expectation_next_step": "rerun_web_research_with_sources",
            "passed": False,
        },
        **kwargs,
    )


def test_expectation_feedback_selects_only_recent_goal_relevant_failures(tmp_path):
    reset_receipt_store()
    store = get_receipt_store(tmp_path / "receipts")
    try:
        store.emit(
            _failed_expectation_receipt(
                receipt_id="expect-relevant",
                objective="source-backed web research for Europa ocean chemistry",
                created_at=1_000.0,
            )
        )
        store.emit(
            _failed_expectation_receipt(
                receipt_id="expect-unrelated",
                objective="source-backed web research for quarterly payroll policy",
                created_at=1_000.0,
            )
        )
        store.emit(
            _failed_expectation_receipt(
                receipt_id="expect-stale",
                objective="source-backed web research for Europa ocean chemistry",
                created_at=100.0,
            )
        )

        signals = recent_expectation_repair_signals(
            "find Europa ocean chemistry",
            available_tools=["web_search"],
            receipt_store=store,
            now=1_100.0,
            max_age_s=200.0,
        )

        assert [signal.receipt_id for signal in signals] == ["expect-relevant"]
        assert signals[0].missing_evidence == ("sources",)
        guidance = format_expectation_repair_guidance(signals)
        assert "rerun_web_research_with_sources" in guidance
        assert "quarterly payroll" not in guidance
        assert expectation_feedback_fingerprint(signals) != "none"
    finally:
        reset_receipt_store()
