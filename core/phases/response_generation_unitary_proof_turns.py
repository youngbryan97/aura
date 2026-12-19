"""What the response phase does for a proof or evaluation turn: the strict worker arguments, a retry against the answer options, and the repair of an incomplete evaluation.

Lifted whole out of `response_generation_unitary`, which imports them straight back: every
caller and every patch that names them there still finds them. What they
take from that module is imported at CALL time, for the same reason.
"""
from __future__ import annotations

import asyncio
from typing import Any


async def _ask_the_strict_task_again(
    llm: Any, task: str, *, model_tier: Any, origin: Any, purpose: str, request_timeout: float, state: Any, action: str,
) -> Any:
    """The same task put to her model again and nothing said of the answer before it, drawn as any answer is; "" where
    the ask failed. What is wrong with an answer is for her validators to say (core/reasoning), never for her model."""
    from .response_generation_unitary import (
        _RESPONSE_RECOVERABLE_ERRORS,
        _record_response_degradation,
        mlx_strict_answer_contract_enabled,
    )

    strict = mlx_strict_answer_contract_enabled(origin=origin)
    allowed = min(request_timeout, 90.0)
    try:
        return await asyncio.wait_for(
            llm.think(
                task, messages=[{"role": "user", "content": task}], prefer_tier=model_tier, deep_handoff=False,
                allow_cloud_fallback=False, origin=origin, purpose=purpose, is_background=False, foreground_request=True,
                protected_foreground_lane=True, skip_runtime_payload=True, disable_prompt_cache=True,
                clear_prompt_cache=True, max_tokens=96, num_predict=96, timeout=allowed, state=state,
                strict_answer_contract=strict, strict_value_contract=not strict,
            ),
            timeout=allowed + 5.0,
        )
    except _RESPONSE_RECOVERABLE_ERRORS as exc:
        _record_response_degradation(exc, f"UnitaryResponse: {purpose} failed: %s", action=action, severity="warning")
        return ""


async def _repair_an_incomplete_proof_evaluation(
    *,
    contract: Any,
    llm: Any,
    model_tier: Any,
    new_state: Any,
    objective: Any,
    proof_evaluation_turn: Any,
    request_timeout: Any,
    response_text: Any,
    routing_origin: Any,
    self: Any,
) -> Any:
    """Repair a proof evaluation that stopped before it answered.

    Moved out of ``UnitaryResponsePhase.execute`` by tools/extract_seam.py, which
    checks the body against the original token for token before
    writing. It reads 10 name(s) from the turn and hands back
    1.
    """
    from .response_generation_unitary import (
        _RESPONSE_RECOVERABLE_ERRORS,
        _record_response_degradation,
        logger,
    )

    if proof_evaluation_turn and self._proof_evaluation_response_incomplete(
        objective,
        response_text,
    ):
        try:
            repaired = await asyncio.wait_for(
                llm.think(
                    objective,
                    messages=[{"role": "user", "content": objective}],
                    prefer_tier=model_tier,
                    deep_handoff=False,
                    allow_cloud_fallback=False,
                    origin=routing_origin,
                    purpose="proof_evaluation_repair",
                    proof_evaluation_contract=True,
                    is_background=False,
                    foreground_request=True,
                    protected_foreground_lane=True,
                    skip_runtime_payload=True,
                    disable_prompt_cache=True,
                    clear_prompt_cache=True,
                    temperature=0.1,
                    max_tokens=768,
                    num_predict=768,
                    timeout=min(request_timeout, 120.0),
                    state=new_state,
                ),
                timeout=min(request_timeout, 120.0) + 5.0,
            )
            if isinstance(repaired, dict):
                repaired = repaired.get("content") or repaired.get("response") or ""
            repaired_text = str(repaired or "").strip()
            if repaired_text:
                response_text = repaired_text
                new_state.response_modifiers["proof_evaluation_repair"] = {
                    "reason": "incomplete_first_draft",
                    "complete": not self._proof_evaluation_response_incomplete(
                        objective,
                        repaired_text,
                    ),
                }
        except _RESPONSE_RECOVERABLE_ERRORS as proof_repair_exc:
            _record_response_degradation(
                proof_repair_exc,
                "UnitaryResponse: proof evaluation repair retry failed: %s",
                action="returned first proof evaluation draft after completeness repair failed",
                severity="warning",
            )
            logger.debug(
                "UnitaryResponse: proof evaluation repair retry failed: %s",
                proof_repair_exc,
            )
    return response_text


def _set_the_strict_proof_worker_arguments(
    *,
    llm_kwargs: Any,
    proof_evaluation_turn: Any,
    routing_origin: Any,
    strict_proof_answer_request: Any,
    worker_strict_answer_contract: Any,
) -> None:
    """Set the worker arguments a strict proof answer needs.

    Moved out of ``UnitaryResponsePhase.execute`` by tools/extract_seam.py, which
    checks the body against the original token for token before
    writing. It reads 6 name(s) from the turn and hands back
    0.
    """
    if strict_proof_answer_request:
        llm_kwargs.update(
            {
                "purpose": "strict_proof_answer",
                "strict_answer_contract": worker_strict_answer_contract,
                "strict_value_contract": not worker_strict_answer_contract,
                "skip_runtime_payload": True,
                "disable_prompt_cache": True,
                "clear_prompt_cache": True,
                "temperature": 0.0,
                "max_tokens": 96,
                "num_predict": 96,
                "protected_foreground_lane": True,
            }
        )
    elif proof_evaluation_turn:
        llm_kwargs.update(
            {
                "purpose": "proof_evaluation",
                "proof_evaluation_contract": True,
                "skip_runtime_payload": True,
                "disable_prompt_cache": True,
                "clear_prompt_cache": True,
                "temperature": 0.1,
                "max_tokens": 640,
                "num_predict": 640,
                "protected_foreground_lane": True,
            }
        )
    elif routing_origin == "benchmark":
        llm_kwargs.update(
            {
                "purpose": "benchmark_evaluation",
                "benchmark_request": True,
                "proof_evaluation_contract": True,
                "proof_primary_lane_required": True,
                "skip_runtime_payload": True,
                "disable_prompt_cache": True,
                "clear_prompt_cache": True,
                "temperature": 0.1,
                "max_tokens": 2048,
                "num_predict": 2048,
                "protected_foreground_lane": True,
                "foreground_request": True,
                "is_background": False,
                "prefer_tier": "primary",
                "deep_handoff": False,
                "allow_deep_handoff": False,
                "allow_cloud_fallback": False,
            }
        )


