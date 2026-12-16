"""Route exact reasoning and checked candidates before drafting a reply."""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from core.runtime.errors import FallbackClassification, record_degradation

logger = logging.getLogger("Brain.ReasoningStrategies")

_NEURAL_QUERY_PREVIEW_CHARS = 420


def _neural_query_preview(query: str, *, limit: int = _NEURAL_QUERY_PREVIEW_CHARS) -> str:
    """Bound the visible neural-card preview without hiding that it is a preview."""
    text = str(query or "").strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}… [preview; full query chars={len(text)}]"

_REASONING_TIMEOUT_S = 120.0
_REASONING_FAILURE_MESSAGE = (
    "I could not produce a reliable answer because the reasoning backend failed before "
    "returning usable text."
)
_REASONING_RECOVERABLE_ERRORS = (
    OSError,
    ConnectionError,
    TimeoutError,
    asyncio.TimeoutError,
    RuntimeError,
    AttributeError,
    TypeError,
    ValueError,
)


def _record_reasoning_degradation(
    exc: BaseException,
    *,
    action: str,
    severity: str = "warning",
    extra: dict[str, Any] | None = None,
) -> None:
    record_degradation(
        "reasoning_strategies",
        exc,
        severity=severity,
        action=action,
        classification=FallbackClassification.SAFE_FALLBACK,
        receipt_required=True,
        extra=extra,
    )


class StrategyType(Enum):
    DIRECT = auto()       # Pass-through (default)
    DEBATE = auto()       # Multi-perspective reasoning
    DECOMPOSE = auto()    # Task decomposition
    CONSISTENCY = auto()  # Verifier-backed comparison
    CHAIN_OF_THOUGHT = auto()  # Explicit step-by-step


@dataclass
class StrategyResult:
    """Output from a reasoning strategy."""

    content: str
    strategy_used: StrategyType
    confidence: float = 0.5
    reasoning_steps: list[str] = field(default_factory=list)
    sub_tasks: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class ReasoningStrategies:
    """Run native reasoning and use generation to express remaining answers."""

    # Patterns that suggest multi-perspective reasoning would help.
    # Intentionally narrow — casual "better/worse/recommend" don't warrant a full debate loop.
    _DEBATE_SIGNALS = re.compile(
        r'\b(pros and cons|compare.*versus|vs\.|trade-?off|ethical dilemma|moral|'
        r'weigh the|devil.s advocate|argue (for|against))\b',
        re.IGNORECASE
    )
    # Patterns that suggest task decomposition
    _DECOMPOSE_SIGNALS = re.compile(
        r'\b(how (do|can|should) (i|we)|step.?by.?step|plan|build|create|implement|'
        r'design|write a|develop|set up|configure|install|deploy|migrate)\b',
        re.IGNORECASE
    )
    # Patterns that suggest factual precision matters
    _FACTUAL_SIGNALS = re.compile(
        r'\b(what is|who is|when did|where is|how many|how much|define|'
        r'explain|calculate|what year|capital of|population)\b',
        re.IGNORECASE
    )
    _INSTRUCTIONAL_MARKERS = (
        "## intrinsic identity anchor",
        "[sovereign core protocol]",
        "communication axioms:",
        "epistemic honesty (critical):",
        "conversational depth (critical):",
        "hard rules:",
        "respond naturally as aura:",
        "generate response (aura's voice",
    )

    def __init__(self, generate_fn):
        """
        Args:
            generate_fn: An async callable(prompt: str, **kwargs) -> str
                         that performs raw LLM generation.
        """
        self._generate = generate_fn
        self._strategy_stats: dict[str, dict[str, Any]] = {
            s.name: {"used": 0, "avg_confidence": 0.0} for s in list(StrategyType)
        }

    @staticmethod
    def _normalize_generated_text(value: Any) -> str:
        if value is None or isinstance(value, Exception):
            return ""
        if hasattr(value, "content") and not isinstance(value, str):
            value = getattr(value, "content", "")
        return str(value or "").strip()

    @staticmethod
    def _timeout_from_kwargs(kwargs: dict[str, Any]) -> float:
        configured = kwargs.get("reasoning_timeout_s")
        if configured is None:
            try:
                from core.config import config

                configured = config.llm_request_timeout_s
            except _REASONING_RECOVERABLE_ERRORS:
                configured = _REASONING_TIMEOUT_S
        try:
            return max(1.0, min(300.0, float(configured)))
        except (TypeError, ValueError):
            return _REASONING_TIMEOUT_S

    async def _generate_text(self, prompt: str, **kwargs) -> str:
        call_kwargs = {k: v for k, v in kwargs.items() if k != "reasoning_timeout_s"}
        timeout_s = self._timeout_from_kwargs(kwargs)
        try:
            generated = self._generate(prompt, **call_kwargs)
            return self._normalize_generated_text(
                await asyncio.wait_for(generated, timeout=timeout_s)
            )
        except _REASONING_RECOVERABLE_ERRORS as exc:
            _record_reasoning_degradation(
                exc,
                action="returned empty generation result so the strategy can use a bounded fallback",
                severity="warning",
                extra={"prompt_preview": prompt[:160], "timeout_s": timeout_s},
            )
            return ""

    @staticmethod
    def _degraded_result(
        query: str,
        strategy: StrategyType,
        *,
        reason: str,
    ) -> StrategyResult:
        return StrategyResult(
            content=_REASONING_FAILURE_MESSAGE,
            strategy_used=strategy,
            confidence=0.0,
            reasoning_steps=[reason],
            metadata={
                "degraded": True,
                "failure_reason": reason,
                "query_preview": query[:160],
            },
        )

    def _track_stats(self, result: StrategyResult) -> None:
        stats = self._strategy_stats[result.strategy_used.name]
        stats["used"] += 1
        n = stats["used"]
        stats["avg_confidence"] = (
            stats["avg_confidence"] + (result.confidence - stats["avg_confidence"]) / n
        )

    @classmethod
    def _looks_like_instructional_prompt(cls, query_lower: str) -> bool:
        if not query_lower:
            return False

        prefix_matches = (
            query_lower.startswith("## intrinsic identity anchor")
            or query_lower.startswith("[sovereign core protocol]")
            or query_lower.startswith("hard rules:")
            or query_lower.startswith("you are **aura luna**")
            or query_lower.startswith("you are aura luna")
        )
        # Marker scan only applies to prompts that actually look like an
        # assembled system scaffold (long + multi-section).  Short casual
        # chat turns like "I'm just confused what you were trying to convey"
        # were previously getting flagged as instructional whenever two of
        # the generic markers ("hard rules:", "conversational depth:") leaked
        # into a retrieved memory snippet, which routed user chat to DIRECT
        # and stripped the conversational reasoning path.
        marker_hits = 0
        if len(query_lower) >= 400 and query_lower.count("\n") >= 3:
            marker_hits = sum(1 for marker in cls._INSTRUCTIONAL_MARKERS if marker in query_lower)
        return prefix_matches or marker_hits >= 2

    def classify(self, query: str) -> StrategyType:
        """Determine the best reasoning strategy for a given query.
        
        Returns the recommended StrategyType. The caller can override this.
        """
        query_lower = query.strip().lower()

        # Defensive hardening: callers sometimes accidentally pass system /
        # identity prompts through the strategy layer. Treat those as direct
        # generation so we do not debate Aura's own instruction scaffold.
        if self._looks_like_instructional_prompt(query_lower):
            logger.info("Strategy: Instructional/system prompt detected. Routing to DIRECT.")
            return StrategyType.DIRECT
        
        # Short queries or greetings → direct
        if len(query_lower) < 15 or query_lower in ("hi", "hello", "hey", "thanks", "ok", "bye"):
            return StrategyType.DIRECT
        
        # 2. Heuristic: Casual "think" check (Increased threshold to 60)
        lower_input = query.lower()
        if "think" in lower_input and len(query) < 60:
            # Check for deliberate keywords that might justify DEBATE even if short
            # (e.g., "Think about ethics")
            deliberate_triggers = ["ethic", "moral", "philosophy", "logic", "reason"]
            if not any(t in lower_input for t in deliberate_triggers):
                logger.info("Strategy: Short 'think' query. Routing to DIRECT.")
                return StrategyType.DIRECT
        
        # Check for debate-worthy queries
        if self._DEBATE_SIGNALS.search(query):
            return StrategyType.DEBATE
        
        # Check for multi-step tasks
        if self._DECOMPOSE_SIGNALS.search(query):
            return StrategyType.DECOMPOSE
        
        # Check for factual questions where consistency matters
        if self._FACTUAL_SIGNALS.search(query):
            return StrategyType.CONSISTENCY
        
        # Default: DIRECT for anything that doesn't match specific high-effort patterns.
        # Removed the 100-character threshold for CHAIN_OF_THOUGHT.
        # We now trust the pattern matchers or explicit overrides.
        
        return StrategyType.DIRECT

    # Task types where the verifier-backed amplifier earns its extra samples.
    _V2_TASK_TYPES = frozenset({"code", "math", "repo_audit", "architecture"})

    def _v2_enabled(self) -> bool:
        import os

        return str(os.getenv("AURA_REASONING_AMPLIFIER_V2", "1")).strip().lower() not in {"0", "false", "off", "no"}

    def _should_discover(self, query: str) -> bool:
        """Check whether the native prover has a complete proposition to read."""
        from core.reasoning.integer_divisibility import integer_divisibility_question

        return integer_divisibility_question(query) is not None

    async def _try_discovery(self, query: str, **kwargs) -> StrategyResult | None:
        """Route a conjecture question to the Frontier Discovery Engine for an exact verdict."""
        if kwargs.get("bypass_amplifier") or kwargs.get("bypass_critique") or not self._should_discover(query):
            return None
        try:
            from core.discovery.frontier_discovery_engine import get_frontier_discovery_engine

            def assess() -> dict[str, Any]:
                return get_frontier_discovery_engine().assess_claim(query)

            assessment = await asyncio.to_thread(assess)
        except _REASONING_RECOVERABLE_ERRORS as exc:
            _record_reasoning_degradation(
                exc,
                action="fell back from frontier discovery to legacy reasoning",
                severity="warning",
                extra={"query_preview": query[:160]},
            )
            return None
        verdict = assessment.get("verdict", {}) or {}
        rendered = str(assessment.get("rendered", "") or "")
        status = str(verdict.get("status", ""))
        if not rendered:
            return None
        # PROVEN/REFUTED are exact verdicts (high confidence); SUPPORTED is hedged;
        # CONJECTURE is deliberately low — the engine is refusing to assert.
        confidence = {
            "proven": 0.98,
            "refuted": 0.98,
            "supported": float(verdict.get("confidence", 0.7) or 0.7),
            "conjecture": 0.25,
        }.get(status, 0.3)
        logger.info(
            "[FrontierDiscovery-live] status=%s committed=%s form=%s",
            status, verdict.get("committed"), verdict.get("formal_form"),
        )
        return StrategyResult(
            content=rendered,
            strategy_used=StrategyType.DIRECT,
            confidence=confidence,
            reasoning_steps=[
                f"Frontier discovery: {status or 'unknown'} via exact falsification "
                f"({verdict.get('formal_form') or 'no exact form'})."
            ],
            metadata={
                "frontier_discovery": True,
                "epistemic_status": status,
                "verdict": verdict,
            },
        )

    def _should_amplify_v2(self, query: str, kwargs: dict[str, Any]) -> str | None:
        """Return the task_type to amplify, or None to use legacy strategies."""
        if not self._v2_enabled() or kwargs.get("bypass_amplifier") or kwargs.get("bypass_critique"):
            return None
        checks = kwargs.get("verification_context", {}).get("function_examples") if isinstance(kwargs.get("verification_context"), dict) else None
        if kwargs.get("purpose") == "coding" and isinstance(checks, list) and checks:
            return "code"
        q = str(query or "")
        if len(q) < 6 or self._looks_like_instructional_prompt(q.lower()):
            return None
        try:
            # The canonical gate excludes imperative actions/tool commands ("open 3
            # tabs") and only admits verifiable reasoning questions.
            from core.brain.reasoning_amplifier_v2 import is_amplifiable

            return is_amplifiable(q)
        # not a failure: the amplifier could not judge it, and None is this function's
        # word for no verdict.
        except _REASONING_RECOVERABLE_ERRORS:
            return None

    async def _try_amplify_v2(self, query: str, **kwargs) -> StrategyResult | None:
        task_type = self._should_amplify_v2(query, kwargs)
        if task_type is None:
            return None
        try:
            from core.brain.reasoning_amplifier_v2 import (
                AmplificationRequest,
                ReasoningAmplifierV2,
            )

            async def _gen(prompt: str, temperature: float) -> str:
                routed = {k: v for k, v in kwargs.items() if k not in ("verification_context", "temperature")}
                return await self._generate_text(prompt, temperature=temperature, **routed)

            amplifier = ReasoningAmplifierV2(_gen)
            context = kwargs.get("context", [])
            evidence = [str(c) for c in context] if isinstance(context, list) else []
            risk = "high" if kwargs.get("high_stakes") else "normal"
            time_budget = min(45.0, max(8.0, self._timeout_from_kwargs(kwargs) * 1.5))
            verification_context = kwargs.get("verification_context")
            checked_context = {"evidence": evidence[:6]}
            if isinstance(verification_context, dict) and "function_examples" in verification_context:
                checked_context["function_examples"] = verification_context["function_examples"]
                checked_context["skip_cache"] = True
            request = AmplificationRequest(
                objective=query,
                task_type=task_type,
                risk_level=risk,
                time_budget_s=time_budget,
                required_evidence=evidence[:6],
                context=checked_context,
            )
            result = await amplifier.amplify(request)
        except _REASONING_RECOVERABLE_ERRORS as exc:
            _record_reasoning_degradation(
                exc,
                action="fell back from reasoning amplifier v2 to legacy strategies",
                severity="warning",
                extra={"query_preview": query[:160]},
            )
            return None
        if not result.answer:
            return None
        logger.info(
            "[AmplifyV2-live] task=%s mode=%s verified=%s conf=%.2f",
            task_type, result.receipt.mode, result.verified, result.confidence,
        )
        return StrategyResult(
            content=result.answer,
            strategy_used=StrategyType.CONSISTENCY,
            confidence=result.confidence,
            reasoning_steps=[
                f"Amplifier v2 ({result.receipt.mode}): {result.receipt.num_candidates} candidates, "
                f"verifiers {result.receipt.verifiers_run or ['—']}, "
                f"{'verified' if result.verified else 'unverified'}.",
            ]
            + ([f"Known issues: {'; '.join(result.receipt.known_failures[:2])}"] if result.receipt.known_failures else []),
            metadata={
                "amplifier_v2": True,
                "verified": result.verified,
                "calibrated": result.calibrated,
                "reasoning_receipt": result.receipt.to_dict(),
            },
        )

    async def execute(self, query: str, strategy: StrategyType | None = None, **kwargs) -> StrategyResult:
        """Try native and independently checked reasoning before drafting."""
        # Tool-augmented fast-path — if the question reduces to an EXACT computation
        # (arithmetic, an equation, a logical entailment), answer it from the prover/CAS
        # instead of a sampled token sequence. This is the biggest raw-correctness lever:
        # don't guess at what can be computed.
        try:
            from core.brain.tool_augmented_reasoning import tool_augmented_answer

            tool = tool_augmented_answer(query)
            if tool is not None and tool.ok:
                return StrategyResult(
                    content=tool.answer,
                    strategy_used=StrategyType.DIRECT,
                    confidence=0.99,
                    reasoning_steps=[f"Solved exactly via {tool.method}: {tool.expression} → {tool.answer}"],
                    metadata={"tool_augmented": True, "method": tool.method},
                )
        except _REASONING_RECOVERABLE_ERRORS as exc:
            _record_reasoning_degradation(
                exc,
                action="continued reasoning without exact tool-augmented fast path",
                extra={"stage": "tool_augmented_fastpath"},
            )

        if strategy is None:
            strategy = self.classify(query)

        logger.info(
            "Reasoning strategy: %s for query preview (%d chars): %s",
            strategy.name,
            len(query),
            _neural_query_preview(query),
            extra={
                "neural_full_message": (
                    f"Reasoning strategy: {strategy.name}\n"
                    f"Full query chars: {len(query)}\n\n{query}"
                ),
                "query_chars": len(query),
                "query_preview": _neural_query_preview(query),
            },
        )

        # Frontier Discovery — conjecture / number-theory questions ("is n^5 - n
        # divisible by 30?", "for all n …") are answered by EXACT falsification with an
        # epistemic-status label (proven / refuted / supported / conjecture), never a
        # sampled guess. Sits ahead of the amplifier so a checkable claim is proved or
        # refuted rather than argued. Falls through on any miss.
        discovery = await self._try_discovery(query, **kwargs)
        if discovery is not None:
            self._track_stats(discovery)
            return discovery

        # Reasoning Amplifier v2 — the canonical hard-task path. For verifiable hard
        # tasks (code / math / repo-audit / architecture / logical checks) route through
        # the full normalize→verify→search→calibrate→receipt pipeline rather than a
        # single sampled answer. Bounded + cancellable; falls through to legacy
        # strategies on any failure so behaviour never regresses.
        amplified = await self._try_amplify_v2(query, **kwargs)
        if amplified is not None:
            self._track_stats(amplified)
            return amplified

        try:
            if strategy is StrategyType.DIRECT:
                result = await self._direct(query, **kwargs)
                if not result.metadata.get("degraded") and not kwargs.get("bypass_critique"):
                    result.content = await self._self_critique(query, result.content, **kwargs)
            else:
                result = await self._unmeasured_draft(query, strategy, **kwargs)
            self._track_stats(result)
            return result
        except _REASONING_RECOVERABLE_ERRORS as e:
            _record_reasoning_degradation(
                e,
                action="fell back to direct reasoning after selected strategy failed",
                severity="degraded",
                extra={"strategy": strategy.name, "query_preview": query[:160]},
            )
            logger.error("Strategy %s failed: %s. Falling back to DIRECT.", strategy.name, e)
            try:
                result = await self._direct(query, **kwargs)
            except _REASONING_RECOVERABLE_ERRORS as direct_exc:
                _record_reasoning_degradation(
                    direct_exc,
                    action="returned honest degraded result because direct generation also failed",
                    severity="degraded",
                    extra={"strategy": strategy.name, "query_preview": query[:160]},
                )
                result = self._degraded_result(
                    query,
                    strategy,
                    reason="Selected strategy and direct generation both failed.",
                )
            self._track_stats(result)
            return result

    # ── Strategy Implementations ──────────────────────────────────────

    @classmethod
    def _is_logical_check(cls, query: str) -> bool:
        """Helper to identify logical, mathematical, physical, or trick question patterns."""
        lower_query = query.lower()
        if "<answer>" in lower_query:
            return True
        if any(marker in lower_query for marker in ("print(", "def ", "lambda", "class ")):
            return True
        return bool(
            re.search(
                r"\b(?:weigh|balance|coin|train|smoke|typist|page|speed|light|travel|"
                r"math|logic|puzzle|riddle|haystack|snail|match|candle|pill|bat|ball|"
                r"clock|sheep|knave|knight|socks|die|pattern|letter|python|code|finally|"
                r"schedule|duration|hours|knapsack|capacity|sensor|river|wolf|goat|"
                r"cabbage|boat|routing|graph)\b",
                lower_query,
            )
        )

    async def _self_critique(self, query: str, response: str, **kwargs) -> str:
        """Seek a fresh candidate after an independent check finds a contradiction."""
        if not self._is_logical_check(query):
            return response
        from core.brain.reasoning_task_kinds import classify_task_type
        from core.brain.verifiers.registry import get_verifier_registry

        kind = classify_task_type(query)
        registry = get_verifier_registry()
        if all(getattr(v, "name", "") == "logic" for v in registry.select(kind)):
            return response

        context = {"objective": query, "question": query, "read_only_evaluation": True}
        incumbent = await registry.verify(response, task_type=kind, context=context)
        if incumbent.outcome != "contradicted":
            return response

        from core.brain.reasoning_revision_gate import RevisionVerdict, decide_revision
        from core.brain.verifiers.base import verifies_answer

        retry_kwargs = {
            **kwargs,
            "bypass_critique": True,
            "clean_user_surface_contract": False,
            "user_surface_validation_prompt": "",
            "internal_reasoning_stage": "critique",
            "prefer_tier": "primary",
            "deep_handoff": False,
            "allow_cloud_fallback": False,
            "allow_tools": False,
            "reasoning_timeout_s": 90.0,
        }
        candidate = await self._generate_text(query, **retry_kwargs)
        challenger = self._deliverable_critique_text(response, candidate)
        if not challenger or challenger.strip() == response.strip():
            return response
        proposed = await registry.verify(challenger, task_type=kind, context=context)
        if not verifies_answer(proposed):
            return response
        decision = decide_revision(incumbent, proposed)
        if decision.verdict is RevisionVerdict.ACCEPT_CHALLENGER:
            return challenger
        logger.info("a critique's correction was not taken: %s", decision.reason)
        return response

    @staticmethod
    def _deliverable_critique_text(original: str, critique: str) -> str:
        """Critic scaffolding must never reach the user.

        Seen live (July 8 soak, turn 8): the critic 'confirmed' by echoing the
        draft behind its own label, and the raw echo — "Proposed Answer:That's
        amazing..." — was delivered verbatim. Two leak shapes are handled:
          * label echo — a "Proposed Answer:" label near the top followed by
            (a prefix of) the original draft → deliver the original;
          * correction narration — per the critic contract, corrections carry
            the final text inside <answer> tags; deliver the tag body, not the
            step-by-step critique (unless the ORIGINAL was tag-formatted, in
            which case the caller owns extraction and gets the full result).
        """
        cleaned = critique.strip()
        label = re.search(r"proposed answer\s*:\s*", cleaned[:200], flags=re.IGNORECASE)
        if label:
            body = cleaned[label.end():].strip()
            original_head = original.strip()[:80]
            if body and original_head and (
                body.startswith(original_head) or original.strip().startswith(body[:80])
            ):
                return original
            if body:
                cleaned = body
        if "<answer>" not in original.lower():
            tagged = re.search(r"<answer>(.*?)</answer>", cleaned, flags=re.IGNORECASE | re.DOTALL)
            if tagged and tagged.group(1).strip():
                return tagged.group(1).strip()
        return cleaned

    async def _direct(self, query: str, **kwargs) -> StrategyResult:
        """Simple pass-through generation."""
        response = await self._generate_text(query, **kwargs)
        if not response:
            return self._degraded_result(
                query,
                StrategyType.DIRECT,
                reason="Direct generation returned no usable text.",
            )
        return StrategyResult(
            content=response,
            strategy_used=StrategyType.DIRECT,
            confidence=0.7,
            reasoning_steps=["Direct generation (no enhancement)"]
        )

    async def _unmeasured_draft(
        self, query: str, strategy: StrategyType, **kwargs: Any,
    ) -> StrategyResult:
        """Carry structurally identified requests beside a provisional reply."""
        kwargs.pop("samples", None)
        kwargs.pop("max_samples", None)
        kwargs["allow_tools"] = False
        result = await self._direct(query, **kwargs)
        result.confidence = 0.0
        result.metadata.update(verification_status="unmeasured", requested_strategy=strategy.name)
        if strategy is StrategyType.DECOMPOSE:
            result.sub_tasks = await asyncio.to_thread(self._explicit_request_parts, query)
        return result

    @staticmethod
    def _explicit_request_parts(query: str) -> list[str]:
        from core.cognition.operation_requests import operation_clauses
        from core.language.what_she_is_asked_to_do import the_questions_put_to_her

        operations = operation_clauses(query)
        if operations is not None and not operations.denied and len(operations.parts) > 1:
            return list(operations.parts)
        questions = the_questions_put_to_her(query, separate_clauses=True)
        return questions if questions and len(questions) > 1 else []

    # ── Post-Processing Utilities ─────────────────────────────────────

    async def compress_context(self, history: str, max_tokens: int = 2000, **kwargs) -> str:
        """Compress a long conversation history while preserving key facts."""
        prompt = (
            f"Summarize this conversation history into a concise factual summary. "
            f"Preserve: key decisions, user preferences, unresolved questions, "
            f"and any commitments made. Remove: small talk, greetings, repeated information.\n\n"
            f"History:\n{history}\n\n"
            f"Concise Summary:"
        )
        summary = await self._generate_text(prompt, **kwargs)
        if summary:
            return summary
        fallback_chars = max(500, max_tokens * 4)
        return history.strip()[-fallback_chars:]

    async def propose_recovery(self, error: str, context: str, **kwargs) -> dict[str, Any]:
        """Propose a recovery strategy for an error."""
        prompt = (
            f"An error occurred in the system:\n\n"
            f"Error: {error}\n"
            f"Context: {context}\n\n"
            f"Propose a recovery strategy. Include:\n"
            f"1. Root cause analysis (1-2 sentences)\n"
            f"2. Immediate fix\n"
            f"3. Prevention strategy"
        )
        
        response = await self._generate_text(prompt, **kwargs)
        if not response:
            response = (
                "The recovery planner could not generate a strategy. Preserve the failing "
                "state, capture logs, retry the smallest bounded operation, and escalate if "
                "the same error repeats."
            )
        lowered = response.lower()
        return {
            "strategy": response,
            "error": error,
            "auto_recoverable": "restart" not in lowered and "manual" not in lowered
        }

    def get_stats(self) -> dict[str, Any]:
        """Return usage statistics for all strategies."""
        return {
            name: {
                "times_used": stats["used"],
                "avg_confidence": round(float(stats["avg_confidence"]), 3)
            }
            for name, stats in self._strategy_stats.items()
        }
