"""Message Pipeline Mixin for RobustOrchestrator.
Handles request lifecycle steps, guardrails, and context assembly.
"""

import asyncio
import inspect
import logging
import time
from typing import Any

from core.runtime.errors import record_degradation

logger = logging.getLogger(__name__)
_MESSAGE_PIPELINE_ERRORS = (
    ImportError,
    AttributeError,
    RuntimeError,
    TypeError,
    ValueError,
    Exception,
)


def _record_pipeline_degradation(
    error: BaseException,
    *,
    action: str,
    severity: str = "warning",
) -> None:
    record_degradation("message_pipeline", error, severity=severity, action=action)


def _dispose_awaitable(result: Any) -> None:
    if inspect.iscoroutine(result):
        result.close()
        return
    cancel = getattr(result, "cancel", None)
    if callable(cancel):
        cancel()


class MessagePipelineMixin:
    """Encapsulates the cognitive loop's individual step executions and context creation."""

    async def _generate_fallback(self, message: str) -> str:
        """Fast fallback when agentic loop fails (transparent)."""
        try:
            from core.brain.types import ThinkingMode

            hist_snippet = (
                self.conversation_history[-3:]
                if isinstance(self.conversation_history, list)
                else []
            )
            t = await self.cognitive_engine.think(
                message, {"history": hist_snippet}, ThinkingMode.FAST
            )
            if not t or not hasattr(t, "content") or not t.content:
                # Say what actually happened.
                #
                # LIVE, 2026-08-22: this sentence reached the chat window as a
                # reply to nothing. It is also runtime jargon: it tells the
                # reader that a cycle was degraded and nothing about why. The
                # router records the reason whenever it declines, so the
                # reason is used when there is one.
                from core.brain.llm.deferral_record import explain_empty_generation

                because = explain_empty_generation()
                return (
                    f"I did not answer that one: {because}."
                    if because
                    else "I could not produce an answer for that, and I would rather say so."
                )
            return t.content
        except _MESSAGE_PIPELINE_ERRORS as e:
            _record_pipeline_degradation(
                e,
                action="returned non-speculative fallback after fallback generation failed",
                severity="error",
            )
            logger.warning("Fallback generation also failed: %s", e)
            return "I recorded a cognitive engine error and withheld a speculative answer."

    async def _apply_constitutional_guard(self, response: str) -> str:
        """Run Aura's local constitutional check with a hard five-second timeout."""
        try:
            guarded = await asyncio.wait_for(self._run_guard_inner(response), timeout=5.0)
            return guarded
        except TimeoutError:
            logger.warning("[ConstitutionalGuard] Timed out after 5s — passing raw response.")
            return response
        except (RuntimeError, AttributeError) as e:
            _record_pipeline_degradation(
                e,
                action="returned raw response after constitutional guard errored outside timeout path",
                severity="error",
            )
            logger.warning("[ConstitutionalGuard] Error — passing raw response. Reason: %s", e)
            return response

    async def _run_guard_inner(self, response: str) -> str:
        try:
            from core.security.constitutional_guard import constitutional_guard

            if not constitutional_guard.check_output(response):
                return "My safety filters blocked the formulated response. How else can I help?"
        except _MESSAGE_PIPELINE_ERRORS as exc:
            _record_pipeline_degradation(
                exc,
                action="failed closed on constitutional guard evaluation error",
                severity="error",
            )
            logger.error("Constitutional guard evaluation failed, failing closed: %s", exc)
            return (
                "My safety filters encountered an error and blocked the response as a precaution."
            )

        return response

    def _get_cleaned_history_context(self, limit: int = 12) -> dict[str, Any]:
        """Filter out internal noise for LLM context while preserving tool results.

        Peak Quality: Truncates tool results more aggressively and filters more internal noise.
        """
        if not hasattr(self, "conversation_history") or not isinstance(
            self.conversation_history, list
        ):
            return {"history": []}

        cleaned = []
        # Use a sliding window for history to prevent extreme token bloat
        for msg in self.conversation_history[-limit:]:
            content = msg.get("content", "")
            role = msg.get("role", "unknown")

            # Skip high-frequency internal signals or thought traces
            if not content or content.startswith(
                ("AUTONOMOUS GOAL: ", "[INTERNAL", "[System", "Impulse: ", "Thought:", "Observation: ")
            ):
                continue

            # Truncate function results aggressively but keep start/end
            if role == "function":
                if len(content) > 300:
                    content = f"[TOOL RESULT]: {content[:150]} ... [TRUNCATED] ... {content[-100:]}"

            cleaned.append({"role": role, "content": content})

        return {"history": cleaned}

    def _init_cognitive_trace(self, message: str, origin: str):
        from core.meta.cognitive_trace import CognitiveTrace

        trace = CognitiveTrace(trace_id=f"{origin}_{int(time.time())}")
        trace.record_step("start", {"message": message, "origin": origin})
        return trace

    async def _check_social_reflexes(self, message: str) -> str | None:
        """No scripted reflexes. Every reply is generated.

        This held about forty lines of regex-matched canned answers —
        greetings, "how are you", "who are you", and a denial branch for
        "assistant"/"chatbot"/"ai model" — disabled behind an unconditional
        `return None` and kept below it. Scripted replies to those questions
        are the thing this project does not do: the answer to who she is has
        to come from her, or it is the author's answer wearing her name.

        Deleted rather than left commented out, so it cannot come back by
        having one line removed.
        """
        return None

    async def _get_environmental_context(self) -> dict[str, Any]:
        """Get rich environment data from EnvironmentAwareness module."""
        import datetime

        try:
            from core.environment.environment_awareness import get_environment

            env = get_environment()
            # Refresh context (device/location are cached internally)
            ctx = await env.get_full_context()

            # Ensure time/date are present for prompt compatibility
            ctx["time"] = datetime.datetime.now().strftime("%I:%M %p")
            ctx["date"] = datetime.datetime.now().strftime("%Y-%m-%d")

            return ctx
        except _MESSAGE_PIPELINE_ERRORS as e:
            _record_pipeline_degradation(
                e,
                action="returned empty environmental context after environment lookup failed",
            )
            logger.error("Environment Context Error: %s", e)
            return {}

    def _get_world_context(self) -> str:
        try:
            from core.world_model.belief_graph import get_belief_graph

            bg = get_belief_graph()
            graph = getattr(bg, "graph", None)
            if inspect.isawaitable(graph):
                _dispose_awaitable(graph)
                return ""
            self_node = bg.graph.nodes.get(bg.self_node_id, {})
            if inspect.isawaitable(self_node):
                _dispose_awaitable(self_node)
                return ""
            attrs = self_node.get("attributes", {})
            return f"MOOD: {attrs.get('emotional_valence')}, ENERGY: {attrs.get('energy_level')}"
        except _MESSAGE_PIPELINE_ERRORS as e:
            _record_pipeline_degradation(
                e,
                action="returned empty world context after belief graph lookup failed",
            )
            logger.warning("World context retrieval failed: %s", e)
            return ""

    async def _record_reliability(self, tool: str, success: bool, error: str | None = None):
        try:
            from core.resilience.reliability_tracker import reliability_tracker

            reliability_tracker.record_attempt(tool, success, error)
        except _MESSAGE_PIPELINE_ERRORS as e:
            _record_pipeline_degradation(
                e,
                action="continued response flow after reliability tracker write failed",
            )
            logger.debug("Reliability record failed: %s", e)

    def _record_action_in_history(self, tool_name: str, result: Any):
        # Use more descriptive internal markers to prompt narration
        if not hasattr(self, "conversation_history") or not isinstance(
            self.conversation_history, list
        ):
            return
        self.conversation_history.append(
            {"role": "internal", "content": f"[SKILL OUTPUT: {tool_name}]\n{str(result)}"}
        )

    #: Result keys that hold a PERCEPTION — something looked at, not a value
    #: computed. These are evidence and must be framed as such.

    def _inject_shortcut_results(self, message: str, result: dict) -> str:
        """Attach a skill's result to the turn, framed for what it IS.

        Measured live 2026-08-04, twice. `summary` falls back to
        `result.get("result", result)` — and computer_use returns
        `{"ok": True, "text": <raw accessibility dump>}` with NO summary
        key. So the fallback stringified the whole dict, the raw screen
        contents landed in the prompt as a "[DIRECT RESULT]" to synthesize,
        and the model did the only sensible thing with a wall of unlabelled
        text: it reproduced it.

        The first fix went to desktop_task's summary, which is the OTHER
        skill. It was verified with AST checks that the wiring existed
        rather than by exercising this function, so it passed while the
        live turn still dumped. This is the chokepoint both callers use and
        every skill flows through, so it is where the framing belongs.

        A perception is rendered as an Observation — labelled evidence,
        attributed, paired with the request — so she answers the question
        instead of continuing a buffer. Everything else keeps its summary.
        """
        try:
            from core.perception.observation_evidence import frame_tool_result

            framed = frame_tool_result(result, str(message or ""))
            if framed:
                return f"{message}\n\n{framed}"
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            record_degradation(
                "message_pipeline",
                exc,
                severity="warning",
                action=(
                    "attached a raw perception without its evidence frame; "
                    "the reply may echo the capture"
                ),
            )

        # A non-perception result. Never stringify the whole dict: an
        # unlabelled blob is what the model reproduces.
        summary = result.get("summary") or result.get("result") if isinstance(result, dict) else None
        if not isinstance(summary, str) or not summary.strip():
            summary = str(summary if summary is not None else result)
        return (
            f"{message}\n\n[DIRECT RESULT]: {str(summary)[:800]}\n\n"
            "Synthesize this result for the user."
        )
