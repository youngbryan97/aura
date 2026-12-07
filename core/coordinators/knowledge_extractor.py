"""core/coordinators/knowledge_extractor.py

Focused knowledge extraction coordinator — extracted from cognitive_coordinator.py.

Handles:
- Learning from user/Aura conversation exchanges
- Storing autonomous insights (dreams, reflections, curiosity)
- A name the person tells her is theirs, read by her encoder and the grammar
- Question extraction from responses

What a person tells her is kept by her continuous learning (core/cognition/what_a_person_tells.py), not here.
"""
from core.runtime.errors import record_degradation
import asyncio
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


class KnowledgeExtractor:
    """Extract and store knowledge from conversations and autonomous cognition."""

    def __init__(self, orch: Any) -> None:
        self.orch = orch

    async def store_autonomous_insight(self, internal_msg: str, response: str) -> None:
        """Store knowledge from autonomous cognition."""
        try:
            kg = getattr(self.orch, "knowledge_graph", None)
            if not kg:
                return

            clean_msg = internal_msg
            for prefix in ("Impulse: ", "Thought: ", "[System] "):
                clean_msg = clean_msg.replace(prefix, "")
            clean_msg = clean_msg.strip()
            if not clean_msg or len(clean_msg) < 15:
                return

            thought_type, source = self._classify_thought(internal_msg)

            if response and len(response) > 20:
                kg.add_knowledge(
                    content=(response or "")[:500],
                    type=thought_type,
                    source=source,
                    confidence=0.7,
                )
                logger.info(
                    "\U0001f4da Autonomous insight stored: [%s] %s",
                    thought_type,
                    (response or "")[:80],
                )
        except (RuntimeError, AttributeError, TypeError) as e:
            record_degradation('knowledge_extractor', e)
            logger.debug("Autonomous insight storage failed: %s", e)

    async def learn_from_exchange(self, user_message: str, aura_response: str) -> None:
        """Extract knowledge from conversation exchanges."""
        try:
            if not user_message or not aura_response:
                return

            # Autonomous messages route to insight storage
            if user_message.startswith("[INTERNAL") or user_message.startswith("[System"):
                await self.store_autonomous_insight(user_message, aura_response)
                return

            if len(user_message) < 10 and len(aura_response) < 20:
                return

            kg = self._ensure_knowledge_graph()
            if not kg:
                return

            # Basic observation
            exchange_summary = f"User asked about: {(user_message or '')[:150]}"
            kg.add_knowledge(
                content=exchange_summary,
                type="observation",
                source="conversation",
                confidence=0.6,
            )

            # What the person told her is kept by her continuous learning (core/cognition/what_a_person_tells.py);
            # her model extracted it here as well until 6 December 2026. A name they tell her is theirs is read by her
            # encoder and the grammar.
            await self._a_name_told(kg, user_message)

            # Question extraction
            self._extract_questions(kg, aura_response)

        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            record_degradation('knowledge_extractor', e)
            logger.debug("Learning from exchange failed: %s", e)

    # ── Private helpers ────────────────────────────────────────────

    @staticmethod
    def _classify_thought(msg: str) -> tuple[str, str]:
        lower = msg.lower()
        if "dream" in lower or "rem" in lower:
            return "dream", "dream_cycle"
        if "reflect" in lower or "wonder" in lower:
            return "reflection", "autonomous_reflection"
        if "curious" in lower or "explore" in lower:
            return "curiosity", "curiosity_engine"
        if "goal" in lower or "execute" in lower:
            return "goal_progress", "autonomous_volition"
        return "reflection", "autonomous_thought"

    def _ensure_knowledge_graph(self) -> Any:
        kg = getattr(self.orch, "knowledge_graph", None)
        if kg:
            return kg
        try:
            from core.container import ServiceContainer

            kg = ServiceContainer.get("knowledge_graph", default=None)
            if kg is not None:
                self.orch.knowledge_graph = kg
            return kg
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('knowledge_extractor', e)
            logger.debug("Knowledge graph unavailable: %s", e)
            return None

    @staticmethod
    async def _a_name_told(kg: Any, user_msg: str) -> None:
        """Remember the person by the name they tell her is theirs. Trigger words did it until 6 December 2026, and
        "I'm tired" remembered a person called "tired"."""
        from core.cognition.what_a_person_tells import the_name_they_tell

        name = await asyncio.to_thread(the_name_they_tell, user_msg)
        if name:
            kg.remember_person(name, {"context": (user_msg or "")[:200], "timestamp": time.time()})

    @staticmethod
    def _extract_questions(kg: Any, aura_resp: str) -> None:
        if "?" not in aura_resp or len(aura_resp) <= 30:
            return
        for sentence in aura_resp.split("?"):
            sentence = sentence.strip()
            if 15 < len(sentence) < 200:
                if any(
                    w in sentence.lower()
                    for w in ["what", "how", "why", "wonder", "curious"]
                ):
                    kg.ask_question(sentence + "?", importance=0.5)
                    break
