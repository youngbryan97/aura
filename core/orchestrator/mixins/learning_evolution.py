"""Learning & Evolution Mixin for RobustOrchestrator.
Extracts knowledge extraction, self-update, meta-evolution, and self-modification logic.
"""

import asyncio
import logging
import time

from core.container import ServiceContainer
from core.runtime.errors import record_degradation

logger = logging.getLogger(__name__)


def _record_learning_degradation(
    error: BaseException,
    *,
    action: str,
    severity: str = "warning",
) -> None:
    record_degradation("learning_evolution", error, severity=severity, action=action)


def _require_successful_meta_evolution(result):
    """Reject result-level failures before a rooted flow records success."""
    if not isinstance(result, dict) or result.get("ok") is not True:
        detail = result.get("error") if isinstance(result, dict) else repr(result)
        raise RuntimeError(f"meta-evolution returned an unsuccessful result: {detail}")
    return result


class LearningEvolutionMixin:
    """Handles learning from exchanges, self-update, meta-evolution, and sovereign self-modification."""

    def add_correction_shard(self, hint: str):
        logger.warning("[META] Injecting Correction Shard: %s", hint)
        self._correction_shards.append(
            {
                "content": hint,
                "timestamp": time.time(),
                "applied": False,
            }
        )
        # Evict oldest applied shards first, then oldest unapplied
        if len(self._correction_shards) > self._MAX_CORRECTION_SHARDS:
            applied = [s for s in self._correction_shards if s["applied"]]
            if applied:
                self._correction_shards.remove(applied[0])
            else:
                self._correction_shards.pop(0)

    async def _learn_from_exchange(self, user_message: str, aura_response: str):
        """Extract knowledge from conversation exchanges and store in knowledge graph.
        Runs as a background task after each exchange.
        """
        try:
            # Skip if empty
            if not user_message or not aura_response:
                return

            # Route internal/system messages through autonomous learning
            is_autonomous = user_message.startswith(("[INTERNAL", "[System", "INTERNAL_IMPULSE"))
            if is_autonomous:
                await self._store_autonomous_insight(user_message, aura_response)
                return
            if len(user_message) < 10 and len(aura_response) < 20:
                return  # Skip trivial exchanges like "hey" / "yo"

            kg = getattr(self, "knowledge_graph", None)
            if not kg:
                # The module's own ServiceContainer: an import of it here made the name local to the whole function,
                # and every exchange with a knowledge graph already held raised UnboundLocalError further down (LIVE
                # 6 December 2026, from 15:57): nothing of the exchange went on to her long-term memory.
                kg = ServiceContainer.get("knowledge_graph", default=None)
                if kg is not None:
                    self.knowledge_graph = kg
                else:
                    logger.debug("Knowledge graph unavailable for exchange learning")
                    return

            # 1. Store the exchange itself as an observation
            exchange_summary = f"User asked about: {(user_message or '')[:150]}"
            kg.add_knowledge(
                content=exchange_summary, type="observation", source="conversation", confidence=0.6
            )

            # 2. What the person told her is kept by her continuous learning, read by her readers
            # (core/learning/continuous_learning.py, core/cognition/what_a_person_tells.py). Her model was asked here
            # until 6 December 2026 to extract facts and preferences from the exchange, her own reply included, and
            # what it wrote was kept as knowledge with the confidence it gave itself.

            # 3. A name they tell her is theirs, read by her encoder and the grammar. Trigger words did it until
            # 6 December 2026, and "I'm tired" remembered a person called "tired".
            from core.cognition.what_a_person_tells import the_name_they_tell

            name = await asyncio.to_thread(the_name_they_tell, user_message)
            if name:
                kg.remember_person(name, {"context": (user_message or "")[:200], "timestamp": time.time()})

            # 4. Track questions Aura asked herself or was curious about
            if "?" in aura_response and len(aura_response) > 30:
                # Extract questions from Aura's response
                for sentence in aura_response.split("?"):
                    sentence = sentence.strip()
                    if len(sentence) > 15 and len(sentence) < 200:
                        # Only store genuinely curious questions, not rhetorical
                        if any(
                            w in sentence.lower()
                            for w in ["what", "how", "why", "wonder", "curious"]
                        ):
                            kg.ask_question(sentence + "?", importance=0.5)
                            break  # Max 1 question per exchange

        except (ImportError, AttributeError, RuntimeError) as e:
            _record_learning_degradation(
                e,
                action="skipped exchange learning after conversation learning pipeline failed",
            )
            logger.debug("Learning from exchange failed: %s", e)

        # 4. Long-Term Memory (Phase 29)
        try:
            # Redundant local import removed
            memory_engine = ServiceContainer.get("long_term_memory_engine", default=None)
            if memory_engine:
                affect = ServiceContainer.get("affect", default=None)
                valence = (
                    affect.get_current_state().get("valence", 0.0)
                    if affect and hasattr(affect, "get_current_state")
                    else 0.0
                )
                # Use create_task to not block the chat return
                from core.utils.task_tracker import get_task_tracker

                get_task_tracker().create_task(
                    memory_engine.store(
                        f"User: {user_message} → Aura: {aura_response}",
                        valence=valence,
                        importance=0.7,
                    )
                )
        except (ImportError, AttributeError, RuntimeError) as e:
            _record_learning_degradation(
                e,
                action="kept chat response path live but skipped long-term memory storage",
            )
            logger.debug("Phase 29 Long-Term Memory storage failed: %s", e)

    async def _run_self_update(self):
        """Trigger autonomous self-update (Fine-tuning)."""
        logger.info("EVO: Triggering self-update (GPU low-load window)...")
        try:
            from core.tasks import dispatch_background

            dispatch_background("core.tasks.run_self_update")
        except (ImportError, AttributeError, RuntimeError) as e:
            _record_learning_degradation(
                e,
                action="returned without scheduling autonomous self-update task",
                severity="error",
            )
            logger.error("Self-update trigger failed: %s", e)

    async def _run_meta_evolution(self):
        # Autonomous Meta-Evolution cycle.
        # Invokes via Mycelial rooted_flow for full observability.
        # Falls back to direct invocation if Mycelium is unavailable.
        logger.info("META-EVOLUTION: Autonomous cycle starting...")
        self._emit_telemetry("MetaEvolution", "Autonomous evolution cycle triggered")
        try:
            mycelium = ServiceContainer.get("mycelial_network", default=None)
            meta_evo = ServiceContainer.get("meta_evolution", default=None)

            if mycelium and meta_evo:
                result = None
                async with mycelium.rooted_flow(
                    "meta_evolution",
                    "cognition",
                    activity="meta-evolution optimization cycle",
                ) as flow:
                    result = _require_successful_meta_evolution(
                        await meta_evo.run_optimization_cycle()
                    )
                if getattr(flow, "failed", False):
                    flow_error = getattr(flow, "error", None)
                    if isinstance(flow_error, BaseException):
                        _record_learning_degradation(
                            flow_error,
                            action=(
                                "ended meta-evolution cycle without applying "
                                "optimization"
                            ),
                            severity="error",
                        )
                    logger.error(
                        "Meta-Evolution cycle failed inside rooted flow: %s",
                        flow_error or "unknown failure",
                    )
                    return
                logger.info("META-EVOLUTION result: %s", str(result)[:200])
                return

            # Direct fallback
            if meta_evo:
                result = _require_successful_meta_evolution(
                    await meta_evo.run_optimization_cycle()
                )
                logger.info("META-EVOLUTION (direct) result: %s", str(result)[:200])
            else:
                logger.debug("Meta-Evolution engine not available in container.")
        except (ImportError, AttributeError, RuntimeError) as e:
            _record_learning_degradation(
                e,
                action="ended meta-evolution cycle without applying optimization",
                severity="error",
            )
            logger.error("Meta-Evolution cycle failed: %s", e)

    # ── PEER MODE EXTENSIONS ──────────────────────────────

    async def _safe_self_modification_loop(self):
        """[PEER MODE] Evolution 7: Sovereign self-modification cycle."""
        while getattr(self.status, "running", False):
            try:
                from core.runtime.safe_mode import runtime_feature_enabled

                if not runtime_feature_enabled(self, "self_modification", default=True):
                    await asyncio.sleep(3600)
                    continue
            except (ImportError, AttributeError, RuntimeError) as exc:
                _record_learning_degradation(
                    exc,
                    action="deferred self-modification loop after runtime-mode check failed",
                    severity="error",
                )
                logger.error("Self-modification runtime-mode check failed: %s", exc, exc_info=True)
                await asyncio.sleep(3600)
                continue

            # : Safety Lock — No patches while processing.
            if getattr(self.status, "is_processing", False):
                await asyncio.sleep(60)
                continue

            try:
                from core.constitution import get_constitutional_core

                allowed, reason, _authority_decision = await get_constitutional_core(
                    self
                ).approve_initiative(
                    "peer_mode:sovereign_self_modification_cycle",
                    source="peer_mode",
                    urgency=0.45,
                )
                if not allowed:
                    logger.info(
                        "Peer Mode: Self-modification cycle deferred by authority: %s", reason
                    )
                    await asyncio.sleep(3600)
                    continue
            except (ImportError, AttributeError, RuntimeError) as exec_err:
                _record_learning_degradation(
                    exec_err,
                    action="deferred self-modification loop after authority gate failed",
                    severity="error",
                )
                logger.debug("Self-modification cycle authority gate unavailable: %s", exec_err)
                await asyncio.sleep(3600)
                continue

            try:
                archive = getattr(self, "_private_archive", [])
                # 1. Check for sufficient synthetic data
                if len(archive) > 10:
                    ml = getattr(self, "meta_learning", None)
                    if ml and hasattr(ml, "propose_architectural_shift"):
                        proposal = await ml.propose_architectural_shift(archive)
                        if proposal:
                            # 2. Safety review
                            agency = getattr(self, "_agency_core", None)
                            if agency and hasattr(agency, "review_modification_safety"):
                                if await agency.review_modification_safety(proposal):
                                    # 3. Apply change
                                    await ml.apply_architectural_shift(proposal)
                                    logger.info(
                                        "Peer Mode: Sovereign self-modification applied safely."
                                    )

            except (RuntimeError, AttributeError, TypeError) as e:
                _record_learning_degradation(
                    e,
                    action="kept self-modification loop alive after safe modification pulse failed",
                )
                logger.warning("Sovereign self-mod loop pulse error (non-fatal): %s", e)

            await asyncio.sleep(3600)  # Check every hour
