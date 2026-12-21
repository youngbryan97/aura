"""Dreamer V2 (The Subconscious)
Performs "Neural Replay" and "Graph Traversal" to generate new insights.
Replaces the old linear summary dreamer.
"""
import logging
from typing import Any

from core.runtime.errors import record_degradation

logger = logging.getLogger("Kernel.DreamerV2")

class DreamerV2:
    """Subconscious process that runs when Aura is idle.
    It explores the Knowledge Graph to find new connections (Neuroplasticity).
    engage_sleep_cycle() runs the full biological maintenance pipeline.
    """

    def __init__(self, brain, knowledge_graph, vector_memory=None, belief_graph=None):
        self.brain = brain
        self.kg = knowledge_graph
        self.vector_memory = vector_memory
        self.belief_graph = belief_graph

    def _the_belief_graph(self):
        """Her belief graph as it is now, when it was not there to be given at construction.

        The dreamer is a singleton built when first asked for, and her belief graph is registered late in boot
        (boot_autonomy._salvage_belief_graph), so a dreamer built before it kept None for good: "No belief graph
        available — skipping audit" on every sleep cycle of day run 4's fifth start (10 November 2026).
        """
        if self.belief_graph is None:
            from core.container import ServiceContainer

            self.belief_graph = ServiceContainer.get("belief_graph", default=None)
        return self.belief_graph

    async def engage_sleep_cycle(self):
        """Full biological maintenance pipeline:
        1. Archive vital logs
        2. Metabolism sweep (purge waste)
        3. Integrity audit (belief drift check)
        4. Memory consolidation (merge duplicates)
        5. Dream (knowledge graph exploration)
        """
        logger.info("Engaging full sleep cycle...")
        results = {}

        try:
            from core.thought_stream import get_emitter
            emitter = get_emitter()
        except ImportError as exc:
            logger.debug(
                "no thought emitter, so the sleep cycle runs unannounced (%s: %s)",
                type(exc).__name__,
                exc,
            )
            emitter = None

        # 1. Memory consolidation (Consolidate FIRST per BUG-15)
        try:
            from core.brain.cognitive.memory_management import MemoryConsolidator
            consolidator = MemoryConsolidator(vector_memory=self.vector_memory)
            results["consolidation"] = await consolidator.consolidate()
            # Her model distilled "learning patterns" from her exchanges here until 7 December 2026, with a confidence it
            # gave itself, and none was ever kept (core/learning/continuous_learning.py says what is not built yet).

            if emitter:
                emitter.emit("Consolidation", str(results["consolidation"]), level="info")
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('dreamer_v2', e)
            logger.warning("Consolidation step failed: %s", e)
            results["consolidation"] = {"error": str(e)}

        # 2. Archive vital logs
        try:
            from core.systems.archiver import ArchiveEngine
            archiver = ArchiveEngine()
            results["archive"] = await archiver.archive_vital_logs()
            if emitter:
                emitter.emit("Archive", str(results["archive"]), level="info")
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('dreamer_v2', e)
            logger.warning("Archive step failed: %s", e)
            results["archive"] = {"error": str(e)}

        # 3. Integrity audit
        try:
            from core.brain.cognitive.integrity_check import IntegrityGuard
            guard = IntegrityGuard(belief_graph=self._the_belief_graph())
            results["integrity"] = await guard.audit_beliefs()
            if emitter:
                emitter.emit("Integrity", str(results["integrity"]), level="info")
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('dreamer_v2', e)
            logger.warning("Integrity step failed: %s", e)
            results["integrity"] = {"error": str(e)}

        # 4. Model Self-Optimization (LoRA)
        try:
            from core.adaptation.self_optimizer import get_self_optimizer
            optimizer = get_self_optimizer()
            logger.info("Nucleus: Checking for self-optimization opportunity...")
            results["self_optimization"] = await optimizer.optimize(iters=100)
            if emitter and results["self_optimization"].get("ok"):
                emitter.emit("Optimization ok", "LoRA update successful. Model weights refined.", level="success")
            elif emitter and not results["self_optimization"].get("ok"):
                 emitter.emit("Optimization", f"Skipped: {results['self_optimization'].get('error')}", level="info")
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('dreamer_v2', e)
            logger.warning("Optimization step failed: %s", e)
            results["self_optimization"] = {"error": str(e)}

        # 5. Metabolism sweep (Purge LAST)
        try:
            from core.systems.metabolism import MetabolismEngine
            metabolism = MetabolismEngine()
            results["metabolism"] = await metabolism.scan_and_purge()
            if emitter:
                emitter.emit("Metabolism", str(results["metabolism"]), level="info")
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('dreamer_v2', e)
            logger.warning("Metabolism step failed: %s", e)
            results["metabolism"] = {"error": str(e)}

        # 5.5 Collect local teacher proposals.
        try:
            from core.adaptation.distillation_pipe import get_distillation_pipe
            distiller = get_distillation_pipe()
            logger.info("Running distillation cycle...")
            results["distillation"] = await distiller.run_distillation_cycle()
            if emitter:
                distilled = results["distillation"].get("distilled", 0)
                emitter.emit("Distillation", f"{distilled} teacher proposals saved for review", level="info")
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('dreamer_v2', e)
            logger.warning("Distillation step failed: %s", e)
            results["distillation"] = {"error": str(e)}

        # 5.6 Heuristic Synthesis (Error patterns → learned rules)
        try:
            from core.adaptation.heuristic_synthesizer import get_heuristic_synthesizer
            synthesizer = get_heuristic_synthesizer()
            logger.info("Synthesizing heuristics from telemetry...")
            results["heuristics"] = await synthesizer.synthesize_from_telemetry()
            if emitter:
                new_h = results["heuristics"].get("new_heuristics", 0)
                emitter.emit("Heuristics", f"{new_h} new rules extracted", level="info")
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('dreamer_v2', e)
            logger.warning("Heuristic synthesis step failed: %s", e)
            results["heuristics"] = {"error": str(e)}

        # 5.7 Dream Journaling (Phase 3: Qualia-Driven Creativity)
        try:
            from core.adaptation.dream_journal import DreamJournal
            if self.vector_memory and self.brain:
                journal = DreamJournal(dual_memory=self.vector_memory, brain=self.brain)
                logger.info("Attempting Qualia-Driven Dream Journaling...")
                results["qualia_dream"] = await journal.synthesize_dream()
                dream = results["qualia_dream"] or {}
                if emitter and dream.get("dream_content"):
                    emitter.emit("Dream Journal", f"Abstract metaphor synthesized from {dream.get('seed_count', 0)} episodic events.", level="info")
                    
                    # Inject the dream back into the waking consciousness stream
                    from core.container import ServiceContainer
                    agency = ServiceContainer.get("agency", default=None)
                    if agency and hasattr(agency, 'on_visual_change'):
                        dream_txt = dream["dream_content"]
                        agency.on_visual_change(f"[INTERNAL DREAM MEMORY]: {dream_txt[:200]}...")
                        logger.info("Dream injected into waking consciousness stream.")
                        
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('dreamer_v2', e)
            logger.warning("Dream journal step failed: %s", e)
            results["qualia_dream"] = {"error": str(e)}

        # 5.8 Value Autopoiesis (Drive weight evolution from experience)
        try:
            from core.adaptation.value_autopoiesis import get_value_autopoiesis
            autopoiesis = get_value_autopoiesis()
            logger.info("Running value autopoiesis cycle...")
            shifts = await autopoiesis.evolve_cycle()
            health = autopoiesis.observe_health()
            results["value_autopoiesis"] = {
                "ok": health.score == 1.0,
                "health_reason": health.reason,
                "shifts": len(shifts),
                "drift_report": autopoiesis.get_drift_report(),
            }
            if emitter and shifts:
                shift_desc = ", ".join(f"{s.value_name}:{s.delta:+.3f}" for s in shifts[:4])
                emitter.emit("Value Evolution", f"{len(shifts)} value(s) evolved: {shift_desc}", level="info")
        except (ImportError, AttributeError, OSError, RuntimeError) as e:
            record_degradation('dreamer_v2', e)
            logger.warning("Value autopoiesis step failed: %s", e)
            results["value_autopoiesis"] = {"error": str(e)}

        # 5.9 Scar Healing Tick (prune healed scars during sleep)
        try:
            from core.memory.scar_formation import get_scar_formation
            scars = get_scar_formation()
            await scars.tick()
            scar_status = scars.get_status()
            results["scar_maintenance"] = {
                "ok": True,
                "active_scars": scar_status["active_scars"],
            }
            if emitter and scar_status["active_scars"] > 0:
                emitter.emit("Scar Healing", f"{scar_status['active_scars']} active scar(s) maintained", level="info")
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('dreamer_v2', e)
            logger.warning("Scar maintenance step failed: %s", e)
            results["scar_maintenance"] = {"error": str(e)}

        # 6. Dream (existing knowledge graph exploration)
        try:
            results["dream"] = await self.dream()
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            record_degradation('dreamer_v2', e)
            logger.warning("Dream step failed: %s", e)
            results["dream"] = {"dreamed": False, "error": str(e)}

        logger.info("Sleep cycle complete: %s", {k: str(v)[:60] for k, v in results.items()})
        return results

    async def engage_sleep_cycle_async(self):
        """Scheduler-facing async sleep-cycle entrypoint."""
        return await self.engage_sleep_cycle()

    async def dream(self) -> dict[str, Any]:
        """Finding a connection between two things she knows, which is not built yet.

        Until 7 December 2026 two random rows of her knowledge graph were put to her model with "If YES, describe the
        relationship as a new Insight", and anything it wrote that was longer than ten characters and did not say
        NO_CONNECTION was kept as knowledge she held at 0.8 and raised her curiosity. Her model decided what she knew.
        The rows were read without asking whether they came from a time she asked never to be read again, and the start
        of each was written to the log. Live it was asked 74 times and gave nothing back each time.

        What her graph itself could say was measured on it the same day: hide a fifth of its links and score each hidden
        pair, beside as many unlinked pairs, by the neighbours they share (common neighbours, and Adamic and Adar 2003).
        Over five splits that told them apart no better than chance (AUC 0.51 to 0.53): of 216 links among 2,218 things,
        a hidden link's two ends shared a neighbour 2 or 3 times in 41. So nothing here can yet say that two things she
        knows are connected, and the dream says so rather than letting her model fill it in.
        """
        logger.info("No dream: nothing of hers can yet tell that two things she knows are connected.")
        return {"dreamed": False, "reason": "connection_finding_not_built"}

