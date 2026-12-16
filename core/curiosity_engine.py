"""core/curiosity_engine.py - Autonomous Learning and Exploration
Aura can explore, learn, and satisfy her curiosity in the background.
"""
import asyncio
import logging
import random
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.autonomy.research_goal_filter import research_query_for_goal
from core.autonomy.topic_selection import conversation_topic, select_autonomous_topic
from core.runtime.background_policy import background_activity_allowed
from core.runtime.errors import record_degradation
from core.runtime.tool_result_contracts import tool_requires_reconciliation
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.Curiosity")


class _PassiveProactiveComm:
    """Fallback communication signal source used before proactive presence boots."""

    def get_boredom_level(self) -> float:
        return 0.0


def _background_exploration_allowed(orchestrator) -> bool:
    return background_activity_allowed(
        orchestrator,
        min_idle_seconds=60.0,
        max_memory_percent=80.0,
        max_failure_pressure=0.12,
        require_conversation_ready=False,
    )

@dataclass
class CuriosityTopic:
    topic: str
    reason: str
    priority: float  # 0.0 to 1.0
    timestamp: float = field(default_factory=lambda: time.time())
    explored: bool = False
    awaiting_reconciliation: bool = False
    #: The id of the record of hers it came from, when there is one. What is
    #: found is joined to it, so the next start does not find it bare again.
    about: str = ""

@dataclass
class LearningItem:
    content: str
    source: str
    confidence: float
    timestamp: float = field(default_factory=lambda: time.time())
    tags: List[str] = field(default_factory=list)

class CuriosityEngine:
    """Manages Aura's autonomous learning and exploration."""

    def __init__(self, orchestrator=None, proactive_comm=None):
        self.orchestrator = orchestrator
        self.proactive_comm = proactive_comm or _PassiveProactiveComm()
        self.curiosity_queue: deque[CuriosityTopic] = deque(maxlen=100)
        self.knowledge_base: List[LearningItem] = []
        self.explored_topics: OrderedDict[str, None] = OrderedDict()
        self.current_topic: Optional[str] = None # Added for UI visibility
        self._background_tasks: List[asyncio.Task] = []
        self._stop_event = asyncio.Event()
        self._worker_failures = 0
        self._last_worker_error: str | None = None
        self._last_exploration_at = 0.0
        self._last_blocker = "not_started"
        self._last_source_url = ""

    def get_status(self) -> Dict[str, Any]:
        """Returns curiosity metrics for the HUD."""
        return {
            "curiosity_score": self.get_curiosity_level() * 100,
            "active_topic": self.current_topic or "Idle",
            "queue_depth": len(self.curiosity_queue),
            "awaiting_reconciliation": sum(topic.awaiting_reconciliation
                                           for topic in self.curiosity_queue),
            "running": any(not task.done() for task in self._background_tasks),
            "worker_failures": self._worker_failures,
            "last_worker_error": self._last_worker_error,
            "last_exploration_at": self._last_exploration_at,
            "last_blocker": self._last_blocker,
        }

    def get_curiosity_level(self) -> float:
        """Calculates current dynamic curiosity level."""
        ls = getattr(self.orchestrator, 'liquid_state', None)
        if ls:
            return float(ls.current.curiosity)
        return 0.5

    def add_curiosity(self, topic: str, reason: str, priority: float = 0.5, about: str = "") -> bool:
        normalized = conversation_topic(topic)
        if not normalized:
            return False
        fingerprint = normalized.casefold()
        if fingerprint in self.explored_topics:
            return False
        if any(item.topic.casefold() == fingerprint and not item.explored for item in self.curiosity_queue):
            return False
        if len(self.curiosity_queue) == self.curiosity_queue.maxlen:
            return False
        self.curiosity_queue.append(CuriosityTopic(normalized, reason, priority, about=about))
        logger.info("Queued Curiosity: %s", topic)
        return True

    def extract_curiosity_from_conversation(self, text: str):
        """Capture a substantive conversational topic without a fixed whitelist."""
        topic = conversation_topic(text)
        if topic:
            self.add_curiosity(
                topic,
                f"Substantive topic in shared conversation: {topic[:60]}",
                priority=0.6,
            )

    async def start(self):
        self._background_tasks = [task for task in self._background_tasks if not task.done()]
        if self._background_tasks:
            return
        self._stop_event.clear()
        self._background_tasks.append(
            get_task_tracker().create_task(self._worker(), name="curiosity_engine.worker")
        )

    async def stop(self):
        self._stop_event.set()
        for task in self._background_tasks:
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        self._background_tasks.clear()

    async def _worker(self):
        while not self._stop_event.is_set():
            try:
                from core.container import ServiceContainer

                healer = ServiceContainer.get("self_healing", default=None)
                if healer is not None:
                    healer.heartbeat("curiosity")
                # Volition-scaled Idle
                volition = 0
                kernel = getattr(self.orchestrator, 'kernel', None)
                if kernel is None:
                    try:
                        kernel = ServiceContainer.get("aura_kernel", default=None)
                    except (ImportError, AttributeError, RuntimeError) as exc:
                        self._last_worker_error = f"kernel_probe:{type(exc).__name__}:{exc}"
                if kernel:
                    volition = getattr(kernel, 'volition_level', 0)
                
                # Lockdown (0) = No background curiosity
                if volition == 0:
                    self._last_blocker = "volition_lockdown"
                    await asyncio.sleep(60)
                    continue
                
                # Tiered intervals: L1: 60s, L2: 30s, L3: 15s
                base_sleep = 60 if volition == 1 else (30 if volition == 2 else 15)
                await asyncio.sleep(random.uniform(base_sleep * 0.8, base_sleep * 1.2))
                
                # Check if system is busy with user request
                # Level 3 volition allows moderate background activity even when 'busy'
                is_busy = getattr(self.orchestrator, 'is_busy', False)
                if is_busy and volition < 3:
                    self._last_blocker = "foreground_busy"
                    continue

                if not _background_exploration_allowed(self.orchestrator):
                    self._last_blocker = "background_policy"
                    continue
                self._last_blocker = ""

                # Check boredom
                boredom = self.proactive_comm.get_boredom_level()
                # Low threshold — let curiosity drive exploration
                boredom_threshold = 0.15
                
                if boredom > boredom_threshold or self.curiosity_queue:
                    topic = self._get_next()
                    if topic:
                        await self._explore(topic)
            except asyncio.CancelledError:
                break
            except (RuntimeError, AttributeError, TypeError) as e:
                self._worker_failures += 1
                self._last_worker_error = f"{type(e).__name__}: {e}"
                record_degradation('curiosity_engine', e)
                logger.error("Curiosity worker error: %s", e)
                await asyncio.sleep(60) # Backoff on error

    def _get_next(self) -> Optional[CuriosityTopic]:
        available = [topic for topic in self.curiosity_queue
                     if not topic.explored and not topic.awaiting_reconciliation
                     and topic.topic != self.current_topic]
        if available:
            return max(available, key=lambda topic: topic.priority)
        if len(self.curiosity_queue) == self.curiosity_queue.maxlen:
            return None
        kernel = getattr(self.orchestrator, "kernel", None)
        candidate = select_autonomous_topic(
            self.orchestrator,
            getattr(kernel, "state", None),
            excluded=(*self.explored_topics, *(topic.topic for topic in self.curiosity_queue)),
        )
        if candidate is not None and self.add_curiosity(
            candidate.text, candidate.reason, candidate.score, about=getattr(candidate, "about", "")
        ):
            return self.curiosity_queue[-1]
        return None

    async def identify_knowledge_gap(self) -> Optional[str]:
        """Offer a pending research question without completing its work."""
        topic = self._get_next()
        if topic:
            return topic.topic
        return None

    async def _explore(self, topic: CuriosityTopic):
        """Explore one topic as an undertaking of its own, with its own record of what it read."""
        from core.security.content_provenance import turn_scope

        with turn_scope():
            return await self._explore_in_turn(topic)

    async def _explore_in_turn(self, topic: CuriosityTopic):
        # The worker already gates background exploration before calling into
        # `_explore()`. Re-checking full-machine policy here makes direct
        # calls depend on ambient RAM/failure pressure, which breaks
        # deterministic exploration and testability. Keep the user-activity
        # guard, but let explicitly selected topics run.
        if self.current_topic is not None or topic.awaiting_reconciliation:
            return
        if getattr(self.orchestrator, 'is_busy', False):
            logger.info("Skipping exploration of '%s' due to user activity.", topic.topic)
            topic.explored = False
            return

        logger.info("Exploring: %s", topic.topic)
        self.current_topic = topic.topic
        self._last_exploration_at = time.time()
        success = False
        
        emitter = None
        dispatching = False
        try:
            from .thought_stream import get_emitter
            emitter = get_emitter()
            if emitter:
                emitter.emit("Curiosity", f"Researching: {topic.topic}", level="info")
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('curiosity_engine', exc)
            logger.debug("Suppressed: %s", exc)        
        try:
            # The admitted subject supplies the query and its temporal scope.
            query = research_query_for_goal(topic.topic)
            if not query:
                logger.info("Skipping non-research curiosity topic: %s", topic.topic[:120])
                success = True
                self.current_topic = None
                return
            
            # 2. Search & Learn
            if hasattr(self.orchestrator, 'execute_tool'):
                logger.info("Triggering autonomous search for: %s", query)
                
                await asyncio.sleep(0.1) # Yield to event loop
                if getattr(self.orchestrator, 'is_busy', False): return

                # Execute search
                try:
                    # Robust tool execution
                    dispatching = True
                    result = await self.orchestrator.execute_tool(
                        "web_search",
                        {
                            "query": query,
                            "deep": True,
                            "retain": True,
                            "num_results": 6,
                        },
                        origin="curiosity",
                        payload_context={
                            "origin": "curiosity",
                            "objective": f"research curiosity topic: {query}",
                        },
                    )
                    dispatching = False

                    if tool_requires_reconciliation(result):
                        topic.awaiting_reconciliation = True
                        self._last_blocker = "research_effect_unresolved"
                        return
                    if getattr(self.orchestrator, 'is_busy', False): return
                    
                    # 3. Store results in knowledge graph if available
                    if isinstance(result, dict) and result.get("ok") is True:
                        result_data = (
                            result.get("answer")
                            or result.get("summary")
                            or result.get("result")
                            or result.get("content")
                            or result.get("data", "")
                        )
                        result_content = result_data.strip()[:1000] if isinstance(result_data, str) else ""
                        if result_content.strip():
                            self.explored_topics[topic.topic.casefold()] = None
                            if len(self.explored_topics) > self.curiosity_queue.maxlen:
                                self.explored_topics.popitem(last=False)
                            success = True
                        
                        kg = getattr(self.orchestrator, 'knowledge_graph', None)
                        if result_content and kg and hasattr(kg, 'add_knowledge'):
                            try:
                                # LIVE DEFECT, 2026-08-03. What reached memory
                                # was the page — navigation chrome included —
                                # tagged "logged". The fact that she had read
                                # something was recorded; what she made of it
                                # was not, because nothing asked. A minute
                                # later the reading could tell her nothing:
                                # not whether the claim was new, not whether
                                # it agreed with what she held, not whether
                                # the source was worth believing.
                                # Off the loop: what it says is read against what she holds by her reader of
                                # entailment (core/knowledge/source_comprehension.py assess_stance).
                                comprehension = await asyncio.to_thread(
                                    self._comprehend, topic.topic, result_content
                                )
                                finding = kg.add_knowledge(
                                    content=(
                                        f"Curiosity exploration: {topic.topic} — "
                                        + (
                                            comprehension.narrative()
                                            if comprehension is not None
                                            and comprehension.understood
                                            else result_content
                                        )
                                    ),
                                    type="curiosity_finding",
                                    source="curiosity_engine",
                                    confidence=0.6,
                                    metadata={
                                        "topic": topic.topic,
                                        "reason": topic.reason,
                                        "source": "curiosity_engine",
                                        "intent_source": "autonomous_research",
                                        "provenance_source": "web_search",
                                        "research_evidence": True,
                                        "confidence_tier": "provisional",
                                        "requires_reconciliation": True,
                                        # What she understood, kept beside the
                                        # raw text rather than instead of it.
                                        **(
                                            {"comprehension": comprehension.to_dict()}
                                            if comprehension is not None
                                            else {}
                                        ),
                                    }
                                )
                                # Until 15 December 2026 nothing joined a finding to what
                                # it was about. The record stayed bare, the sparse query
                                # returned it at the next start, and eight records were
                                # searched again at each of five starts in one evening.
                                if topic.about and finding and hasattr(kg, "add_relationship"):
                                    kg.add_relationship(str(finding), topic.about, "related_to")
                                if emitter:
                                    emitter.emit("Curiosity Result", f"Read about: {topic.topic}", level="info")
                                
                            except (RuntimeError, AttributeError, TypeError, ValueError) as store_err:
                                record_degradation('curiosity_engine', store_err)
                                logger.warning("Failed to store curiosity finding: %s", store_err)
                        elif emitter:
                            emitter.emit("Curiosity", f"Search returned no usable data for: {topic.topic}", level="info")
                    elif emitter:
                        emitter.emit("Curiosity", f"Search failed/unavailable for: {topic.topic}", level="info")
                        
                except (OSError, RuntimeError, TypeError, ValueError) as search_err:
                    if dispatching:
                        topic.awaiting_reconciliation = True
                        self._last_blocker = "research_effect_unresolved"
                    record_degradation('curiosity_engine', search_err)
                    logger.error("Search failed: %s", search_err)
                    if emitter:
                        emitter.emit("Curiosity Error", str(search_err)[:80], level="warning")
            
        except asyncio.CancelledError:
            if dispatching:
                topic.awaiting_reconciliation = True
                self._last_blocker = "research_effect_unresolved"
            raise
        except OSError as e:
            record_degradation('curiosity_engine', e)
            logger.error("Exploration failed: %s", e)
        finally:
            topic.explored = success
            if success and topic in self.curiosity_queue:
                self.curiosity_queue.remove(topic)
            self.current_topic = None

    def _comprehend(self, topic: str, content: str) -> Any:
        """Read an exploration result into a record of what it taught.

        Returns None when comprehension is unavailable — a reading that could
        not be understood is stored as the raw text it was, which is honest,
        rather than as an empty understanding that looks like one.
        """
        try:
            from core.knowledge.source_comprehension import comprehend_source

            return comprehend_source(
                url=self._last_source_url,
                title=str(topic or ""),
                text=str(content or ""),
                known_beliefs=self._known_beliefs(),
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "curiosity_engine",
                exc,
                action="stored the raw exploration text after comprehension was unavailable",
            )
            return None

    def _known_beliefs(self, limit: int = 24) -> list[str]:
        """What Aura already holds, so a reading can be placed against it."""
        try:
            from core.runtime.service_access import optional_service

            beliefs = optional_service("belief_system", "beliefs", default=None)
            getter = getattr(beliefs, "get_strong_beliefs", None)
            if not callable(getter):
                return []
            rows = getter(0.6) or []
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            return []
        held: list[str] = []
        for row in list(rows)[:limit]:
            if isinstance(row, dict):
                text = " ".join(
                    str(row.get(key) or "").strip()
                    for key in ("source", "relation", "target")
                ).strip()
            else:
                text = str(row or "").strip()
            if text:
                held.append(text[:240])
        return held
