"""core/cognition/metacognition.py
Meta-Cognition System - Thinking About Thinking

Enables Aura to:
1. Monitor her own reasoning quality
2. Detect when she's uncertain or confused
3. Identify knowledge gaps
4. Select appropriate reasoning strategies
5. Evaluate her own performance
"""
from core.runtime.turn_outcome import OutcomeStatus, VerificationGrade, settled_turn_receipt
from core.utils.task_tracker import get_task_tracker
import json
import logging
import random
import asyncio
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from core.memory.retention_policy import working_history_retention_policy
from core.meta.mirror_layer import MirrorLayer

logger = logging.getLogger("AGI.MetaCognition")


class ReasoningQuality(Enum):
    """Quality assessment of reasoning"""

    UNMEASURED = "unmeasured"
    EXCELLENT = "excellent"
    GOOD = "good"
    ACCEPTABLE = "acceptable"
    POOR = "poor"
    FAILING = "failing"


class KnowledgeState(Enum):
    """State of knowledge about a topic"""

    EXPERT = "expert"
    PROFICIENT = "proficient"
    LEARNING = "learning"
    NOVICE = "novice"
    UNKNOWN = "unknown"


@dataclass
class MetaCognitiveAssessment:
    """Assessment of current reasoning"""

    timestamp: float
    task: str
    reasoning_quality: ReasoningQuality
    confidence: float | None
    knowledge_state: KnowledgeState
    knowledge_gaps: List[str]
    confusions: List[str]
    reasoning_strategy: str
    should_ask_for_help: bool
    turn_id: str = ""
    outcome_status: str = "unmeasured"
    verification_grade: str = "none"
    
    def to_dict(self):
        d = asdict(self)
        d['reasoning_quality'] = self.reasoning_quality.value
        d['knowledge_state'] = self.knowledge_state.value
        return d


class MetaCognitiveMonitor:
    """Monitors reasoning quality in real-time.
    """
    
    def __init__(self, cognitive_engine):
        self.reasoning_history: List[MetaCognitiveAssessment] = []
        self.max_history = working_history_retention_policy(
            "AURA_METACOGNITIVE_REASONING_HISTORY_MAX",
        ).max_items
        logger.info("MetaCognitiveMonitor initialized")
    
    async def assess_reasoning(
        self,
        task: str,
        reasoning_trace: str,
        result: Any
    ) -> MetaCognitiveAssessment:
        """Record the turn's settled outcome independently of draft language."""
        receipt = settled_turn_receipt()
        status = receipt.status if receipt is not None else OutcomeStatus.UNKNOWN
        grade = receipt.verification_grade if receipt is not None else VerificationGrade.NONE
        assessment = MetaCognitiveAssessment(
            timestamp=time.time(),
            task=task,
            reasoning_quality=ReasoningQuality.UNMEASURED,
            confidence=None,
            knowledge_state=KnowledgeState.UNKNOWN,
            knowledge_gaps=[],
            confusions=[],
            reasoning_strategy="unmeasured",
            should_ask_for_help=False,
            turn_id=receipt.turn_id if receipt is not None else "",
            outcome_status=status.value,
            verification_grade=grade.value,
        )
        self.reasoning_history.append(assessment)
        if len(self.reasoning_history) > self.max_history:
            self.reasoning_history = self.reasoning_history[-self.max_history:]
        return assessment

    def get_knowledge_state(self, domain: str) -> KnowledgeState:
        # Simplified: check history
        for a in reversed(self.reasoning_history):
             if domain.lower() in a.task.lower():
                  return a.knowledge_state
        return KnowledgeState.UNKNOWN


class StrategySelector:
    """Selects appropriate reasoning strategy for a task."""
    
    def __init__(self, cognitive_engine):
        self.brain = cognitive_engine
        self.strategies = {
            "analytical": "Break down into logical steps",
            "creative": "Generate multiple ideas",
            "empirical": "Look for data",
            "systematic": "Exhaustive search"
        }
    
    def select_strategy(self, task: str, context: Dict[str, Any]) -> str:
        # Static logic for now
        if "create" in task.lower() or "design" in task.lower():
            return "creative"
        return "analytical"


@dataclass
class Reflection:
    """A single reflection node"""

    id: str
    content: str
    source_id: str  # ID of the experience/thought being reflected on
    impact_score: float
    timestamp: float = field(default_factory=lambda: time.time())
    parent_reflection: Optional[str] = None
    tags: List[str] = field(default_factory=list)

class OmniReflector:
    """Holistic reflection system for all experiences.
    Implements recency/impact weighting and cascading thoughts.
    """
    
    def __init__(self, cognitive_engine):
        self.brain = cognitive_engine
        self.reflections: List[Reflection] = []
        self.experience_log: List[Dict[str, Any]] = []
        self.max_depth = 3
        self.max_history = working_history_retention_policy(
            "AURA_OMNI_REFLECTOR_HISTORY_MAX",
        ).max_items
        logger.info("OmniReflector initialized")

    async def reflect_on_experience(self, experience: Dict[str, Any], depth: int = 1):
        """Main entry point for reflection on any event.
        experience: { 'id': str, 'type': 'search'|'chat'|'action', 'content': str, 'impact': float }
        """
        if depth > self.max_depth:
            return

        # Weighting: Recency vs Impact
        impact = experience.get('impact', 0.5)
        recency_bias = 1.0 / (depth + 0.5)
        reflect_prob = impact * recency_bias
        
        if random.random() > reflect_prob and depth > 1:
            return # Stochastic termination based on depth and impact

        logger.info("Reflecting on %s (Depth %s)...", experience['type'], depth)
        
        prompt = f"""REFLECTIVE CONTEXT: {experience['type'].upper()} - {experience['content']}
TASK: Deeply reflect on this experience. What does it remind you of? What conclusions can be drawn? Output a concise 'Internal Insight' without meta-commentary."""

        from core.brain.types import ThinkingMode
        thought = await self.brain.think(prompt, mode=ThinkingMode.REFLECTIVE)
        
        reflection = Reflection(
            id=f"ref_{int(time.time())}_{random.randint(1000, 9999)}",
            content=thought.content,
            source_id=experience['id'],
            impact_score=impact,
            parent_reflection=experience.get('parent_ref')
        )
        self.reflections.append(reflection)
        if len(self.reflections) > self.max_history:
            self.reflections.pop(0)
        
        # Cascade: Does this remind me of something else?
        if depth < self.max_depth and random.random() < 0.6:
            cascade_prompt = f"""INSIGHT: {reflection.content}
TASK: Does this remind you of another concept, memory, or goal? If so, identify it. If not, say 'None'."""
            cascade_thought = await self.brain.think(cascade_prompt, mode=ThinkingMode.FAST)
            
            if "none" not in cascade_thought.content.lower():
                next_exp = {
                    "id": reflection.id,
                    "type": "association",
                    "content": cascade_thought.content,
                    "impact": impact * 0.8,
                    "parent_ref": reflection.id
                }
                # Recurse for cascading stream
                await self.reflect_on_experience(next_exp, depth + 1)

    def log_experience(self, exp_type: str, content: str, impact: float = 0.5):
        exp = {
            "id": f"exp_{int(time.time())}",
            "type": exp_type,
            "content": content,
            "impact": impact,
            "timestamp": time.time()
        }
        self.experience_log.append(exp)
        if len(self.experience_log) > self.max_history:
            self.experience_log.pop(0)
        return exp

class MetaCognitionEngine:
    """Complete meta-cognition system."""
    
    def __init__(self, cognitive_engine):
        self.brain = cognitive_engine
        self.monitor = MetaCognitiveMonitor(cognitive_engine)
        self.strategy_selector = StrategySelector(cognitive_engine)
        self.reflector = OmniReflector(cognitive_engine)
        self.mirror = MirrorLayer()
        self.running = False
        self._task = None

    async def start(self):
        self.running = True
        self._task = get_task_tracker().create_task(self._audit_loop())
        logger.info("Meta-Cognition: System Audit & Reasoning Monitor active.")

    async def stop(self):
        self.running = False
        if self._task:
            self._task.cancel()

    async def _audit_loop(self):
        while self.running:
            # Periodic checks of the global system state/logs
            await asyncio.sleep(60)

    def before_reasoning(self, task: str, context: Dict[str, Any]) -> Dict[str, Any]:
        strategy = self.strategy_selector.select_strategy(task, context)
        knowledge_state = self.monitor.get_knowledge_state(task)
        return {
            "recommended_strategy": strategy,
            "knowledge_state": knowledge_state.value,
            "should_proceed": True
        }
    
    async def after_reasoning(self, task: str, reasoning: str, result: Any, success: bool, context: Optional[Dict] = None) -> MetaCognitiveAssessment | None:
        # Phase 19.3: Skip evaluation for background placeholders
        if reasoning == "Processing deeper reflections in the background...":
            logger.debug("Skipping meta-cognitive audit for background placeholder.")
            return None
            
        assessment = await self.monitor.assess_reasoning(task, reasoning, result)
        
        # Phase 19.1 & 19.3: Audit via Mirror Layer
        self.mirror.audit_cycle({
            "id": f"thought_{int(time.time())}",
            "content": reasoning,
            "mode": assessment.reasoning_strategy,
            "context": context or {},
            "affective_state": (context or {}).get("affective_state", {})
        })
        
        # Phase 19.3: Check for recursive depth
        if "Architectural Auditing" in task:
            logger.info("Metadata Cycle: Analyzing internal Cathedral Acoustics.")

        # Low impact by default for monitoring, but can be scaled
        self.reflector.log_experience("reasoning_task", f"{task} -> {result}", impact=0.3)
        return assessment

    async def perform_architectural_audit(self) -> str:
        """Summarize recorded repetition and context changes without issuing directives."""
        if not self.mirror.history:
            return "No reasoning samples have been recorded for this audit."
        observations = self.mirror.get_audit_summary()
        counts = Counter(item.outcome_status for item in self.monitor.reasoning_history)
        return json.dumps({
            "reasoning_samples": len(self.mirror.history),
            "repeated_summary_windows": observations["logic_loops"],
            "recorded_turn_outcomes": dict(counts),
        }, sort_keys=True)
