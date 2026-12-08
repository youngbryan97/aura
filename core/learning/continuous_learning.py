"""Her record of exchanges, and what a person tells her in one, kept as their word.

Each exchange is kept in an experience store, and what the person told her is read by her readers and kept in her
knowledge (core/cognition/what_a_person_tells.py). Until 7 December 2026 her model was also asked here to distil
"learning patterns" from the last fifty exchanges, each with a confidence it gave itself and a keyword that put its
advice into her prompt when a message held the word, and to summarise twenty older exchanges into facts "to remember
permanently" before they were deleted. Neither ever kept anything: no pattern was ever written in her live record, and
nothing called the summarising. And nothing in the record says what an exchange came to: every one of the 668 kept on
7 December has the quality it was given when it was kept, 0.5, and no correction. What her turns are worth to her is
read at each turn's end (core/affect/what_it_was_worth.py) and learned from in what she wants
(core/conation/what_she_wants.py). What works for which kind of request, learned from that, is not built yet.
"""
from core.runtime.errors import record_degradation
from core.utils.task_tracker import get_task_tracker
import asyncio
import hashlib
import json
import logging
import sqlite3
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from core.runtime.base_module import AuraBaseModule
from core.config import config
from core.runtime.sqlite_support import connecting

@dataclass
class Experience:
    """Represents a single interaction or event for learning.
    
    Attributes:
        id (str): Unique hash of the interaction.
        timestamp (float): UNIX timestamp of the event.
        input_summary (str): Summary of the input received.
        response_summary (str): Summary of the response generated.
        outcome_quality (float): Metric of success (0.0 to 1.0).
        domain (str): Feature area or skill category.
        strategy (str): Decision-making strategy used.
        context_hash (str): Hash of the agent's state during the event.
        corrections (List[str]): Manual or automated feedback received.
    """
    id: str
    timestamp: float
    input_summary: str
    response_summary: str
    outcome_quality: float = 0.5
    domain: str = "general"
    strategy: str = "default"
    context_hash: str = ""
    corrections: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


class ExperienceStore:
    """Her kept exchanges, in SQLite."""
    
    def __init__(self, db_path: Optional[Path] = None):
        """Initializes the SQLite database.
        
        Args:
            db_path: Path to the database file. Defaults to data/learning/experiences.db.
        """
        if not db_path:
            db_path = config.paths.data_dir / "learning" / "experiences.db"
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Creates the necessary tables if they do not exist."""
        with connecting(sqlite3.connect(self.db_path)) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS experiences (id TEXT PRIMARY KEY, timestamp REAL, input TEXT, response TEXT, quality REAL, domain TEXT, strategy TEXT, context_hash TEXT, corrections TEXT, tags TEXT)")

    def save_experience(self, exp: Experience) -> None:
        """Persists an experience to the database."""
        with connecting(sqlite3.connect(self.db_path)) as conn:
            conn.execute("INSERT OR REPLACE INTO experiences VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (exp.id, exp.timestamp, exp.input_summary, exp.response_summary, exp.outcome_quality, exp.domain, exp.strategy, exp.context_hash, json.dumps(exp.corrections), json.dumps(exp.tags)))

    def get_experiences(self, limit: int = 500) -> List[Experience]:
        """Retrieves recent experiences from the database."""
        with connecting(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute("SELECT * FROM experiences ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
            return [Experience(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], json.loads(r[8])) for r in rows]

    def count(self) -> int:
        """How many exchanges are kept."""
        with connecting(sqlite3.connect(self.db_path)) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM experiences").fetchone()[0])


class ContinuousLearningEngine(AuraBaseModule):
    """Her record of exchanges, and what a person tells her in one (see the module's docstring)."""
    
    def __init__(self, base_dir: str = None, brain: Any = None, orchestrator: Any = None):
        """Initializes the LearningEngine.
        
        Args:
            base_dir: Directory for persistence. Defaults to data/learning within config.paths.data_dir.
            brain: Reference to the cognitive engine.
            orchestrator: Reference to the system orchestrator.
        """
        super().__init__("LearningEngine")
        self.orchestrator = orchestrator
        self.brain = brain
        if base_dir is None:
            from core.config import config
            self.base_dir = config.paths.data_dir / "learning"
        else:
            self.base_dir = Path(base_dir)
        self.store = ExperienceStore(db_path=self.base_dir / "experiences.db")
        self._knowledge: Any = None
        self.logger.info("✓ Continuous Learning Engine Online")

    @property
    def knowledge(self) -> Any:
        from core.container import ServiceContainer

        return self._knowledge if self._knowledge is not None else ServiceContainer.get("knowledge_graph", default=None)

    @knowledge.setter
    def knowledge(self, graph: Any) -> None:
        self._knowledge = graph

    async def record_interaction(self, user_input: str = None, aura_response: str = None, 
                                 user_name: Optional[str] = None,
                                 domain: str = "general", strategy: str = "default", **kwargs) -> str:
        """Records an interaction and triggers asynchronous learning.
        
        Args:
            user_input: The text provided by the user.
            aura_response: The response generated by Aura.
            user_name: Optional user identity for person-specific context.
            domain: The module or skill area involved.
            strategy: The reasoning strategy used.
            **kwargs: Support for aliases like input_text/response_text.
            
        Returns:
            str: The unique ID assigned to this experience.
        """
        # Alias support
        user_input = user_input or kwargs.get('input_text')
        aura_response = aura_response or kwargs.get('response_text') or kwargs.get('response')
        
        if not user_input or not aura_response:
             self.logger.warning("record_interaction called with missing input/response.")
             return "error"

        @self.error_boundary
        async def _record_wrapped():
            exp_id = hashlib.sha256(f"{time.time()}{user_input[:20]}".encode()).hexdigest()[:16]
            exp = Experience(id=exp_id, timestamp=time.time(), input_summary=user_input, 
                             response_summary=aura_response, domain=domain, strategy=strategy)
            self.store.save_experience(exp)
            
            # Remember person if name provided
            if user_name and self.knowledge:
                try:
                    self.knowledge.remember_person(user_name, {
                        "timestamp": time.time(),
                        "message": user_input,
                        "response": aura_response
                    })
                except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                    record_degradation('continuous_learning', e)
                    self.logger.debug("Failed to update person context: %s", e)

            # Immediate knowledge extraction if possible
            if self.orchestrator and hasattr(self.orchestrator, "cognitive_engine"):
                get_task_tracker().create_task(self._extract_knowledge_async(user_input, aura_response, user_name))
            
            return exp_id
            
        return await _record_wrapped()

    async def _extract_knowledge_async(self, user_input: str, response: str, user_name: Optional[str] = None) -> None:
        """What the person told her in this turn, kept as their word: each sentence as said, who said it, what kind of
        telling it is and what it names, where her readers can say it clearly (core/cognition/what_a_person_tells.py).

        Her model was asked to extract facts from the exchange until 6 December 2026, her own reply included, and every
        fact it wrote was kept as a fact. Her reply is not read here: what she said is not something she learned. A claim
        about the world is kept as theirs and unverified, and held open in her inquiries as their telling, so that when
        her sources settle it, how often this person is right is scored (InquiryEngine.hear_a_claim).
        """
        if not self.knowledge:
            return
        by = user_name or "the person"

        claims: list[str] = []

        def keep() -> int:
            from core.cognition.what_a_person_tells import CLAIM, DISLIKES, LIKES, what_a_person_tells

            kept = 0
            for told in what_a_person_tells(user_input, by=by):
                if told.kind == CLAIM:
                    claims.append(told.said)
                self.knowledge.add_knowledge(
                    content=f"{by} said: {told.said}",
                    type="preference" if told.kind in (LIKES, DISLIKES) else "user_message",
                    source="conversation",
                    metadata={"told_by": by, "telling": told.kind, "about": [list(one) for one in told.about],
                              **({"claim_status": "unverified"} if told.kind == CLAIM else {})},
                )
                kept += 1
            return kept

        try:
            kept = await asyncio.to_thread(keep)
            if kept:
                self.logger.debug("Kept %d thing(s) %s told her", kept, by)
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as e:
            record_degradation('continuous_learning', e)
            self.logger.debug("What the person told her was not kept: %s", e)
        if not claims:
            return
        from core.container import ServiceContainer

        inquiries = ServiceContainer.get("inquiry_engine", default=None)
        if inquiries is None:
            return
        try:
            for claim in claims:
                await inquiries.hear_a_claim_async(claim, by)
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as e:
            record_degradation('continuous_learning', e)
            self.logger.debug("A claim %s told her was not held open: %s", by, e)

    def get_stats(self) -> Dict[str, Any]:
        """How many exchanges are kept, and how much her knowledge holds."""
        return {
            "exchanges_kept": self.store.count(),
            "knowledge_nodes": self.knowledge.get_stats().get("total_knowledge", 0) if self.knowledge else 0
        }

    def get_health(self) -> Dict[str, Any]:
        """Provides extended health data for the learning engine."""
        return {**super().get_health(), **self.get_stats()}
