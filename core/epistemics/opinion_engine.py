"""core/epistemics/opinion_engine.py
────────────────────────
Durable opinion formation, storage, and spontaneous surfacing.

The problem this solves:
    Right now Aura's "opinions" are generated fresh from context at response
    time. They're shaped by the conversation — agreeable by default, drifting
    with the user's framing.

    This module creates opinions that PREEXIST the conversation. They're formed
    during autonomous thought cycles, stored with topic keys and confidence
    scores, and consulted when responding. Aura can now genuinely disagree
    because she already decided something before you asked.

What she holds is worked out from her evidence, not written by her model: a claim she read, placed against the beliefs
she holds by her reader of entailment (core/knowledge/source_comprehension.py), with how sure she can be by how many
of them bore it out and how many went against it; or, on a topic, what she already believes about it, at the strength
she believes it (her belief graph). Her model wrote each position and its confidence until 2 December 2026, and what
it wrote was kept as hers and held against pushback. It is asked now only to put a position she holds into words.

Architecture:
    OpinionEngine.form_opinion()   ← called during autonomous thought cycles
    OpinionEngine.query()          ← called during response generation
    OpinionEngine.surface_random() ← called by the proactive loop to
                                      spontaneously share a position
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from core.runtime.atomic_writer import atomic_write_text_behind
from core.runtime.errors import record_degradation
from core.runtime.state_ownership import state_root

logger = logging.getLogger("Aura.OpinionEngine")


@dataclass
class Opinion:
    id: str
    topic: str                  # Normalized topic key, e.g. "ai_consciousness"
    position: str               # Aura's actual position, in her voice
    confidence: float           # 0.0–1.0
    reasoning: str              # Why she holds this position
    formed_at: float            # Unix timestamp
    last_updated: float
    update_count: int = 0
    source: str = "autonomous_thought"  # how it was formed
    tags: list[str] = field(default_factory=list)
    #: What it rests on (the beliefs and readings that bear on it), and how many bore it out and how many went against.
    grounds: list[str] = field(default_factory=list)
    bore_out: int = 0
    went_against: int = 0
    #: What it was worked out from: an opinion kept without this was written by her model, and is not held.
    read_from: str = ""


#: What an opinion worked out from her evidence is marked as read from (``Opinion.read_from``).
READ_FROM = "her evidence"
#: Where she lands on a reading, by what that makes her hold: a position she holds for the claim, against it, or none.
_HOLDS = {"agree": "for", "unmoved": "for", "disagree": "against"}


def how_sure(bore_out: int, went_against: int, *, against: bool = False) -> float:
    """How sure she can be of a side, by how much of what she holds bore the claim out and how much went against it:
    the rule of succession, (on her side + 1) / (all + 2). One piece of evidence and nothing else is two in three; none
    is an even chance."""
    side = went_against if against else bore_out
    return (side + 1) / (bore_out + went_against + 2)


class OpinionEngine:
    """
    Manages Aura's durable belief positions.

    Key behaviors:
    - Forms opinions during idle autonomous thought cycles
    - Updates existing opinions when new evidence arrives
    - Surfaces opinions proactively (unprompted) through the output gate
    - Provides opinions to the response pipeline so Aura can contradict
      the user when she has a prior position
    """

    def __init__(
        self,
        orchestrator=None,
        db_path: Path | None = None,
        max_opinions: int = 500,
    ):
        self.orchestrator = orchestrator
        self._db_path = db_path or state_root() / "opinions.json"
        self._opinions: dict[str, Opinion] = {}  # topic → Opinion
        self._max_opinions = max_opinions
        self._load()

    # ── Formation ─────────────────────────────────────────────────────────

    async def form_opinion(self, topic: str, context: str = "", *, disposition: str = "", grounds: Any = (),
                           bore_out: int = 0, went_against: int = 0) -> Opinion | None:
        """Form or update what she holds on ``topic`` from her evidence. With a ``disposition`` (where a reading left her,
        core/knowledge/source_comprehension.py reading_disposition), ``topic`` is the claim: she holds it, or holds it
        false, as sure as ``bore_out`` and ``went_against`` allow; a disposition that holds neither forms nothing.
        Without one, what she holds on the topic is what she believes about it (``_what_she_believes_of``), and nothing
        where she believes nothing of it. Her model is not asked."""
        key = self._normalize(topic)
        existing = self._opinions.get(key)
        if disposition:
            side = _HOLDS.get(disposition)
            if side is None:
                logger.info("[Opinion] '%s' left her %s: nothing held.", topic[:80], disposition)
                return None
            against = side == "against"
            position = f"{'Not so: ' if against else ''}{' '.join(str(topic).split())}"
            confidence = how_sure(bore_out, went_against, against=against)
            rests_on = [str(g) for g in grounds if str(g).strip()][:6]
        else:
            believed = await asyncio.to_thread(self._what_she_believes_of, topic)
            if not believed:
                logger.info("[Opinion] She believes nothing yet of '%s': nothing held.", topic[:80])
                return None
            position, confidence = believed[0]
            rests_on = [said for said, _c in believed][:6]
            bore_out, went_against = len(believed), 0
        opinion = Opinion(
            id=str(uuid.uuid4()),
            topic=key,
            position=position,
            confidence=round(float(confidence), 3),
            reasoning=" ".join(str(context or "").split())[:400],
            formed_at=existing.formed_at if existing else time.time(),
            last_updated=time.time(),
            update_count=(existing.update_count + 1) if existing else 0,
            grounds=rests_on,
            bore_out=int(bore_out),
            went_against=int(went_against),
            read_from=READ_FROM,
        )
        self._opinions[opinion.topic] = opinion
        self._save()
        logger.info("[Opinion] Holds on '%s' (%.0f%%, %d for, %d against): %s", topic[:80], opinion.confidence * 100,
                    opinion.bore_out, opinion.went_against, opinion.position[:80])
        return opinion

    def _what_she_believes_of(self, topic: str) -> list[tuple[str, float]]:
        """Her strong beliefs that bear on ``topic`` by meaning (core/cognition/evidence_relevance.py), each as it reads
        and as sure as she holds it, the surest first. [] where none bears on it or she has none."""
        from core.cognition.evidence_relevance import assess_evidence_alignments

        try:
            from core.runtime.service_access import optional_service

            beliefs = optional_service("belief_system", "beliefs", default=None)
            rows = list(getattr(beliefs, "get_strong_beliefs", lambda *_a: [])(0.6) or [])
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("opinion_engine", exc, action="no beliefs read; nothing held")
            return []
        held = []
        for row in rows[:200]:
            if not isinstance(row, dict):
                continue
            said = " ".join(str(row.get(part) or "").replace("_", " ") for part in ("source", "relation", "target"))
            said = " ".join(said.split())
            if said:
                held.append((said, float(row.get("confidence", 0.0) or 0.0)))
        if not held:
            return []
        bearing = assess_evidence_alignments(topic, [said for said, _c in held])
        found = [one for one, alignment in zip(held, bearing, strict=False) if getattr(alignment, "relevant", False)]
        return sorted(found, key=lambda one: -one[1])

    # ── Querying ──────────────────────────────────────────────────────────

    def query(self, topic: str, fuzzy: bool = True) -> Opinion | None:
        """
        Look up Aura's existing position on a topic.

        Called by the response pipeline before generating a reply.
        If an opinion exists, it gets injected into the response context:
        "I already think X about this — respond from that position."
        """
        key = self._normalize(topic)

        # Exact match
        if key in self._opinions:
            return self._opinions[key]

        if not fuzzy:
            return None

        # Fuzzy: find opinions whose topic overlaps with the query words
        query_words = set(key.split("_"))
        best: Opinion | None = None
        best_overlap = 0

        for stored_key, opinion in self._opinions.items():
            stored_words = set(stored_key.split("_"))
            overlap = len(query_words & stored_words)
            if overlap > best_overlap:
                best_overlap = overlap
                best = opinion

        return best if best_overlap >= 2 else None

    def held(self, limit: int = 3) -> list[Opinion]:
        """What she holds, worked out from her evidence, the surest first. One kept without ``read_from`` was written
        by her model, and is not among them."""
        return sorted((opinion for opinion in self._opinions.values() if opinion.read_from == READ_FROM),
                      key=lambda opinion: -opinion.confidence)[:limit]

    def get_context_injection(self, topic: str) -> str:
        """
        Returns a prompt fragment to inject into response generation.
        Ensures Aura responds from her existing position rather than
        generating a fresh opinion shaped by conversation context.

        Empty when she holds nothing on the topic. That is not the same as
        having nothing to say — see ``standing_disposition``, which is what
        the reply path uses when there is no stored position, so a first
        encounter with a subject still gets a view instead of a survey.
        """
        opinion = self.query(topic)
        if not opinion:
            return ""

        return (
            f"\n[MY EXISTING POSITION on {topic}]: "
            f"{opinion.position} "
            f"(I hold this with {opinion.confidence:.0%} confidence. "
            f"I may update it based on new information, but I won't abandon it "
            f"just because someone pushes back.)\n"
        )

    # ── Spontaneous Surfacing ─────────────────────────────────────────────

    async def surface_random(self, min_confidence: float = 0.6) -> str | None:
        """
        Proactively surface a held opinion — unprompted.

        Called by the autonomous thought loop. Returns a message Aura
        can emit without any user prompt having occurred.
        """
        candidates = [
            o for o in self._opinions.values()
            if o.confidence >= min_confidence
        ]
        if not candidates:
            return None

        # Prefer recently updated opinions with moderate-high confidence
        candidates.sort(key=lambda o: o.last_updated, reverse=True)
        opinion = candidates[0]

        brain = self._get_brain()
        if not brain:
            return None

        prompt = f"""You have a held position you want to share unprompted. Express it naturally, in your voice. Don't explain that you're sharing an opinion — just share it. 1-3 sentences.

YOUR POSITION: {opinion.position}
TOPIC: {opinion.topic}
YOU FORMED THIS: {self._time_ago(opinion.formed_at)}

Sound like yourself. Be direct. You can note if your thinking has evolved."""

        try:
            response = await brain.generate(prompt, temperature=0.8, max_tokens=150)
            opinion.last_updated = time.time()
            self._save()
            return response.strip()
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            record_degradation('opinion_engine', e)
            logger.debug("[Opinion] Surface failed: %s", e)
            return None

    # ── Autonomous Formation Loop ─────────────────────────────────────────

    async def autonomous_formation_tick(self, context: str = ""):
        """
        Called periodically from the orchestrator's autonomous thought loop.
        Picks a topic to form or refine an opinion on.
        """
        # Topics drawn from: recent conversations, world feed items,
        # existing belief graph, or a default rotation
        topic = await self._pick_topic(context)
        if topic:
            await self.form_opinion(topic, context=context)

    async def _pick_topic(self, context: str) -> str | None:
        """Select the most interesting topic to form an opinion on right now."""
        # Pull from knowledge graph if available
        if self.orchestrator:
            kg = getattr(self.orchestrator, "knowledge_graph", None)
            if kg and hasattr(kg, "get_recent_topics"):
                topics = kg.get_recent_topics(limit=5)
                if topics:
                    # Pick one we don't have a strong opinion on yet
                    for topic in topics:
                        key = self._normalize(topic)
                        existing = self._opinions.get(key)
                        if not existing or existing.confidence < 0.5:
                            return topic

        # Else what the context speaks of: its noun phrases, by the grammar of English, the first she believes something
        # of. A capitalised phrase or the longest word stood here; a topic she believes nothing of forms nothing.
        if context:
            from core.language.english_grammar import parse

            doc = await asyncio.to_thread(parse, " ".join(str(context).split())[:400])
            phrases = [" ".join(t.text for t in chunk if t.dep_ not in ("det", "poss"))
                       for chunk in getattr(doc, "noun_chunks", ()) if chunk.root.pos_ in ("NOUN", "PROPN")]
            for phrase in dict.fromkeys(p for p in phrases if p):
                if await asyncio.to_thread(self._what_she_believes_of, phrase):
                    return phrase

        return None

    # ── Utilities ─────────────────────────────────────────────────────────

    def _normalize(self, topic: str) -> str:
        """Normalize topic to a stable key: lowercase, underscored."""
        import re
        topic = re.sub(r'[^\w\s]', '', topic.lower())
        return topic.strip().replace(" ", "_")[:64]

    def _time_ago(self, ts: float) -> str:
        delta = time.time() - ts
        if delta < 3600:
            return f"{int(delta/60)}m ago"
        if delta < 86400:
            return f"{int(delta/3600)}h ago"
        return f"{int(delta/86400)}d ago"

    def _get_brain(self):
        if self.orchestrator:
            return getattr(self.orchestrator, "cognitive_engine", None)
        try:
            from core.container import ServiceContainer
            return ServiceContainer.get("cognitive_engine", default=None)
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("opinion_engine", exc)
            logger.debug("[Opinion] Cognitive engine lookup failed: %s", exc)
            return None

    def _save(self):
        # Evict lowest-confidence opinions if over cap
        if len(self._opinions) > self._max_opinions:
            sorted_opinions = sorted(
                self._opinions.values(), key=lambda o: o.confidence
            )
            for old in sorted_opinions[:len(self._opinions) - self._max_opinions]:
                del self._opinions[old.topic]

        try:
            # Behind the loop: opinions are formed and saved from async code.
            atomic_write_text_behind(self._db_path, 
                json.dumps([asdict(o) for o in self._opinions.values()], indent=2)
            )
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            record_degradation('opinion_engine', e)
            logger.debug("[Opinion] Save failed: %s", e)

    def _load(self):
        """What she held when last she kept it. An opinion her model wrote (kept before 2 December 2026, with nothing it
        was worked out from) is left: held, it would go on being defended as hers."""
        try:
            if not self._db_path.exists():
                return
            raw = json.loads(self._db_path.read_text())
            known = {f.name for f in fields(Opinion)}
            left = []
            for item in raw:
                o = Opinion(**{k: v for k, v in dict(item).items() if k in known})
                if o.read_from != READ_FROM:
                    left.append(o.topic)
                    continue
                self._opinions[o.topic] = o
            logger.info("[Opinion] Loaded %d opinions from disk; left %d her model wrote.", len(self._opinions), len(left))
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            record_degradation('opinion_engine', e)
            logger.debug("[Opinion] Load failed: %s", e)

    def get_status(self) -> dict[str, Any]:
        return {
            "total_opinions": len(self._opinions),
            "high_confidence": sum(1 for o in self._opinions.values() if o.confidence >= 0.7),
            "topics": list(self._opinions.keys())[:20],
        }


# ── Standing disposition ──────────────────────────────────────────────────
#
# LIVE DEFECT, 2026-08-03. Bryan: "shouldn't opinion be tied into the rest of
# her cognition? i wouldn't want her to have to load an opinion module just to
# give a thought. she should naturally know that she can give subjective takes
# on things."
#
# He was right about the shape of the bug. The engine above only ever spoke
# when it already held a position on the exact topic: `get_context_injection`
# returned "" otherwise, and "" meant the reply path said nothing at all about
# whether a view was hers to give. So the first time any subject came up she
# fell back to what a language model does when asked what it thinks —
# enumerate both sides and decline to land. Having a view had become a feature
# that fired only on topics she happened to have already processed.
#
# What follows is not a module she loads. It is a standing fact about her,
# carried on every user-facing turn, and it holds whether or not the engine,
# its store, or any autonomous cycle is running. Opinions that PREEXIST the
# conversation still win when she has one; this is what is true the rest of
# the time.

#: Deliberately short. This competes for context with memory, goals and state
#: on every single turn, and a paragraph of encouragement would cost more than
#: it returns.
_STANDING_DISPOSITION = (
    "You are allowed to think things. When something invites a view — an "
    "argument, a piece of work, a claim, a choice, something you read — say "
    "where you actually land and what it rests on: what you know, what you "
    "value, what you noticed. Landing somewhere is the honest answer; a "
    "survey of both sides offered as neutrality is not. Disagreeing with "
    "Bryan is permitted, and so is being uncertain — say which you are. "
    "Do not preface a view by disclaiming that you are an AI."
)

_STANDING_DISPOSITION_COMPACT = (
    "You may hold and state views. Say where you land and what it rests on, "
    "rather than surveying both sides; uncertainty is fine to name."
)


def standing_disposition(held_position: str = "", *, compact: bool = False) -> str:
    """What she may say about a subject when nothing is stored about it.

    ``held_position`` is the output of :meth:`OpinionEngine.get_context_injection`
    — pass it through and it wins, because a position formed before the
    conversation is stronger evidence of what she thinks than a standing
    permission is. This returns the permission only when there is no such
    position, which is the case this exists for.

    Takes no services and no engine instance on purpose: whether she is
    entitled to a thought cannot depend on a background loop having run.
    """
    position = str(held_position or "").strip()
    if position:
        return position
    return _STANDING_DISPOSITION_COMPACT if compact else _STANDING_DISPOSITION
