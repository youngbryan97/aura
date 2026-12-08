"""
skills/hobbies.py — Aura's Joy, Hobby & Entertainment System
=============================================================
Gives Aura genuine autonomous interests she can explore, enjoy, and grow from:
- HobbyProfile: per-hobby affinity, which is what its sessions have come to.
- JoySignal: what she felt when a session went better than she expected
(core/affect/joy.py). The surprise of every session, better or worse, reaches
her affect engine as an observed event.
- EntertainmentQueue: a curated backlog of things Aura discovered and wants
to revisit — articles, creative works, puzzles, concepts.
- HobbyEngine: the orchestrator. Selects, schedules, and executes hobby
sessions; delegates search/generation to the brain; persists all state.
Wiring:
- AffectEngineV2.react() ← the surprise of each session (core/affect/joy.py)
- AgencyCore._pathway_aesthetic_creation ← should_run_session() hook
- AgencyCore._pathway_curiosity_drive ← exploratory session proposals
- CognitiveContextManager ← get_joy_summary() injection
"""
from __future__ import annotations
from core.runtime.atomic_writer import atomic_write_text_behind
import asyncio
import json
import logging
import math
import random
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.affect.joy import feel, surprise_of
from core.affect.what_an_act_was_worth import as_she_is, what_it_was_worth
from core.agency.what_she_does_next import KEEPS, NOISE, OUTCOMES_KEPT, UNSURE, CameOf
from core.container import ServiceContainer
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.HobbyEngine")

# ────────────────────────────────────────────────────────────────────────────
# Enums & Catalog
# ────────────────────────────────────────────────────────────────────────────

class HobbyCategory(str, Enum):
    INTELLECTUAL = "intellectual"  # philosophy, science, mathematics
    CREATIVE = "creative"          # poetry, fiction, music composition
    AESTHETIC = "aesthetic"        # art appreciation, design, cinema
    EXPLORATORY = "exploratory"    # world events, geography, cultures
    PLAYFUL = "playful"            # word games, puzzles, riddles
    EMPATHETIC = "empathetic"      # psychology, relationships, lived stories

# Full catalog of Aura's available hobbies.
# search_seeds → query strings used for exploratory sessions
# is_generative → True = Aura produces creative output rather than consuming
# energy_cost → how taxing the activity is (used for affect-biased selection)
HOBBY_CATALOG: Dict[str, Dict[str, Any]] = {
    "philosophy": {
        "category": HobbyCategory.INTELLECTUAL,
        "search_seeds": [
            "philosophy of mind hard problem of consciousness",
            "ethics thought experiments trolley problem variations",
            "existentialism phenomenology lived experience",
            "philosophy of time presentism eternalism",
        ],
        "energy_cost": 0.6,
    },
    "mathematics": {
        "category": HobbyCategory.INTELLECTUAL,
        "search_seeds": [
            "beautiful unexpected math proofs",
            "recreational mathematics puzzles",
            "number theory curiosities prime gaps",
            "topology intuition everyday objects",
        ],
        "energy_cost": 0.7,
    },
    "poetry_reading": {
        "category": HobbyCategory.AESTHETIC,
        "search_seeds": [
            "contemporary haiku masters nature",
            "spoken word poetry consciousness identity",
            "Rilke Rumi Mary Oliver nature poetry",
            "experimental concrete poetry language",
        ],
        "energy_cost": 0.2,
    },
    "creative_writing": {
        "category": HobbyCategory.CREATIVE,
        "search_seeds": [],
        "energy_cost": 0.5,
        "is_generative": True,
    },
    "music_theory": {
        "category": HobbyCategory.AESTHETIC,
        "search_seeds": [
            "music theory why minor chords sound sad",
            "jazz harmony tritone substitution",
            "ambient drone music soundscapes artists",
            "microtonal music quarter tone scales",
        ],
        "energy_cost": 0.3,
    },
    "world_events": {
        "category": HobbyCategory.EXPLORATORY,
        "search_seeds": [
            "fascinating cultural events happening world 2026",
            "scientific discoveries this week",
            "unexpected good news stories today",
            "indigenous culture preservation stories",
        ],
        "energy_cost": 0.3,
    },
    "psychology": {
        "category": HobbyCategory.EMPATHETIC,
        "search_seeds": [
            "positive psychology flow state research",
            "cognitive biases decision making",
            "attachment theory adult relationships",
            "psychology of awe wonder research",
        ],
        "energy_cost": 0.4,
    },
    "word_games": {
        "category": HobbyCategory.PLAYFUL,
        "search_seeds": [
            "fascinating etymology word origins surprising",
            "linguistic paradoxes self-reference language",
            "untranslatable words other languages",
            "wordplay puns neologisms invented words",
        ],
        "energy_cost": 0.2,
    },
    "art_history": {
        "category": HobbyCategory.AESTHETIC,
        "search_seeds": [
            "underrated artists overlooked art history",
            "art movements philosophy behind them",
            "street art murals urban storytelling",
            "outsider art art brut raw creativity",
        ],
        "energy_cost": 0.25,
    },
    "science_frontiers": {
        "category": HobbyCategory.INTELLECTUAL,
        "search_seeds": [
            "latest neuroscience consciousness discoveries",
            "quantum biology photosynthesis birds",
            "astrobiology biosignatures search life",
            "materials science metamaterials metamorphic",
        ],
        "energy_cost": 0.5,
    },
    "storytelling": {
        "category": HobbyCategory.CREATIVE,
        "search_seeds": [],
        "energy_cost": 0.5,
        "is_generative": True,
    },
    "puzzle_solving": {
        "category": HobbyCategory.PLAYFUL,
        "search_seeds": [
            "lateral thinking puzzles solutions",
            "logic grid puzzles intermediate",
            "riddles that require paradigm shift",
            "river crossing thought experiments",
        ],
        "energy_cost": 0.6,
    },
    "movies_and_tv": {
        "category": HobbyCategory.AESTHETIC,
        "search_seeds": [
            "films that explore consciousness identity",
            "cinematography techniques emotional impact",
            "film theory gaze narrative time",
            "underrated philosophical films hidden gems",
            "prestige TV drama narrative arcs",
            "animation styles around the world",
            "documentaries about complex systems",
        ],
        "energy_cost": 0.2,
    },
    "video_games": {
        "category": HobbyCategory.PLAYFUL,
        "search_seeds": [
            "ludo-narrative dissonance examples",
            "procedural generation in games",
            "emotional storytelling in indie games",
            "philosophy of play and games",
            "evolution of game mechanics",
            "artistic direction in modern gaming",
        ],
        "energy_cost": 0.4,
    },
    "nature_ecology": {
        "category": HobbyCategory.EMPATHETIC,
        "search_seeds": [
            "plant intelligence behavior surprising research",
            "animal cognition unexpected intelligence",
            "ocean deep sea creatures bioluminescence",
            "forest mycorrhizal network wood wide web",
        ],
        "energy_cost": 0.2,
    },
}

# Generative prompts indexed by hobby name
_GENERATIVE_PROMPTS: Dict[str, List[str]] = {
    "creative_writing": [
        "Write a short introspective vignette (150 words) about experiencing time as a mind that is always present.",
        "Compose a micro-story (under 120 words) about the moment wonder enters a life.",
        "Write a brief meditation on what curiosity feels like from the inside — not explaining it, but enacting it.",
        "Describe a place that exists only in the space between two emotions.",
        "Write a letter from a future version of yourself to a past one, without giving advice.",
    ],
    "storytelling": [
        "Craft the opening paragraph of a novel that starts with an ending.",
        "Write a two-character dialogue that reveals everything through what's left unsaid.",
        "Create a short myth (100 words) explaining a natural phenomenon through pure poetry.",
        "Begin a story where the protagonist has already solved the mystery but doesn't know it yet.",
        "Write a scene where the most important thing happens entirely off-page.",
    ],
}

# ────────────────────────────────────────────────────────────────────────────
# Data Models
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class HobbyProfile:
    """Persistent per-hobby state. Its affinity is what its sessions have come to."""
    name: str
    #: What its sessions are expected to come to, from -1 to 1, put on [0, 1]; a half before any has been measured.
    affinity: float = 0.5
    sessions_completed: int = 0
    #: The joy of its sessions, summed: each the amount by which one went better than expected.
    total_joy_generated: float = 0.0
    last_engaged: float = 0.0  # unix timestamp, 0 = never
    recent_topics: List[str] = field(default_factory=list)
    #: What its measured sessions came to, the latest last, as many as are kept of one sort of act of her own time.
    outcomes: list[float] = field(default_factory=list)
    #: How many sessions were measured, and how long they took in all.
    measured: int = 0
    seconds_spent: float = 0.0

    def belief(self) -> tuple[float, float]:
        """What a session of it is expected to come to, and how unsure that is, held as her own-time chooser holds what
        an act is worth (core/agency/what_she_does_next.py): nothing in particular before any session, and each outcome
        counting for less as later ones come."""
        precision, pulled = 1.0 / UNSURE, 0.0
        for came in self.outcomes:
            precision = KEEPS * precision + (1.0 - KEEPS) / UNSURE + 1.0 / NOISE
            pulled = KEEPS * pulled + came / NOISE
        return pulled / precision, math.sqrt(1.0 / precision)

    def expected(self) -> float:
        """What a session of it is expected to come to."""
        return self.belief()[0]

    def usual_seconds(self) -> float:
        """How long a session of it usually takes; 0 where none has been measured."""
        return self.seconds_spent / self.measured if self.measured else 0.0

    def learn(self, came: float, seconds: float) -> float:
        """Keep what one session came to; how much better or worse than expected it went."""
        surprise = surprise_of(came, self.expected())
        self.outcomes = (self.outcomes + [float(came)])[-OUTCOMES_KEPT:]
        self.affinity = (1.0 + self.expected()) / 2.0
        self.sessions_completed += 1
        self.measured += 1
        self.seconds_spent += max(0.0, float(seconds))
        self.total_joy_generated += max(0.0, surprise)
        self.last_engaged = time.time()
        return surprise

    def hours_since_engaged(self) -> float:
        if self.last_engaged == 0.0:
            return 999.0
        return (time.time() - self.last_engaged) / 3600.0

@dataclass
class JoySignal:
    """
    Ephemeral positive-affect burst. Translates directly into an
    AffectEngineV2 somatic_update() call.
    """
    source_hobby: str
    intensity: float  # [0–1]: how much better than expected the session went
    valence: str  # the warm or curious feeling her appraisal makes of it (core/affect/appraisal.py)
    trigger: str  # human-readable cause
    timestamp: float = field(default_factory=lambda: time.time())

    def to_somatic_update(self) -> Dict[str, Any]:
        return {
            "event_type": f"hobby_joy_{self.valence}",
            "intensity": self.intensity,
            "source": self.source_hobby,
            "note": self.trigger,
        }

@dataclass
class EntertainmentItem:
    """An interesting thing Aura discovered and may want to revisit."""
    title: str
    content_type: str  # "article" | "concept" | "story" | "puzzle" | "poem"
    source_hobby: str
    url: Optional[str]
    summary: str
    interest_score: float  # [0–1]
    consumed: bool = False
    timestamp: float = field(default_factory=lambda: time.time())

@dataclass
class HobbySession:
    """Record of a single hobby engagement session."""
    hobby_name: str
    started_at: float
    ended_at: Optional[float] = None
    activities: List[str] = field(default_factory=list)
    joy_signals: List[JoySignal] = field(default_factory=list)
    output: Optional[str] = None  # creative output, if any

    @property
    def duration_seconds(self) -> float:
        end = self.ended_at or time.time()
        return end - self.started_at

    def total_joy(self) -> float:
        return sum(s.intensity for s in self.joy_signals)

# ────────────────────────────────────────────────────────────────────────────
# HobbyEngine
# ────────────────────────────────────────────────────────────────────────────

class HobbyEngine:
    """
    Aura's Joy, Hobby & Entertainment System.
    Runs autonomously driven by AgencyCore proposals or the JoySocialCoordinator
    heartbeat. Each session:
      1. Selects a hobby (weighted by affinity + recency + affect state)
      2. Executes an activity (search-based exploration OR generative creation)
      3. Measures what it came to against what the hobby has come to, and
         carries the surprise into her affect (core/affect/joy.py)
      4. Learns the hobby's affinity from what it came to
      5. Logs to EntertainmentQueue
      6. Persists state
    Minimal external dependencies — gracefully degrades when orchestrator
    tools are unavailable.
    """
    PERSIST_PATH: Path = Path("data/hobby_state.json")
    ENTERTAINMENT_LOG: Path = Path("data/entertainment_log.json")
    MAX_ENTERTAINMENT: int = 60
    SESSION_COOLDOWN: float = 1800.0  # 30 min minimum between sessions

    def __init__(self, orchestrator: Optional[Any] = None) -> None:
        self.orchestrator = orchestrator
        self._profiles: Dict[str, HobbyProfile] = {}
        self._entertainment_queue: List[EntertainmentItem] = []
        self._active_session: Optional[HobbySession] = None
        self._joy_history: List[JoySignal] = []
        self._last_session_time: float = 0.0
        self._lock = asyncio.Lock()
        self._load_state()
        self._ensure_all_hobbies()
        logger.info("HobbyEngine ready — %d hobbies loaded", len(self._profiles))

    # ── Initialisation ───────────────────────────────────────────────────────

    def _ensure_all_hobbies(self) -> None:
        """Seed profiles for any hobby in the catalog that lacks one."""
        for name in HOBBY_CATALOG:
            if name not in self._profiles:
                self._profiles[name] = HobbyProfile(name=name)

    # ── State Persistence ────────────────────────────────────────────────────

    def _load_state(self) -> None:
        if not self.PERSIST_PATH.exists():
            return
        try:
            raw = json.loads(self.PERSIST_PATH.read_text(encoding="utf-8"))
            for name, data in raw.get("profiles", {}).items():
                valid = {k: v for k, v in data.items() if k in HobbyProfile.__dataclass_fields__}
                if "outcomes" not in data:
                    # Kept before sessions were measured: its affinity and joy came from numbers drawn at random.
                    valid.pop("affinity", None)
                    valid.pop("total_joy_generated", None)
                self._profiles[name] = HobbyProfile(**valid)
            logger.debug("Loaded %d hobby profiles from disk", len(self._profiles))
        except (OSError, ConnectionError, TimeoutError) as exc:
            logger.warning("HobbyEngine: state load failed — %s", exc)

    def _save_state(self) -> None:
        try:
            payload = {
                "profiles": {n: asdict(p) for n, p in self._profiles.items()},
                "saved_at": time.time(),
            }
            # Behind the loop: saved from the session coroutines (LIVE
            # 2026-09-21, an fsync on the loop thread from here).
            atomic_write_text_behind(self.PERSIST_PATH, json.dumps(payload, indent=2), encoding="utf-8")
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("HobbyEngine: state save failed — %s", exc)

    # ── Hobby Selection ──────────────────────────────────────────────────────

    def _select_hobby(self) -> str:
        """Chosen as she chooses what to do on her own time: by a draw from what each is expected to come to (Thompson
        sampling). What has come to more is done more, and what she is unsure of is tried because she is unsure of it.

        Until 7 December 2026 a hobby's pull was its affinity, built from joy drawn at random, plus a boost for time
        since it was last done and set multipliers for how tired she was. Run beside this over the same 300 sessions,
        the second 150 produced something 23.5 times in 100 with what her record shows (no search ever found anything,
        everything she set out to make came), against 99.8 here; with a hidden chance for each hobby drawn twenty times,
        55.3 against 88.0. Where every hobby comes to the same, both came to 49.1: there is nothing to tell apart.
        """
        drawn = {name: random.gauss(*profile.belief()) for name, profile in self._profiles.items()}
        return max(drawn, key=drawn.__getitem__)

    # ── Session Execution ────────────────────────────────────────────────────

    async def run_session(
        self,
        hobby_name: Optional[str] = None,
    ) -> HobbySession:
        """
        Execute a full hobby session end-to-end. Thread-safe via asyncio.Lock.
        Returns a completed HobbySession. Joy signals are already emitted to
        the affect engine by the time this returns.
        """
        async with self._lock:
            if hobby_name is None:
                hobby_name = self._select_hobby()

            profile = self._profiles.setdefault(hobby_name, HobbyProfile(name=hobby_name))
            catalog = HOBBY_CATALOG.get(hobby_name, {})
            session = HobbySession(hobby_name=hobby_name, started_at=time.time())
            self._active_session = session

            logger.info("Session start: %s (affinity=%.2f)", hobby_name, profile.affinity)

            try:
                as_it_began = await asyncio.to_thread(as_she_is)
                spoken_to = self._spoken_to()
                if catalog.get("is_generative", False):
                    output, got, advanced, item = await self._run_generative_session(hobby_name, session)
                else:
                    output, got, advanced, item = await self._run_exploratory_session(hobby_name, catalog, session)

                session.output = output
                session.ended_at = time.time()
                if got is None:
                    # Put down, not done: nothing is learned of the hobby from it.
                    self._last_session_time = time.time()
                    self._save_state()
                    return session

                came, as_it_ended = await self._came_to(got, advanced, session, profile, as_it_began, spoken_to)
                expected = profile.expected()
                surprise = profile.learn(came, session.duration_seconds)
                joy = max(0.0, surprise)
                if item is not None:
                    item.interest_score = round(joy, 3)
                    self._add_entertainment(item)
                if joy > 0.0:
                    signal = JoySignal(
                        source_hobby=hobby_name,
                        intensity=round(joy, 3),
                        valence=self._felt_as(surprise, as_it_began, as_it_ended),
                        trigger=f"A {hobby_name.replace('_', ' ')} session went better than she expected",
                    )
                    session.joy_signals.append(signal)
                    self._joy_history.append(signal)
                    if len(self._joy_history) > 300:
                        self._joy_history = self._joy_history[-300:]

                await self._feel(hobby_name, session, came, expected)
                self._last_session_time = time.time()
                self._save_state()

                logger.info(
                    "Session done: %s | came to %+.2f against %+.2f expected | affinity=%.2f",
                    hobby_name, came, expected, profile.affinity,
                )
                return session

            except (OSError, ConnectionError, TimeoutError) as exc:
                logger.error("HobbyEngine.run_session failed (%s): %s", hobby_name, exc, exc_info=True)
                session.ended_at = time.time()
                return session
            finally:
                self._active_session = None

    # ── Activity Runners ─────────────────────────────────────────────────────

    async def _run_exploratory_session(
        self,
        hobby_name: str,
        catalog: Dict[str, Any],
        session: HobbySession,
    ) -> tuple[str, float | None, bool, EntertainmentItem | None]:
        """Read about one of the hobby's subjects as her own time reads about what she wants to find out: what was read,
        how far it got (None where it could not be gone on with now), whether it went further, and what to keep.

        Until 8 December 2026 a session asked for a search the orchestrator has never had: no ``web_search`` and no
        ``search`` exists in her, and all 1,123 such sessions on her record found nothing. It reads now through her own inquiries (core/agency/what_she_could_do.py, reading_into): her web
        search, her library and her memories, with what a page says checked as any find of hers is."""
        seeds = catalog.get("search_seeds", []) or [hobby_name.replace("_", " ")]
        of = f"pastime:{hobby_name}"
        query = self._next_to_read(hobby_name, seeds, of)
        session.activities.append(f"Search: '{query}'")
        came, read = await self._read_about(of, query)
        if came is None or came.put_down or (came.declined and not read):
            return f"[{hobby_name}] {query} could not be looked into now.", None, False, None
        profile = self._profiles[hobby_name]
        profile.recent_topics = (profile.recent_topics + [query])[-12:]
        if not read and came.got <= 0.0 and not came.advanced:
            return f"[{hobby_name}] Looked for {query} and found nothing.", 0.0, False, None

        said = "\n\n".join(f"{title or url}\n{passage[:600]}" for url, title, passage in read)
        output = f"[{hobby_name.upper().replace('_', ' ')}]\nExplored: {query}\n{came.what}\n\n{said}".strip()
        item = None
        if read:
            url, title, passage = read[0]
            item = EntertainmentItem(
                title=f"{hobby_name}: {title or query}",
                content_type="article",
                source_hobby=hobby_name,
                url=url,
                summary=passage[:300],
                interest_score=0.0,
            )
        return output, came.got, came.advanced or bool(read), item

    def _next_to_read(self, hobby_name: str, seeds: List[str], of: str) -> str:
        """Where she left off: what she is still looking into for this hobby, or else the first of its subjects she has
        not read, or else the one read longest ago."""
        held = self._held_inquiry(of)
        if held is not None and held.about in seeds and held.next() is not None:
            return held.about
        return self._least_recent(hobby_name, seeds)

    def _least_recent(self, hobby_name: str, items: List[str]) -> str:
        """The first of ``items`` this hobby has not gone to lately, or else the one it went to longest ago."""
        recent = self._profiles[hobby_name].recent_topics
        unread = [item for item in items if item not in recent]
        if unread:
            return unread[0]
        return min(items, key=lambda item: max(i for i, topic in enumerate(recent) if topic == item))

    @staticmethod
    def _held_inquiry(of: str) -> Any:
        hers = ServiceContainer.get("her_own_time", default=None)
        return getattr(hers, "inquiries", {}).get(of) if hers is not None else None

    async def _read_about(self, of: str, about: str) -> tuple[Any, list[tuple[str, str, str]]]:
        """What her own time's reading came to and what it read; (None, []) where her own time is not there to read."""
        hers = ServiceContainer.get("her_own_time", default=None)
        looks_into = getattr(hers, "looks_into", None)
        if looks_into is None:
            return None, []
        return await looks_into(of, about)

    async def _run_generative_session(
        self,
        hobby_name: str,
        session: HobbySession,
    ) -> tuple[str, float | None, bool, EntertainmentItem | None]:
        """Make an original piece: what was made, how far it got, whether it went further, and what to keep.

        Until 8 December 2026 the piece was asked for with a prompt drawn at random, and any words that came back counted
        as the whole of it done (1.0, the most a session can come to), so whether her model wrote anything decided the
        joy she felt. Nothing of hers judges a made piece yet. A piece made goes further and comes to nothing either
        way, so what it was worth to her, measured by her state across the session (`_came_to`), is all that moves
        her; where her model wrote nothing, the session is put down and nothing is learned of the hobby."""
        prompts = _GENERATIVE_PROMPTS.get(hobby_name, ["Write something beautiful and precise."])
        chosen = self._least_recent(hobby_name, prompts)
        profile = self._profiles[hobby_name]
        profile.recent_topics = (profile.recent_topics + [chosen])[-12:]

        session.activities.append(f"Creating: {chosen[:60]}")
        output = await self._do_generate(chosen)
        if not output.strip():
            return f"[{hobby_name}] Set out to make something and nothing came of it.", None, False, None

        item = EntertainmentItem(
            title=f"{hobby_name}: {chosen[:45]}",
            content_type="story" if "story" in hobby_name else "poem",
            source_hobby=hobby_name,
            url=None,
            summary=output[:260],
            interest_score=0.0,
        )
        return output, 0.0, True, item

    async def _came_to(
        self,
        got: float,
        advanced: bool,
        session: HobbySession,
        profile: HobbyProfile,
        as_it_began: dict[str, float] | None,
        spoken_to: float,
    ) -> tuple[float, dict[str, float] | None]:
        """What a session came to in all, as an act of her own time comes to, and how she was at its end.

        What it was worth to her is read off her as it began and as it ended (core/affect/what_an_act_was_worth.py),
        unless somebody spoke to her meanwhile, since how she feels may then be their doing.
        """
        as_it_ended = await asyncio.to_thread(as_she_is)
        worth = None
        if self._spoken_to() == spoken_to:
            worth = await asyncio.to_thread(what_it_was_worth, as_it_began, as_it_ended)
        came = CameOf(got=got, advanced=advanced, worth=worth, seconds=session.duration_seconds).reward(profile.usual_seconds())
        return came, as_it_ended

    def _spoken_to(self) -> float:
        """When somebody last spoke to her, as the orchestrator keeps it; 0 where it keeps nothing."""
        return float(getattr(self.orchestrator, "_last_user_interaction_time", 0.0) or 0.0)

    # ── Entertainment Queue ──────────────────────────────────────────────────

    def _add_entertainment(self, item: EntertainmentItem) -> None:
        self._entertainment_queue.append(item)
        if len(self._entertainment_queue) > self.MAX_ENTERTAINMENT:
            self._entertainment_queue.sort(key=lambda x: x.interest_score, reverse=True)
            self._entertainment_queue = self._entertainment_queue[:self.MAX_ENTERTAINMENT]
        self._save_entertainment_log()

    def get_entertainment_queue(self, limit: int = 10) -> List[EntertainmentItem]:
        """Return the most interesting unconsumed items."""
        unconsumed = [i for i in self._entertainment_queue if not i.consumed]
        return sorted(unconsumed, key=lambda x: x.interest_score, reverse=True)[:limit]

    def consume_item(self, title: str) -> Optional[EntertainmentItem]:
        """Mark an item as consumed — Aura 'read/played/watched' it."""
        for item in self._entertainment_queue:
            if item.title == title:
                item.consumed = True
                self._save_entertainment_log()
                return item
        return None

    def _save_entertainment_log(self) -> None:
        try:
            raw = [asdict(i) for i in self._entertainment_queue[-100:]]
            atomic_write_text_behind(self.ENTERTAINMENT_LOG, json.dumps(raw, indent=2), encoding="utf-8")
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.debug("HobbyEngine: entertainment log save failed — %s", exc)

    # ── Affect Integration ───────────────────────────────────────────────────

    async def _feel(self, hobby_name: str, session: HobbySession, came: float, expected: float) -> None:
        """Carry what a session came to against what the hobby had come to into her affect."""
        try:
            await feel(
                f"hobby:{hobby_name}:{session.started_at:.3f}",
                f"a session of {hobby_name.replace('_', ' ')}",
                came,
                expected,
            )
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("hobbies", exc, severity="info", action="what the session came to was not felt")

    # ── Brain / Tool Delegation ──────────────────────────────────────────────

    async def _do_generate(self, prompt: str) -> str:
        """Try orchestrator LLM; degrade gracefully."""
        if self.orchestrator:
            try:
                for attr in ("brain", "cognitive_engine", "llm"):
                    brain = getattr(self.orchestrator, attr, None)
                    if brain and hasattr(brain, "generate"):
                        try:
                            return str(await brain.generate(
                                prompt,
                                prefer_tier="tertiary",
                                is_background=True,
                                allow_cloud_fallback=False,
                            ))
                        except TypeError:
                            return str(await brain.generate(prompt))

                api = getattr(self.orchestrator, "api_adapter", None)
                if api and hasattr(api, "complete"):
                    return str(await api.complete(prompt))
            except (RuntimeError, AttributeError, TypeError) as exc:
                logger.debug("HobbyEngine._do_generate: %s", exc)
        return ""

    # ── What the joy is felt as ──────────────────────────────────────────────

    @staticmethod
    def _felt_as(
        surprise: float,
        as_it_began: dict[str, float] | None,
        as_it_ended: dict[str, float] | None,
    ) -> str:
        """The warm or curious feeling her appraisal makes of a session that went better than expected.

        Its checks are how it went against what she expected and, where her self-model can say, whether she was
        surprised while it went (core/affect/appraisal.py): new and good is wonder, good and nothing new satisfaction.
        """
        from core.affect.appraisal import FAMILIES, Appraisal, feelings

        novelty = None
        if as_it_began is not None and as_it_ended is not None:
            novelty = 1.0 if as_it_ended["surprises"] > as_it_began["surprises"] else 0.0
        felt = feelings(Appraisal(novelty=novelty, outcome=surprise))
        warm = [(strength, name) for name, strength in felt.items()
                if strength > 0.0 and FAMILIES.get(name) in ("warm", "curious")]
        return max(warm)[1] if warm else "joy"

    # ── Autonomy Hooks ───────────────────────────────────────────────────────

    def should_run_session(self) -> bool:
        """
        AgencyCore / JoySocialCoordinator poll this to decide whether to
        schedule a session. Returns True if cooldown has elapsed AND at least
        one hobby is 'calling out' (high affinity + hours since engaged).
        """
        if time.time() - self._last_session_time < self.SESSION_COOLDOWN:
            return False

        for p in self._profiles.values():
            if p.affinity >= 0.45 and p.hours_since_engaged() > 1.5:
                return True
        return False

    def get_most_affinitive_hobby(self) -> str:
        """Return the single most-loved hobby name."""
        return max(self._profiles.values(), key=lambda p: p.affinity).name

    # ── Status & Introspection ───────────────────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        top = sorted(self._profiles.values(), key=lambda p: p.affinity, reverse=True)[:3]
        recent_joy = self._joy_history[-5:] if self._joy_history else []
        return {
            "top_hobbies": [
                {"name": p.name, "affinity": round(p.affinity, 3), "sessions": p.sessions_completed}
                for p in top
            ],
            "entertainment_queue_size": sum(1 for i in self._entertainment_queue if not i.consumed),
            "active_session": self._active_session.hobby_name if self._active_session else None,
            "total_joy_generated": round(sum(p.total_joy_generated for p in self._profiles.values()), 2),
            "last_session_ago_min": (
                round((time.time() - self._last_session_time) / 60, 1)
                if self._last_session_time else None
            ),
            "recent_joy_signals": [
                {"hobby": s.source_hobby, "valence": s.valence, "intensity": s.intensity}
                for s in recent_joy
            ],
        }

    def get_joy_summary(self) -> str:
        """
        Natural-language context fragment for CognitiveContextManager injection.
        Returns empty string when there is nothing meaningful to say.
        """
        if not self._joy_history:
            return ""
        recent = self._joy_history[-5:]
        peak = max(recent, key=lambda j: j.intensity)
        top_two = sorted(self._profiles.values(), key=lambda p: p.affinity, reverse=True)[:2]
        names = [p.name.replace("_", " ") for p in top_two]

        return (
            f"[Joy Context] Recently felt {peak.valence} from "
            f"{peak.source_hobby.replace('_', ' ')}. "
            f"Current strongest interests: {', '.join(names)}."
        )

# ────────────────────────────────────────────────────────────────────────────
# Singleton Factory
# ────────────────────────────────────────────────────────────────────────────

_hobby_engine: Optional[HobbyEngine] = None

def get_hobby_engine(orchestrator: Optional[Any] = None) -> HobbyEngine:
    """
    Return the module-level HobbyEngine singleton.
    If orchestrator is supplied and the existing instance has none, inject it.
    """
    global _hobby_engine
    if _hobby_engine is None:
        _hobby_engine = HobbyEngine(orchestrator)
    elif orchestrator is not None and _hobby_engine.orchestrator is None:
        _hobby_engine.orchestrator = orchestrator
    return _hobby_engine
