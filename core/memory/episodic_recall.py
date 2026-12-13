"""The ways an episode is recalled.

Lifted whole out of `episodic_memory`. Every name taken from it is imported at
CALL time: that module imports this one to build the class, and a test that
patches a name on it has to reach the code that reads it.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .episodic_memory import (
        Episode,
    )


class _RecallsEpisodes:
    """Lifted whole out of EpisodicMemory; see episodic_memory.py."""

    async def recall_recent_async(self, limit: int = 10) -> list[Episode]:

        return await asyncio.to_thread(self.recall_recent, limit)

    async def recall_similar_async(self, query: str, limit: int = 5) -> list[Episode]:

        return await asyncio.to_thread(self.recall_similar, query, limit)

    async def recall_similar_admitted_async(
        self, query: str, limit: int, admits: Callable[[Episode], bool],
    ) -> list[Episode]:
        """Retrieve and rehearse only episodes the caller may read."""
        return await asyncio.to_thread(self.recall_similar, query, limit, admits=admits)

    def pattern_complete(
        self, cue: str | list[str], limit: int = 5, *, admits: Callable[[Episode], bool] | None = None,
    ) -> list[Episode]:
        """Complete and rehearse engrams only inside the supplied evidence scope."""
        from .episodic_memory import HippocampalIndex, record_degradation, sqlite3

        cues = HippocampalIndex.extract_cues(cue) if isinstance(cue, str) else [str(c).lower() for c in (cue or [])]
        if limit <= 0 or not any(cues):
            return []
        projected = []
        if self._use_gateway_records:
            from .memory_facade import MemoryFacade

            try:
                projected = list(MemoryFacade._gateway_interaction_matches(
                    limit, cues=frozenset(item for item in cues if item), admits_episode=admits,
                ))
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("episodic_memory", exc, action="continued associative recall without the gateway index")
        try:
            local = self._associated_matches(cues, limit, exclude_ids={ep.episode_id for _, ep in projected}, admits=admits)
        except (sqlite3.Error, AttributeError, TypeError, ValueError) as exc:
            record_degradation("episodic_memory", exc)
            local = []
        if not projected:
            return self._register_recall([episode for _, episode in local])
        combined = sorted([*projected, *local], key=lambda item: (item[0], item[1].timestamp, item[1].episode_id), reverse=True)
        return self._deliver_episode_recall([episode for _, episode in combined[:limit]], [episode for _, episode in projected])

    def _associated_episodes(
        self, cues: list[str], limit: int, *, exclude_ids: set[str] | None = None,
        admits: Callable[[Episode], bool] | None = None,
    ) -> list[Episode]:
        return [episode for _, episode in self._associated_matches(cues, limit, exclude_ids=exclude_ids, admits=admits)]

    def _associated_matches(
        self, cues: list[str], limit: int, *, exclude_ids: set[str] | None = None,
        admits: Callable[[Episode], bool] | None = None,
    ) -> list[tuple[float, Episode]]:
        accepted: dict[str, Episode] = {}

        def admit_batch(identities: list[str]) -> set[str]:
            batch = {
                episode.episode_id: episode for episode in self._fetch_by_ids(identities)
                if admits is None or admits(episode)
            }
            accepted.update(batch)
            return set(batch)

        matches = self._hippocampus.pattern_complete(cues, limit=limit, exclude_ids=exclude_ids, admit_batch=admit_batch)
        return [(score, accepted[eid]) for eid, score in matches]

    async def recall_failures_async(self, limit: int = 10) -> list[Episode]:

        return await asyncio.to_thread(self.recall_failures, limit)

    async def recall_by_tool_async(self, tool_name: str, limit: int = 10) -> list[Episode]:

        return await asyncio.to_thread(self.recall_by_tool, tool_name, limit)

    def _project_gateway_episodes(
        self, limit: int, *, query: str | None = None, admits: Callable[[Episode], bool] | None = None,
    ) -> list[Episode]:
        if not self._use_gateway_records or limit <= 0:
            return []
        from .episodic_memory import record_degradation
        from .memory_facade import MemoryFacade

        try:
            return MemoryFacade._gateway_interactions(limit, query=query, admits_episode=admits)
        except (OSError, RuntimeError, AttributeError, ValueError, TypeError) as exc:
            record_degradation("episodic_memory", exc, action="continued episodic recall without the gateway index")
            return []

    def _deliver_episode_recall(
        self,
        selected: list[Episode],
        projected: list[Episode],
        *,
        competition_weights: Mapping[str, float] | None = None,
    ) -> list[Episode]:
        if not projected:
            if competition_weights is None:
                return self._register_recall(selected)
            return self._register_recall(selected, competition_weights=competition_weights)
        # The receipt owns projected episodes. Only SQLite-owned traces can be rewritten here.
        projected_ids = {episode.episode_id for episode in projected}
        rehearsed = {
            episode.episode_id: episode for episode in self._register_recall(
                [episode for episode in selected if episode.episode_id not in projected_ids],
                competition_weights=competition_weights,
            )
        }
        return [
            episode if episode.episode_id in projected_ids else rehearsed[episode.episode_id]
            for episode in selected
            if episode.episode_id in projected_ids or episode.episode_id in rehearsed
        ]

    def _rank_recent_episodes(self, limit: int) -> tuple[list[Episode], list[Episode]]:
        """Read recent persisted and projected episodes through a single ranking path."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM episodes WHERE source_authoritative=1 "
                "ORDER BY timestamp DESC LIMIT ?",
                (limit * 3,),
            ).fetchall()

        projected = self._project_gateway_episodes(limit * 3)
        projected_ids = {episode.episode_id for episode in projected}
        episodes = projected + [self._row_to_episode(row) for row in rows if row["episode_id"] not in projected_ids]
        scored = [(episode.current_strength(), episode) for episode in episodes]
        alive = [episode for strength, episode in sorted(scored, key=lambda item: item[0], reverse=True)
                 if strength >= 0.05]
        return alive, projected

    def inspect_recent(self, limit: int = 10) -> list[Episode]:
        """Browse the ranked memory view without rehearsing or modifying it."""
        alive, _ = self._rank_recent_episodes(limit)
        return alive[:limit]

    def recall_recent(self, limit: int = 10) -> list[Episode]:
        """Retrieve recent memories and register deliberate recall of what is returned."""
        alive, projected = self._rank_recent_episodes(limit)
        self._observe_ranked_recall(alive, returned_count=limit)
        return self._deliver_episode_recall(alive[:limit], projected)

    def recall_similar(
        self, query: str, limit: int = 5, *, admits: Callable[[Episode], bool] | None = None,
    ) -> list[Episode]:
        """Hybrid search: combines vector similarity with keyword matching.

        Mood-Congruent Recall: Episodes formed in a similar qualia state
        to the current state are boosted in ranking.
        """
        from .episodic_memory import (
            _SLOW_RECALL_S,
            HippocampalIndex,
            logger,
            record_degradation,
            sqlite3,
        )

        seen_ids: set = set()
        combined: list[Episode] = []
        # Each stage timed. Recall from here ran into the retrieval phase's
        # 15 s bound on most live turns (2026-09-19) while the same query on
        # a copy of the same store answered in 0.06 s without the vector
        # stage, so the log has to say which stage the time went to.
        took: dict[str, float] = {}
        began = time.monotonic()

        # 1. Vector search (semantic similarity)
        if self._vector_memory:
            try:
                results = self._vector_memory.search_similar(
                    query=query,
                    k=limit * 2,
                    filter_metadata={"type": "episode"},
                )
                episode_ids = [r.get("metadata", {}).get("episode_id") for r in results if r.get("metadata")]
                episode_ids = [eid for eid in episode_ids if eid]
                if episode_ids:
                    episodes = self._fetch_by_ids(episode_ids)
                    if admits is not None:
                        episodes = [episode for episode in episodes if admits(episode)]
                    episodes = self._apply_qualia_boost(episodes)
                    for ep in episodes:
                        if ep.episode_id not in seen_ids:
                            seen_ids.add(ep.episode_id)
                            combined.append(ep)
            except (OSError, ConnectionError, TimeoutError) as e:
                record_degradation('episodic_memory', e)
                logger.debug("Vector recall failed: %s", e)
            took["vector"] = time.monotonic() - began

        # 2. Keyword search only when vector recall is insufficient or the user
        # is clearly asking for exact wording.
        stage = time.monotonic()
        if len(combined) < limit or self._query_needs_keyword_fallback(query):
            try:
                keyword_results = (self._keyword_search(query, limit) if admits is None
                                   else self._keyword_search(query, limit, admits=admits))
                for ep in keyword_results:
                    if ep.episode_id not in seen_ids:
                        seen_ids.add(ep.episode_id)
                        combined.append(ep)
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation('episodic_memory', e)
                logger.debug("Keyword recall failed: %s", e)
        took["keyword"] = time.monotonic() - stage

        # 2b. Associative pattern completion — re-present the query's cues to the
        # hippocampal index to surface engrams that share them (partial cue →
        # whole memory), the way a smell or a word can summon a full episode.
        stage = time.monotonic()
        if len(combined) < limit:
            try:
                cues = HippocampalIndex.extract_cues(query)
                combined.extend(self._associated_episodes(cues, limit, exclude_ids=seen_ids, admits=admits))
            except (sqlite3.Error, AttributeError, TypeError, ValueError) as e:
                record_degradation('episodic_memory', e)
                logger.debug("Pattern-completion recall path failed: %s", e)

        # 3. Resolve the ranking by plasticity competition: candidate engrams
        # drive a transient voltage-dependent field so the best-matching trace
        # wins, weakly-relevant ones are gated out below threshold, and the
        # homeostatic bound stops one over-strong trace from swamping recall
        # (anti-confabulation). Falls back to the static importance+recency blend.
        took["association"] = time.monotonic() - stage
        stage = time.monotonic()
        projected = self._project_gateway_episodes(limit, query=query, admits=admits)
        projected_ids = {episode.episode_id for episode in projected}
        candidates = projected + [episode for episode in combined if episode.episode_id not in projected_ids]
        ranked, weights = self._competitive_rank(candidates, query)
        self._observe_ranked_recall(ranked, returned_count=limit)
        recalled = self._deliver_episode_recall(ranked[:limit], projected, competition_weights=weights)
        took["ranking"] = time.monotonic() - stage
        whole = time.monotonic() - began
        if whole >= _SLOW_RECALL_S:
            logger.info(
                "episodic recall took %.1fs (%s)",
                whole,
                ", ".join(f"{name} {seconds:.1f}s" for name, seconds in took.items()),
            )
        return recalled







    def recall_failures(self, limit: int = 10) -> list[Episode]:
        """Retrieve recent failures — the best learning opportunities."""

        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM episodes WHERE source_authoritative=1 AND success = 0 "
                "ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def recall_by_tool(self, tool_name: str, limit: int = 10) -> list[Episode]:
        """Retrieve episodes involving a specific tool."""

        with self._get_conn() as conn:
            # tools_used is a JSON array; use LIKE for simple matching
            rows = conn.execute(
                "SELECT * FROM episodes WHERE source_authoritative=1 "
                "AND tools_used LIKE ? ORDER BY timestamp DESC LIMIT ?",
                (f'%"{tool_name}"%', limit),
            ).fetchall()
        return self._register_recall([self._row_to_episode(r) for r in rows])

