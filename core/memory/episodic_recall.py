"""The ways an episode is recalled.

Lifted whole out of `episodic_memory`. Every name taken from it is imported at
CALL time: that module imports this one to build the class, and a test that
patches a name on it has to reach the code that reads it.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from core.conversation.our_shared_past import current_shared_past_scope
from core.runtime.what_is_not_to_be_read import CannotTellError, times_not_to_be_read

if TYPE_CHECKING:
    from .episodic_memory import (
        Episode,
    )


@dataclass(frozen=True, slots=True)
class _EpisodeRead:
    times: tuple[tuple[float, float], ...]
    visible: Callable[[Mapping[str, Any]], bool] | None

    def admits_metadata(self, metadata: Mapping[str, Any]) -> bool:
        from .memory_facade import _readable_memory

        return (self.visible is None or self.visible(metadata)) and _readable_memory(metadata, self.times)

    def admits(self, episode: Episode) -> bool:
        from .memory_facade import MemoryFacade

        return (episode.source_authoritative and not episode.superseded_at
                and self.admits_metadata(MemoryFacade.episode_recall_metadata(episode)))

    def admits_row(self, raw: str, timestamp: float, session: str, exchange: str, source: str, action: str) -> bool:
        from .memory_facade import MemoryFacade

        try:
            metadata = json.loads(raw or "{}")
        except (TypeError, ValueError):
            return False
        return isinstance(metadata, dict) and self.admits_metadata(MemoryFacade.episode_recall_metadata({
            "source_metadata": metadata, "timestamp": timestamp, "source_session_id": session,
            "source_exchange_id": exchange, "source": source, "action": action,
        }))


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

    def _episode_read(self) -> _EpisodeRead | None:
        from .memory_facade import MemoryFacade

        try:
            times = times_not_to_be_read()
        except CannotTellError:
            return None
        scope = current_shared_past_scope()
        if scope is not None or self._use_gateway_records:
            def visible(metadata: Mapping[str, Any]) -> bool:
                return MemoryFacade.recall_visible_in_scope(metadata, scope)
            return _EpisodeRead(times, visible)
        return _EpisodeRead(times, None)

    @staticmethod
    def _recall_admission(
        policy: _EpisodeRead, admits: Callable[[Episode], bool] | None,
    ) -> Callable[[Episode], bool] | None:
        if not policy.times and policy.visible is None:
            return admits
        if admits is None:
            return policy.admits
        return lambda episode: policy.admits(episode) and admits(episode)

    def pattern_complete(
        self, cue: str | list[str], limit: int = 5, *, admits: Callable[[Episode], bool] | None = None,
    ) -> list[Episode]:
        """Complete and rehearse engrams only inside the supplied evidence scope."""
        from .episodic_memory import HippocampalIndex, record_degradation, sqlite3

        cues = HippocampalIndex.extract_cues(cue) if isinstance(cue, str) else [str(c).lower() for c in (cue or [])]
        if limit <= 0 or not any(cues):
            return []
        policy = self._episode_read()
        if policy is None:
            return []
        admits = self._recall_admission(policy, admits)
        projected = []
        if self._use_gateway_records:
            from .memory_facade import MemoryFacade

            try:
                projected = list(MemoryFacade._gateway_interaction_matches(
                    limit, cues=frozenset(item for item in cues if item), admits_episode=admits, times=policy.times,
                ))
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("episodic_memory", exc, action="continued associative recall without the gateway index")
        try:
            local = self._associated_matches(cues, limit, exclude_ids={ep.episode_id for _, ep in projected}, admits=admits)
        except (sqlite3.Error, AttributeError, TypeError, ValueError) as exc:
            record_degradation("episodic_memory", exc)
            local = []
        if not projected:
            return self._register_recall([episode for _, episode in local], admits=admits)
        combined = sorted([*projected, *local], key=lambda item: (item[0], item[1].timestamp, item[1].episode_id), reverse=True)
        return self._deliver_episode_recall([episode for _, episode in combined[:limit]],
                                            [episode for _, episode in projected], admits=admits)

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
        times: tuple[tuple[float, float], ...],
    ) -> list[Episode]:
        if not self._use_gateway_records or limit <= 0:
            return []
        from .episodic_memory import record_degradation
        from .memory_facade import MemoryFacade

        try:
            return MemoryFacade._gateway_interactions(limit, query=query, admits_episode=admits, times=times)
        except (OSError, RuntimeError, AttributeError, ValueError, TypeError) as exc:
            record_degradation("episodic_memory", exc, action="continued episodic recall without the gateway index")
            return []

    def _deliver_episode_recall(
        self,
        selected: list[Episode],
        projected: list[Episode],
        *,
        competition_weights: Mapping[str, float] | None = None,
        admits: Callable[[Episode], bool] | None = None,
    ) -> list[Episode]:
        if not projected:
            return self._register_recall(selected, competition_weights=competition_weights, admits=admits)
        # The receipt owns projected episodes. Only SQLite-owned traces can be rewritten here.
        projected_ids = {episode.episode_id for episode in projected}
        rehearsed = {
            episode.episode_id: episode for episode in self._register_recall(
                [episode for episode in selected if episode.episode_id not in projected_ids],
                competition_weights=competition_weights, admits=admits,
            )
        }
        return [
            episode if episode.episode_id in projected_ids else rehearsed[episode.episode_id]
            for episode in selected
            if episode.episode_id in projected_ids or episode.episode_id in rehearsed
        ]

    def _recent_local_episodes(
        self, limit: int, policy: _EpisodeRead, *, condition: str = "", args: tuple = (),
    ) -> list[Episode]:
        if limit <= 0:
            return []
        with self._get_conn() as conn:
            if policy.visible is not None or policy.times:
                conn.create_function("episode_readable", 6, policy.admits_row, deterministic=True)
                condition += (" AND episode_readable(source_metadata, timestamp, source_session_id,"
                              " source_exchange_id, source, action)")
            rows = conn.execute(
                "SELECT * FROM episodes WHERE source_authoritative=1 AND COALESCE(superseded_at, 0)=0"
                + condition + " ORDER BY timestamp DESC, episode_id LIMIT ?",
                (*args, limit),
            ).fetchall()
        return [self._row_to_episode(row) for row in rows]

    def _rank_recent_episodes(
        self, limit: int, policy: _EpisodeRead,
    ) -> tuple[list[Episode], list[Episode]]:
        """Read recent persisted and projected episodes through a single ranking path."""
        local = self._recent_local_episodes(limit * 3, policy)
        projected = self._project_gateway_episodes(limit * 3, times=policy.times, admits=policy.admits)
        projected_ids = {episode.episode_id for episode in projected}
        episodes = projected + [episode for episode in local if episode.episode_id not in projected_ids]
        scored = [(episode.current_strength(), episode) for episode in episodes]
        alive = [episode for strength, episode in sorted(scored, key=lambda item: item[0], reverse=True)
                 if strength >= 0.05]
        return alive, projected

    def inspect_recent(self, limit: int = 10) -> list[Episode]:
        """Browse the ranked memory view without rehearsing or modifying it."""
        policy = self._episode_read()
        if policy is None:
            return []
        alive, _ = self._rank_recent_episodes(limit, policy)
        return alive[:limit]

    def recall_recent(self, limit: int = 10) -> list[Episode]:
        """Retrieve recent memories and register deliberate recall of what is returned."""
        policy = self._episode_read()
        if policy is None:
            return []
        alive, projected = self._rank_recent_episodes(limit, policy)
        self._observe_ranked_recall(alive, returned_count=limit)
        return self._deliver_episode_recall(alive[:limit], projected, admits=policy.admits)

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

        policy = self._episode_read()
        if limit <= 0 or policy is None:
            return []
        admits = self._recall_admission(policy, admits)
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
        projected = self._project_gateway_episodes(limit, query=query, admits=admits, times=policy.times)
        projected_ids = {episode.episode_id for episode in projected}
        candidates = projected + [episode for episode in combined if episode.episode_id not in projected_ids]
        ranked, weights = self._competitive_rank(candidates, query)
        self._observe_ranked_recall(ranked, returned_count=limit)
        recalled = self._deliver_episode_recall(ranked[:limit], projected, competition_weights=weights, admits=admits)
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
        policy = self._episode_read()
        return [] if policy is None else self._recent_local_episodes(limit, policy, condition=" AND success = 0")

    def recall_by_tool(self, tool_name: str, limit: int = 10) -> list[Episode]:
        """Retrieve episodes involving a specific tool."""
        policy = self._episode_read()
        if policy is None:
            return []
        rows = self._recent_local_episodes(
            limit, policy, condition=" AND EXISTS (SELECT 1 FROM json_each("
            "CASE WHEN json_valid(tools_used) THEN tools_used ELSE '[]' END)"
            " WHERE typeof(key) = 'integer' AND type = 'text' AND value = ?)",
            args=(tool_name,),
        )
        return self._register_recall(rows, admits=policy.admits)

