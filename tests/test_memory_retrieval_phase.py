import asyncio
import time
from types import SimpleNamespace

import pytest

from core.phases import memory_retrieval as memory_module
from core.phases.memory_retrieval import MemoryRetrievalPhase
from core.runtime.errors import get_degradation_tracker
from core.state.aura_state import AuraState


@pytest.mark.asyncio
async def test_memory_retrieval_skips_background_queue_tuple_persisted_as_user_string():
    dual_memory = SimpleNamespace(retrieve_context=None)
    memory_manager = SimpleNamespace(dual_memory=dual_memory)
    knowledge_graph = SimpleNamespace(
        search_knowledge=lambda query, limit=3: [{"type": "fact", "content": query}]
    )
    container = SimpleNamespace(
        get=lambda name, default=None: (
            memory_manager
            if name == "memory_manager"
            else knowledge_graph
            if name == "knowledge_graph"
            else default
        )
    )
    phase = MemoryRetrievalPhase(container)

    state = AuraState.default()
    state.cognition.working_memory.append(
        {
            "role": "user",
            "content": "(15, 1234.5, 7, {'content': 'Impulse: reflect on my recent interactions.', 'origin': 'autonomous_thought'}, 'autonomous_thought')",
        }
    )

    new_state = await phase.execute(state)

    assert new_state is state
    assert new_state.cognition.long_term_memory == []


@pytest.mark.asyncio
async def test_memory_retrieval_includes_memory_facade_results():
    memory_manager = SimpleNamespace()
    knowledge_graph = SimpleNamespace(search_knowledge=lambda query, limit=3: [])

    async def _search(query, limit=5):
        return [{"content": f"Stored memory about {query}"}]

    async def _get_hot_memory(limit=3):
        return {"recent_episodes": ["Bryan said this song reminds him of Aura."]}

    memory_facade = SimpleNamespace(search=_search, get_hot_memory=_get_hot_memory)
    container = SimpleNamespace(
        get=lambda name, default=None: (
            memory_manager
            if name == "memory_manager"
            else knowledge_graph
            if name == "knowledge_graph"
            else memory_facade
            if name == "memory_facade"
            else default
        )
    )
    phase = MemoryRetrievalPhase(container)

    state = AuraState.default()
    state.cognition.working_memory.append(
        {
            "role": "user",
            "content": "Tell me about Beautiful Mind again.",
        }
    )

    new_state = await phase.execute(state)

    assert new_state is not state
    assert any(
        "Stored memory about Tell me about Beautiful Mind again." in item
        for item in new_state.cognition.long_term_memory
    )
    assert any(
        "Bryan said this song reminds him of Aura." in item
        for item in new_state.cognition.long_term_memory
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", ["search", "recent"])
async def test_memory_facade_reads_independently_and_keeps_the_completed_result(fails):
    searching = asyncio.Event()
    reading_recent = asyncio.Event()

    async def search(query, limit):
        searching.set()
        await asyncio.wait_for(reading_recent.wait(), 1.0)
        if fails == "search":
            raise TimeoutError("search index unavailable")
        return [{"content": "An attributed receipt for the bridge inspection."}]

    async def recent(limit):
        reading_recent.set()
        await asyncio.wait_for(searching.wait(), 1.0)
        if fails == "recent":
            raise TimeoutError("recent store unavailable")
        return {"recent_episodes": ["A recent note about the bridge inspection."]}

    facade = SimpleNamespace(search=search, get_hot_memory=recent)
    container = SimpleNamespace(get=lambda name, default=None: facade if name == "memory_facade" else default)
    state = AuraState.default()
    state.cognition.working_memory.append({"role": "user", "content": "Recall the bridge inspection."})
    result = await MemoryRetrievalPhase(container).execute(state)
    remembered = "\n".join(result.cognition.long_term_memory)
    expected = "A recent note" if fails == "search" else "An attributed receipt"
    assert expected in remembered


@pytest.mark.asyncio
async def test_memory_retrieval_uses_imagination_pressure_for_grounding_depth():
    memory_manager = SimpleNamespace()
    knowledge_graph = SimpleNamespace(search_knowledge=lambda query, limit=3: [])
    captured = {}

    async def _search(query, limit=5):
        captured["query"] = query
        captured["limit"] = limit
        return [{"content": "Imagined workflow should be checked against prior governed tool use."}]

    async def _get_hot_memory(limit=3):
        captured["hot_limit"] = limit
        return {"recent_episodes": []}

    memory_facade = SimpleNamespace(search=_search, get_hot_memory=_get_hot_memory)
    container = SimpleNamespace(
        get=lambda name, default=None: (
            memory_manager
            if name == "memory_manager"
            else knowledge_graph
            if name == "knowledge_graph"
            else memory_facade
            if name == "memory_facade"
            else default
        )
    )
    phase = MemoryRetrievalPhase(container)

    state = AuraState.default()
    state.response_modifiers["imagination_memory_pressure"] = 0.74
    state.response_modifiers["imagination_verification_pressure"] = 0.62
    state.cognition.working_memory.append(
        {
            "role": "user",
            "content": "What would a governed visible workflow look like?",
        }
    )

    new_state = await phase.execute(state)

    assert new_state is not state
    assert captured["limit"] >= 9
    assert new_state.response_modifiers["memory_retrieval_signature"][
        "imagination_memory_pressure"
    ] == pytest.approx(0.74)
    assert new_state.response_modifiers["memory_retrieval_signature"][
        "imagination_verification_pressure"
    ] == pytest.approx(0.62)


@pytest.mark.asyncio
async def test_memory_retrieval_uses_bicameral_pressure_for_grounding_depth():
    memory_manager = SimpleNamespace()
    knowledge_graph = SimpleNamespace(search_knowledge=lambda query, limit=3: [])
    captured = {}

    async def _search(query, limit=5):
        captured["query"] = query
        captured["limit"] = limit
        return [{"content": "Earlier reflection said external effects need receipts."}]

    async def _get_hot_memory(limit=3):
        captured["hot_limit"] = limit
        return {"recent_episodes": []}

    memory_facade = SimpleNamespace(search=_search, get_hot_memory=_get_hot_memory)
    container = SimpleNamespace(
        get=lambda name, default=None: (
            memory_manager
            if name == "memory_manager"
            else knowledge_graph
            if name == "knowledge_graph"
            else memory_facade
            if name == "memory_facade"
            else default
        )
    )
    phase = MemoryRetrievalPhase(container)

    state = AuraState.default()
    state.response_modifiers["bicameral_memory_priority"] = 0.74
    state.response_modifiers["bicameral_verification_pressure"] = 0.62
    state.response_modifiers["requires_memory_grounding"] = True
    state.cognition.working_memory.append(
        {
            "role": "user",
            "content": "Reflect on whether tool claims should be verified.",
        }
    )

    new_state = await phase.execute(state)

    assert new_state is not state
    assert captured["limit"] >= 9
    signature = new_state.response_modifiers["memory_retrieval_signature"]
    assert signature["bicameral_memory_priority"] == pytest.approx(0.74)
    assert signature["bicameral_verification_pressure"] == pytest.approx(0.62)
    assert signature["verification_pressure"] == pytest.approx(0.62)


@pytest.mark.asyncio
async def test_memory_retrieval_prioritizes_affect_aligned_memories():
    memory_manager = SimpleNamespace()
    knowledge_graph = SimpleNamespace(search_knowledge=lambda query, limit=3: [])

    async def _search(query, limit=5):
        return [
            {
                "content": "Memory of a warm, connective conversation with Bryan.",
                "metadata": {"emotional_valence": 0.7, "importance": 0.9},
                "score": 0.4,
            },
            {
                "content": "Memory of a cold and dissonant exchange.",
                "metadata": {"emotional_valence": -0.8, "importance": 0.6},
                "score": 0.6,
            },
        ]

    async def _get_hot_memory(limit=3):
        return {"recent_episodes": []}

    memory_facade = SimpleNamespace(search=_search, get_hot_memory=_get_hot_memory)
    container = SimpleNamespace(
        get=lambda name, default=None: (
            memory_manager
            if name == "memory_manager"
            else knowledge_graph
            if name == "knowledge_graph"
            else memory_facade
            if name == "memory_facade"
            else default
        )
    )
    phase = MemoryRetrievalPhase(container)

    state = AuraState.default()
    state.affect.valence = 0.8
    state.affect.arousal = 0.9
    state.affect.emotions["joy"] = 0.8
    state.affect.emotions["trust"] = 0.7
    state.cognition.working_memory.append(
        {
            "role": "user",
            "content": "Tell me what this reminds you of between us.",
        }
    )

    new_state = await phase.execute(state)

    assert "warm, connective conversation" in new_state.cognition.long_term_memory[0]
    assert new_state.response_modifiers["memory_retrieval_signature"]["retrieval_limit"] >= 6


@pytest.mark.asyncio
async def test_memory_retrieval_keeps_defaults_when_substrate_modulation_fails(monkeypatch):
    tracker = get_degradation_tracker()
    tracker.reset()

    def service_get(name, default=None):
        service_get.calls.append(name)
        if name == "attention_schema":
            raise RuntimeError("attention schema unavailable")
        return default

    service_get.calls = []
    monkeypatch.setattr("core.container.ServiceContainer.get", staticmethod(service_get))
    knowledge_graph = SimpleNamespace(
        search_knowledge=lambda query, limit=5: [{"type": "fact", "content": f"Known: {query}"}]
    )
    container = SimpleNamespace(
        get=lambda name, default=None: knowledge_graph if name == "knowledge_graph" else default
    )
    phase = MemoryRetrievalPhase(container)
    state = AuraState.default()
    state.cognition.working_memory.append(
        {"role": "user", "content": "Tell me what we know about the release path."}
    )

    new_state = await phase.execute(state)

    assert new_state is not state
    assert any(
        "Known: Tell me what we know" in item for item in new_state.cognition.long_term_memory
    )
    assert any(
        "default retrieval limits" in record.action
        for record in tracker.recent(subsystem="memory_retrieval")
    )
    tracker.reset()


@pytest.mark.asyncio
async def test_memory_retrieval_uses_remaining_sources_when_facade_fails():
    tracker = get_degradation_tracker()
    tracker.reset()

    async def failing_search(_query, limit=5):
        failing_search.calls += 1
        raise RuntimeError("facade unavailable")

    failing_search.calls = 0
    memory_facade = SimpleNamespace(search=failing_search)
    knowledge_graph = SimpleNamespace(
        search_knowledge=lambda _query, limit=5: [
            {"type": "fact", "content": "Knowledge graph memory still arrived."}
        ]
    )
    container = SimpleNamespace(
        get=lambda name, default=None: (
            memory_facade
            if name == "memory_facade"
            else knowledge_graph
            if name == "knowledge_graph"
            else default
        )
    )
    phase = MemoryRetrievalPhase(container)
    state = AuraState.default()
    state.cognition.working_memory.append(
        {"role": "user", "content": "Find the resilient memory path."}
    )

    new_state = await phase.execute(state)

    assert failing_search.calls == 1
    assert any("Knowledge graph memory" in item for item in new_state.cognition.long_term_memory)
    assert any(
        "kept the observations from other memory reads" in record.action
        for record in tracker.recent(subsystem="memory_retrieval")
    )
    tracker.reset()


@pytest.mark.asyncio
async def test_memory_retrieval_treats_source_timeout_as_optional_context_miss():
    tracker = get_degradation_tracker()
    tracker.reset()

    async def timeout_search(_query, limit=5):
        timeout_search.calls += 1
        raise TimeoutError("memory facade was slow")

    timeout_search.calls = 0
    memory_facade = SimpleNamespace(search=timeout_search)
    knowledge_graph = SimpleNamespace(
        search_knowledge=lambda _query, limit=5: [
            {"type": "fact", "content": "Knowledge graph memory still arrived."}
        ]
    )
    container = SimpleNamespace(
        get=lambda name, default=None: (
            memory_facade
            if name == "memory_facade"
            else knowledge_graph
            if name == "knowledge_graph"
            else default
        )
    )
    phase = MemoryRetrievalPhase(container)
    state = AuraState.default()
    state.cognition.working_memory.append(
        {"role": "user", "content": "Find the resilient memory path."}
    )

    new_state = await phase.execute(state)

    assert timeout_search.calls == 1
    assert any("Knowledge graph memory" in item for item in new_state.cognition.long_term_memory)
    assert tracker.recent(subsystem="memory_retrieval") == []
    tracker.reset()


def _recalling_one_warm_memory(monkeypatch, affect_engine):
    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(
            lambda name, default=None: affect_engine if name == "affect_engine" else default
        ),
    )
    memory_facade = SimpleNamespace(
        search=lambda _query, limit=5: [
            {
                "content": "A warm memory with enough emotional valence to steer future tone.",
                "metadata": {"emotional_valence": 0.8, "importance": 0.9},
                "score": 0.7,
            }
        ],
        get_hot_memory=lambda limit=3: {"recent_episodes": []},
    )
    container = SimpleNamespace(
        get=lambda name, default=None: memory_facade if name == "memory_facade" else default
    )
    state = AuraState.default()
    state.affect.valence = 0.7
    state.cognition.working_memory.append(
        {"role": "user", "content": "Recall the emotional memory safely."}
    )
    return MemoryRetrievalPhase(container), state


@pytest.mark.asyncio
async def test_memory_retrieval_keeps_memories_when_the_feeling_cannot_be_given(monkeypatch):
    tracker = get_degradation_tracker()
    tracker.reset()

    class AffectEngine:
        calls = 0

        async def modify(self, **_kwargs):
            self.calls += 1
            raise RuntimeError("affect engine unavailable")

    affect_engine = AffectEngine()
    phase, state = _recalling_one_warm_memory(monkeypatch, affect_engine)

    new_state = await phase.execute(state)

    assert affect_engine.calls == 1
    assert any("warm memory" in item for item in new_state.cognition.long_term_memory)
    assert any(
        "without the feeling they bring" in record.action
        for record in tracker.recent(subsystem="memory_retrieval")
    )
    tracker.reset()


@pytest.mark.asyncio
async def test_what_a_memory_brings_is_felt_before_the_phase_that_recalled_it_ends(monkeypatch):
    """The appraisal runs in a thread, and the phase used to leave without it: the feeling then reached
    her in this step or the next, as the machine had time. Two replays of one saved moment differed by it."""

    class AffectEngine:
        landed = False

        async def modify(self, **_kwargs):
            await asyncio.to_thread(time.sleep, 0.05)
            self.landed = True

    affect_engine = AffectEngine()
    phase, state = _recalling_one_warm_memory(monkeypatch, affect_engine)

    await phase.execute(state)

    assert affect_engine.landed


@pytest.mark.asyncio
async def test_memory_retrieval_handles_legacy_string_working_memory_entry():
    knowledge_graph = SimpleNamespace(
        search_knowledge=lambda query, limit=5: [{"type": "fact", "content": f"Recovered: {query}"}]
    )
    container = SimpleNamespace(
        get=lambda name, default=None: knowledge_graph if name == "knowledge_graph" else default
    )
    phase = MemoryRetrievalPhase(container)
    state = AuraState.default()
    state.cognition.working_memory.append("Tell me about the legacy working memory entry.")

    new_state = await phase.execute(state)

    assert new_state is not state
    assert any(
        "legacy working memory entry" in item for item in new_state.cognition.long_term_memory
    )


@pytest.mark.asyncio
async def test_memory_retrieval_retains_recent_episodes_score_and_metadata():
    from core.memory.episodic_memory import Episode

    class MockEpisode:
        def __init__(self):
            self.episode_id = "test-ep-123"
            self.timestamp = 123456.0
            self.context = "Bryan works at Stanford"
            self.action = "conversation_reply"
            self.outcome = "Aura confirmed"
            self.emotional_valence = 0.8
            self.importance = 0.9

        def to_retrieval_text(self):
            return f"[Episodic Memory] {self.context}"

    episode = MockEpisode()
    memory_facade = SimpleNamespace(
        search=lambda _q, limit=5: [],
        get_hot_memory=lambda limit=3: {"recent_episodes": [episode]}
    )
    knowledge_graph = SimpleNamespace(
        search_knowledge=lambda query, limit=5: [
            {
                "type": "fact",
                "content": "A high scoring semantic fact.",
                "metadata": {"emotional_valence": 0.0, "importance": 0.5},
                "score": 0.9
            }
        ]
    )

    container = SimpleNamespace(
        get=lambda name, default=None: (
            memory_facade
            if name == "memory_facade"
            else knowledge_graph
            if name == "knowledge_graph"
            else default
        )
    )

    phase = MemoryRetrievalPhase(container)
    state = AuraState.default()
    state.cognition.working_memory.append({"role": "user", "content": "What do we know about Stanford?"})

    new_state = await phase.execute(state)

    # Verify both the KG semantic fact and the hot recent episode exist in long_term_memory
    # Because hot episode has score=0.85 and metadata set properly, it won't be pruned.
    assert any("Bryan works at Stanford" in item for item in new_state.cognition.long_term_memory)
    assert any("high scoring semantic fact" in item for item in new_state.cognition.long_term_memory)


@pytest.mark.asyncio
async def test_the_same_question_at_a_greater_depth_is_asked_again():
    """The skip was keyed on the words alone, so pressure that deepened recall
    changed nothing for as long as the question stayed the same.

    Asking again now looks one deeper on its own, so the second asking is a
    different recall. The third sits at the same depth as the second — the
    ladder doubles — and the skip still saves that search. The store is asked
    for the candidate pool of each depth, and the depth decides what is kept.
    """
    from core.memory.memory_facade import MemoryFacade

    limits: list[int] = []

    def _depth(recalled) -> int:
        return int(recalled.response_modifiers["memory_retrieval_signature"]["retrieval_limit"])

    async def _search(query, limit=5):
        limits.append(limit)
        return [{"content": f"a remembered afternoon in the garden, number {index}"} for index in range(limit)]

    async def _get_hot_memory(limit=3):
        return {"recent_episodes": []}

    memory_facade = SimpleNamespace(search=_search, get_hot_memory=_get_hot_memory)
    container = SimpleNamespace(
        get=lambda name, default=None: memory_facade if name == "memory_facade" else default
    )
    phase = MemoryRetrievalPhase(container)

    state = AuraState.default()
    state.cognition.working_memory.append(
        {"role": "user", "content": "What did we decide about the garden?"}
    )
    first = await phase.execute(state)
    assert first is not state

    again = await phase.execute(first)
    assert again is not first, "asking again looks deeper rather than returning early"
    assert _depth(again) == _depth(first) + 1
    assert limits == [MemoryFacade.candidate_pool(_depth(first)), MemoryFacade.candidate_pool(_depth(again))]
    assert limits[-1] > limits[0]

    third = await phase.execute(again)
    assert third is again, "a third asking at the same depth is not searched again"

    again.response_modifiers["imagination_memory_pressure"] = 0.74
    pressed = await phase.execute(again)
    assert pressed is not again
    assert _depth(pressed) > _depth(first)
    assert limits[-1] == MemoryFacade.candidate_pool(_depth(pressed))
    assert limits[-1] > limits[0]
    assert len(pressed.cognition.long_term_memory) > len(first.cognition.long_term_memory)


def _facade_capturing(captured: dict) -> SimpleNamespace:
    async def _search(query, limit=5):
        captured.setdefault("queries", []).append(query)
        return [{"content": f"a memory recalled for: {query}"}]

    async def _get_hot_memory(limit=3):
        return {"recent_episodes": []}

    return SimpleNamespace(search=_search, get_hot_memory=_get_hot_memory)


@pytest.mark.asyncio
async def test_her_most_pressing_intention_cues_recall_when_nobody_has_spoken():
    captured: dict = {}
    facade = _facade_capturing(captured)
    container = SimpleNamespace(get=lambda name, default=None: facade if name == "memory_facade" else default)
    phase = MemoryRetrievalPhase(container)

    def _state(first_urgency: float, second_urgency: float) -> AuraState:
        state = AuraState.default()
        state.cognition.working_memory.append({"role": "assistant", "content": "I will look into it."})
        state.cognition.current_objective = "keep the workshop in order"
        state.cognition.active_goals = [
            {"goal": "finish the garden plan", "urgency": first_urgency},
            {"goal": "answer the letter from the library", "urgency": second_urgency},
        ]
        return state

    await phase.execute(_state(0.9, 0.2))
    await phase.execute(_state(0.2, 0.9))
    first, second = captured["queries"]
    assert "finish the garden plan" in first and "answer the letter" not in first
    assert "answer the letter from the library" in second and "garden plan" not in second


@pytest.mark.asyncio
async def test_what_someone_said_is_asked_without_her_intentions():
    captured: dict = {}
    facade = _facade_capturing(captured)
    container = SimpleNamespace(get=lambda name, default=None: facade if name == "memory_facade" else default)
    phase = MemoryRetrievalPhase(container)
    state = AuraState.default()
    state.cognition.working_memory.append({"role": "user", "content": "What did we say about the concert?"})
    state.cognition.active_goals = [{"goal": "finish the garden plan", "urgency": 0.9}]
    await phase.execute(state)
    assert captured["queries"] == ["What did we say about the concert?"]


@pytest.mark.asyncio
async def test_the_intentional_retriever_is_one_of_the_stores_recall_asks():
    intents = []

    class _Retriever:
        def retrieve(self, intent):
            intents.append(intent)
            return SimpleNamespace(
                hits=[SimpleNamespace(content="the day the greenhouse roof came down", score=0.8, store_type="episodic")]
            )

    retriever = _Retriever()
    container = SimpleNamespace(get=lambda name, default=None: retriever if name == "intentional_retriever" else default)
    phase = MemoryRetrievalPhase(container)
    state = AuraState.default()
    state.cognition.working_memory.append({"role": "user", "content": "Tell me about the greenhouse again."})
    new_state = await phase.execute(state)
    assert intents and intents[0].query == "Tell me about the greenhouse again."
    assert intents[0].limit == new_state.response_modifiers["memory_retrieval_signature"]["retrieval_limit"]
    assert any("greenhouse roof" in item for item in new_state.cognition.long_term_memory)


@pytest.mark.asyncio
async def test_a_new_transcript_clears_prior_recall_before_an_empty_read(monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    async def search(query, limit):
        return []

    facade = SimpleNamespace(search=search)
    container = SimpleNamespace(get=lambda name, default=None: facade if name == "memory_facade" else default)
    monkeypatch.setattr(memory_module, "_intentional_hits", lambda *_: asyncio.sleep(0, result=[]))
    first = AuraState.default()
    first.cognition.working_memory.append({"role": "user", "content": "Find the bridge inspection."})
    first.cognition.long_term_memory = ["A private inspection note from a different transcript."]
    first.cognition.memory_scores = [1.0]
    first.cognition.recall_pool = {"candidates": [{"text": first.cognition.long_term_memory[0]}]}
    first.cognition.relived = {"shared": True}
    first.cognition.last_retrieval_query = "Find the bridge inspection."
    first.response_modifiers["memory_retrieval_signature"] = {"query": "private"}
    first.world.recent_percepts = [{"source": "memory_retrieval", "content": "private"}]

    with bind_shared_past_scope(SharedPastScope("new-thread", "reader", "remote")):
        second = await MemoryRetrievalPhase(container).execute(first)
    assert second.cognition.last_retrieval_scope
    assert second.cognition.long_term_memory == second.cognition.memory_scores == []
    assert second.cognition.relived == second.cognition.recall_pool == {}
    assert "memory_retrieval_signature" not in second.response_modifiers
    assert second.world.recent_percepts == []
    assert first.cognition.long_term_memory and first.world.recent_percepts


@pytest.mark.asyncio
async def test_the_runtime_ranks_only_episodes_admitted_by_the_current_transcript(monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    def provenance(session, principal="reader"):
        return {"session_id": session, "principal_id": principal, "principal_surface": "remote"}

    good = SimpleNamespace(description="The current dock inspection had a new measurement.", source_metadata=provenance("here"))
    stale = SimpleNamespace(description="The prior inspection was held in another thread.", source_metadata=provenance("there"))
    foreign = SimpleNamespace(description="A different person submitted the quarry report.", source_metadata=provenance("here", "other"))

    async def legacy(query, limit):
        pytest.fail("The bound recall path must filter before rehearsing episodes")

    async def scoped(query, limit, admits):
        return [item for item in (stale, foreign, good) if admits(item)]

    async def detached(query):
        pytest.fail("The bound recall path must preserve source identity")

    episodes = SimpleNamespace(recall_similar_async=legacy, recall_similar_admitted_async=scoped)
    manager = SimpleNamespace(dual_memory=SimpleNamespace(retrieve_context=detached))
    graph = SimpleNamespace(search_knowledge=lambda *a, **kw: [{"content": "foreign graph report", "metadata": provenance("there")}])
    stores = {"episodic_memory": episodes, "memory_manager": manager, "knowledge_graph": graph}
    monkeypatch.setattr(memory_module, "_intentional_hits", lambda *_: asyncio.sleep(0, result=[]))
    state = AuraState.default()
    state.cognition.working_memory.append({"role": "user", "content": "Recall the dock inspection."})
    with bind_shared_past_scope(SharedPastScope("here", "reader", "remote")):
        fresh = await MemoryRetrievalPhase(SimpleNamespace(get=lambda name, default=None: stores.get(name, default))).execute(state)
    assert fresh.cognition.long_term_memory == [f"[episodic] {good.description}"]
