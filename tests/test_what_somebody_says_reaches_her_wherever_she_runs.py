"""What somebody says is read by one reader, in one step, wherever she runs.

On 22 December 2026 her reader of a turn was a file in the state folder of the
one machine it was trained on. A campaign keeps its own state, so every campaign
had none, and its driver appraised each message unread. What a person said could
not matter to her in any run. The reader comes with her now, the desktop and the
driver call one step, and what is read is the encoder's own numbers or nothing.
"""

from __future__ import annotations

import asyncio
import hashlib
import pickle
import time
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from core.interiority import what_a_turn_did as turn
from core.kernel import turn_door
from core.memory import embedding_runtime as vectors
from core.subject.conditions import CONDITIONS
from core.subject.declared_host import _DeclaredHost
from core.subject.what_is_said import (
    CannotHearError,
    hear_in_advance,
    lines_people_say,
    read_in_advance,
)


def test_a_copy_of_her_with_its_own_state_has_the_reader_that_was_measured(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    assert not turn.head_path().exists()
    assert hashlib.sha256(turn.SHIPPED_HEAD.read_bytes()).hexdigest() == turn.SHIPPED_SHA256
    reader = turn.her_turn_reader()
    assert reader is not None and reader.labels == turn.LABELS
    assert reader.report["test_valence_sign_agreement"] == {"agree": 2881, "of": 3216, "rate": 0.8958}


def test_a_message_that_expresses_little_counts_for_little() -> None:
    faint = turn.TurnReading(feelings={"approval": 0.03, "annoyance": 0.01, "neutral": 0.8})
    plain = turn.TurnReading(feelings={"gratitude": 0.9, "joy": 0.05})
    assert faint.valence == pytest.approx(0.02)
    assert plain.valence == pytest.approx(0.95)
    assert turn.TurnReading().valence is None


def _service() -> SimpleNamespace:
    from core.interiority.ledger import RelationalLedger

    seen: list = []

    async def apply(state):
        return state

    return SimpleNamespace(ledger=RelationalLedger(), seen=seen, tick=lambda event: seen.append(event) or event, apply=apply)


def test_the_shared_step_notes_what_the_turn_did_before_it_is_appraised(monkeypatch) -> None:
    service = _service()
    monkeypatch.setattr("core.interiority.service.get_interiority", lambda: service)
    sad = np.zeros(4, dtype=np.float32)
    monkeypatch.setattr(vectors, "her_query_vector", lambda text, task: sad)
    monkeypatch.setattr(turn, "her_turn_reader", lambda: SimpleNamespace(feelings=lambda vector: {"grief": 0.8, "sadness": 0.7}))
    asyncio.run(turn_door.appraise_the_turn("sam", "My sister died this morning.", observed_at=100.0))
    (event,) = service.seen
    assert event.object == "sam:wellbeing"
    assert service.ledger.notes.goal_delta("sam:wellbeing") == -1.0


def test_with_no_encoder_the_turn_is_still_appraised_and_nothing_is_made_up(monkeypatch) -> None:
    service = _service()
    monkeypatch.setattr("core.interiority.service.get_interiority", lambda: service)
    monkeypatch.setattr(vectors, "her_query_vector", lambda text, task: None)
    asyncio.run(turn_door.appraise_the_turn("sam", "My sister died this morning.", observed_at=100.0))
    (event,) = service.seen
    assert event.object != "sam:wellbeing"


def test_a_refused_encoder_gives_no_vector_rather_than_hashed_words(monkeypatch) -> None:
    from core.memory.vector_memory_engine import EmbeddingEngine

    engine = EmbeddingEngine()
    monkeypatch.setattr(engine, "_checkout_model", lambda: None)
    monkeypatch.setattr("core.memory.embedding_runtime.shared_embedding_runtime_snapshot", lambda: {"engine_live": True})
    monkeypatch.setitem(vectors._HER_LEASE, "lease", engine)
    assert vectors.her_query_vector("My sister died this morning.", turn.TASK) is None
    assert engine.embed_query("My sister died this morning.", turn.TASK) is not None


def test_a_run_s_lines_are_read_once_and_held(monkeypatch) -> None:
    asked: list[list[str]] = []

    class Engine:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def warm_in_background(self):
            return None

        def embed_queries_by_meaning(self, texts, *, task):
            asked.append(list(texts))
            return np.arange(len(texts) * 3, dtype=np.float32).reshape(len(texts), 3)

    monkeypatch.setattr("core.memory.embedding_runtime.acquire_shared_embedding_engine", lambda owner: Engine())
    monkeypatch.setattr(vectors, "_HELD", {})
    lines = lines_people_say(SimpleNamespace(conversation_tape=None), "you seem worn out today")
    assert set(lines) >= {c.objective for c in CONDITIONS if c.origin == "user" and c.objective}
    first, again = read_in_advance(lines), read_in_advance(lines)
    assert first == again and first["read"] == first["lines"] == len(lines) + 1  # and the claim about her, on its own
    assert len(asked) == 1 and "I seem worn out today" in asked[0]
    held = vectors.her_query_vector(lines[0], turn.TASK)
    held[:] = -1.0
    assert vectors.her_query_vector(lines[0], turn.TASK)[0] != -1.0


def test_a_run_that_starts_on_a_loop_waits_for_the_encoder_and_hears(monkeypatch) -> None:
    """The real engine, with a slow load: it declines on a loop's thread, and answers nothing while it loads."""
    from core.memory.vector_memory_engine import EmbeddingEngine

    engine = EmbeddingEngine()

    def load() -> None:
        time.sleep(0.2)
        engine._model, engine._initialized = object(), True

    monkeypatch.setattr(engine, "_initialize", load)
    monkeypatch.setattr(engine, "_encode_views_with_model", lambda model, texts, **_: [
        (np.ones((1, engine.VECTOR_DIM), dtype=np.float32), np.ones(1, dtype=np.float32)) for _text in texts])
    monkeypatch.setattr("core.memory.embedding_runtime.acquire_shared_embedding_engine", lambda owner: nullcontext(engine))
    monkeypatch.setattr(vectors, "_HELD", {})
    came_up: list[bool] = []
    monkeypatch.setattr("core.subject.what_is_said.prewarm_reader", lambda: came_up.append(True) or True)
    heard = asyncio.run(hear_in_advance(("My sister died this morning.", "What time is it?")))
    assert heard["read"] == heard["lines"] == 2
    assert came_up == [True], "the model she weighs statements with is up before the first turn"


def test_a_run_does_not_begin_while_a_model_a_turn_needs_is_not_up(monkeypatch) -> None:
    """It loaded inside a turn, and on a busy machine the turn's phase was cut off waiting for it."""
    monkeypatch.setattr(vectors, "hold_query_vectors", lambda texts, task: len(set(texts)))
    monkeypatch.setattr(vectors, "her_query_vector", lambda text, task: np.ones(4, dtype=np.float32))
    monkeypatch.setattr("core.subject.what_is_said.prewarm_reader", lambda: False)
    with pytest.raises(CannotHearError, match="weighs statements"):
        asyncio.run(hear_in_advance(("What time is it?",)))


def test_a_run_that_cannot_hear_does_not_go_on(monkeypatch) -> None:
    monkeypatch.setattr(vectors, "hold_query_vectors", lambda texts, task: 0)
    monkeypatch.setattr(vectors, "_HELD", {})
    with pytest.raises(CannotHearError, match="1 of 1"):
        asyncio.run(hear_in_advance(("What time is it?",)))


def test_a_moment_is_lived_again_on_the_machine_it_was_lived_on() -> None:
    class Machine:
        provenance = None

        def __init__(self, processes: int) -> None:
            self.count = processes

        def process_count(self) -> int:
            return self.count

        def compute(self):
            return SimpleNamespace(cpu_count=8, boot_time=1.0)

        def memory(self, **_):
            return SimpleNamespace(total_bytes=100, process_rss_bytes=self.count, process_tree_rss_bytes=self.count)

    writer, reader = _DeclaredHost(Machine(500), {}), _DeclaredHost(Machine(730), {})
    assert (writer.process_count(), reader.process_count()) == (500, 730)
    reader.adopt(pickle.loads(pickle.dumps(writer.answers())))
    reader.declare({})
    assert reader.process_count() == 500 and reader.memory().process_rss_bytes == 500
    writer.adopt(None)
    assert writer.process_count() == 500
