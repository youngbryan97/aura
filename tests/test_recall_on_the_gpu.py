"""Her one-shot memory's recall made on the GPU recalls what the recall made on the CPU recalls.

MEASURED 20 October 2026: her 27B decoded 17.4 tokens a second plainly and 10.2 with the CPU recall
(tools/her_decode_with_each_channel.py). Under a vocabulary of 64 the CPU recall's blend covers every token, so the
two can be held to the same distribution.
"""
from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from core.brain.nonparametric_memory import EntryProvenance, NonParametricMemory  # noqa: E402
from core.brain.recall_on_the_gpu import RecallOnTheGpu  # noqa: E402

DIM, VOCABULARY = 32, 48


class _Tap:
    last_hidden = None

    @property
    def last_key(self):
        h = np.asarray(self.last_hidden, dtype=np.float32)
        return h / np.linalg.norm(h)


@pytest.fixture
def store(tmp_path):
    rng = np.random.default_rng(7)
    memory = NonParametricMemory(DIM, tmp_path / "store", max_entries=1024)
    keys = rng.normal(size=(300, DIM)).astype(np.float32)
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    for i, key in enumerate(keys):
        memory.add(key, i % VOCABULARY, f"t{i}", provenance=EntryProvenance(source_id="test", principal="bryan"))
    # Someone else's entry, exactly where the first query will be.
    memory.add(keys[3], 40, "theirs", provenance=EntryProvenance(source_id="test", principal="someone-else"))
    for one in rng.normal(size=(300, DIM)).astype(np.float32):  # enough queries for the centred mean
        memory.query(one / np.linalg.norm(one), k=1)
    return memory, keys


def _cpu(memory):
    from core.brain.nonparametric_binding import MemoryBinding
    from core.brain.nonparametric_worker import make_tapped_nonparametric_processor

    tap = _Tap()
    return tap, make_tapped_nonparametric_processor(tap, memory, binding=MemoryBinding(principal="bryan",
                                                                                         source_id="test"))


def _softmax(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    e = np.exp(values - values.max())
    return e / e.sum()


def test_far_from_every_entry_the_logits_are_the_models(store):
    memory, _keys = store
    logits = mx.array(np.random.default_rng(1).normal(size=(1, VOCABULARY)).astype(np.float32))
    far = mx.array(np.ones(DIM, dtype=np.float32))  # the common direction: nothing near it once centred
    recall = RecallOnTheGpu(memory, principal="bryan")
    out = recall(None, logits, hidden=far)
    assert np.array_equal(np.asarray(out), np.asarray(logits))


def test_at_an_entry_both_recalls_give_the_same_distribution(store):
    memory, keys = store
    logits = mx.array(np.random.default_rng(2).normal(size=(1, VOCABULARY)).astype(np.float32))
    tap, cpu = _cpu(memory)
    tap.last_hidden = keys[3]
    on_the_cpu = _softmax(np.asarray(cpu(None, logits)))
    on_the_gpu = _softmax(np.asarray(RecallOnTheGpu(memory, principal="bryan")(None, logits, hidden=mx.array(keys[3]))))
    model = _softmax(np.asarray(logits))
    assert not np.allclose(on_the_gpu, model, atol=1e-3), "recall fired"
    assert np.allclose(on_the_gpu, on_the_cpu, atol=2e-3)
    # Her entry's next token, not the other person's at the same place.
    assert on_the_gpu[3 % VOCABULARY] > model[3 % VOCABULARY]
    assert np.isclose(on_the_gpu[40], on_the_cpu[40], atol=2e-3)


def test_the_same_nearest_entry_twice_running_does_not_fire_twice(store):
    memory, keys = store
    logits = mx.array(np.zeros((1, VOCABULARY), dtype=np.float32))
    recall = RecallOnTheGpu(memory, principal="bryan")
    first = np.asarray(recall(None, logits, hidden=mx.array(keys[3])))
    second = np.asarray(recall(None, logits, hidden=mx.array(keys[3])))
    assert not np.array_equal(first, np.asarray(logits))
    assert np.array_equal(second, np.asarray(logits))


def test_the_replys_queries_are_given_back_to_the_store(store):
    memory, keys = store
    queried = memory._stats["queried"]
    recall = RecallOnTheGpu(memory, principal="bryan")
    logits = mx.array(np.zeros((1, VOCABULARY), dtype=np.float32))
    for i in (3, 4, 5):
        out = recall(None, logits, hidden=mx.array(keys[i]))
        mx.eval(out)
    recall.given_back()
    assert memory._stats["queried"] == queried + 3
    assert memory._stats["interpolated"] >= 3


def test_a_copy_made_before_the_mean_was_ready_follows_it_once_it_is(tmp_path):
    """Her store at boot: the mean starts empty, the first reply's copy judges raw cosine at 0.98, and the replies
    after it must be judged centred at 0.60. The copy was kept by the content generation alone, which a reply does
    not move, so every reply after the first kept the raw gate."""
    rng = np.random.default_rng(11)
    memory = NonParametricMemory(DIM, tmp_path / "cold", max_entries=1024)
    keys = rng.normal(size=(64, DIM)).astype(np.float32)
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    for i, key in enumerate(keys):
        memory.add(key, i % VOCABULARY, f"t{i}", provenance=EntryProvenance(source_id="test", principal="bryan"))
    first = RecallOnTheGpu(memory, principal="bryan")
    assert first.entries["gate"] == memory.MIN_SIM_RAW
    replies = rng.normal(size=(memory.MU_READY_N, DIM)).astype(np.float32)
    memory.took_queries(replies / np.linalg.norm(replies, axis=1, keepdims=True))
    second = RecallOnTheGpu(memory, principal="bryan")
    assert second.entries["gate"] == memory.MIN_SIM_CENTERED
    assert np.allclose(np.asarray(second.entries["mu"]), memory.mean_view()["mu"])
    assert second.entries["keys"] is first.entries["keys"], "the entries stay where they are; only the mean moves"
    logits = mx.array(np.zeros((1, VOCABULARY), dtype=np.float32))
    near = keys[5] + 0.05 * rng.normal(size=DIM).astype(np.float32)
    assert not np.array_equal(np.asarray(second(None, logits, hidden=mx.array(near))), np.asarray(logits))


def test_the_positions_of_a_pass_are_recalled_as_each_would_be_and_the_keys_are_read_once(store):
    """LIVE 25 November 2026 her gigabyte of keys was read for each token drafted and each she chose, 5.5 ms a position."""
    memory, keys = store
    rng = np.random.default_rng(5)
    logits = [mx.array(rng.normal(size=(1, VOCABULARY)).astype(np.float32)) for _ in range(4)]
    hiddens = mx.array(np.stack([keys[3], rng.normal(size=DIM).astype(np.float32), keys[9] * 2.5, keys[9]]))
    alone, together = RecallOnTheGpu(memory, principal="bryan"), RecallOnTheGpu(memory, principal="bryan")

    class _Keys:
        def __init__(self, held):
            self.held, self.read = held, 0

        def __matmul__(self, other):
            self.read += 1
            return self.held @ other

    together.entries = {**together.entries, "keys": _Keys(together.entries["keys"])}
    for at in range(4):
        one = np.asarray(alone(None, logits[at], hidden=hiddens[at]))
        in_a_pass = np.asarray(together(None, logits[at], hidden=hiddens[at], of_a_pass=(hiddens, at)))
        assert np.allclose(one, in_a_pass, atol=1e-4), at
    assert together.entries["keys"].read == 1
    again = mx.array(np.stack([keys[4]]))
    together(None, logits[0], hidden=again[0], of_a_pass=(again, 0))
    assert together.entries["keys"].read == 2, "another pass is another reading"
    at_its_end = np.asarray(together(None, logits[1], hidden=again[-1], of_a_pass=(again, -1)))
    assert at_its_end.shape == (1, VOCABULARY) and together.entries["keys"].read == 2


def test_an_unapplied_neighbor_cannot_suppress_the_next_valid_match(tmp_path):
    memory = NonParametricMemory(DIM, tmp_path / "one")
    key = np.zeros(DIM, dtype=np.float32)
    key[0] = 1.0
    assert memory.add(key, 7, "match", provenance=EntryProvenance(source_id="test", principal="owner"))
    recall = RecallOnTheGpu(memory, principal="owner")
    logits = mx.zeros((1, VOCABULARY), dtype=mx.float32)
    far = mx.array(np.roll(key, 1))
    np.testing.assert_array_equal(np.asarray(recall(None, logits, hidden=far)), np.asarray(logits))
    changed = _softmax(np.asarray(recall(None, logits, hidden=mx.array(key))))
    assert changed[7] > 1 / VOCABULARY


def test_gpu_cache_reuses_only_the_current_principal_and_revision(store):
    memory, _ = store
    owner = RecallOnTheGpu(memory, principal="bryan")
    assert RecallOnTheGpu(memory, principal="bryan").entries is owner.entries
    other = RecallOnTheGpu(memory, principal="someone-else")
    assert list(np.asarray(other.entries["token_ids"])) == [40]
    current = RecallOnTheGpu(memory, principal="bryan")
    assert current.entries is not owner.entries
    assert current.entries["n"] == owner.entries["n"]
    assert memory.revoke_source("test") == owner.entries["n"] + other.entries["n"]
    assert RecallOnTheGpu(memory, principal="bryan").entries["n"] == 0
    assert owner.entries["n"] == 300


def test_gpu_recall_ignores_entries_outside_the_current_vocabulary(tmp_path):
    memory = NonParametricMemory(DIM, tmp_path / "vocabulary")
    key = np.zeros(DIM, dtype=np.float32)
    key[0] = 1.0
    provenance = EntryProvenance(source_id="test", principal="owner")
    assert memory.add(key, VOCABULARY + 1, "other vocabulary", provenance=provenance)
    recall = RecallOnTheGpu(memory, principal="owner")
    logits = mx.zeros((1, VOCABULARY), dtype=mx.float32)
    np.testing.assert_array_equal(np.asarray(recall(None, logits, hidden=mx.array(key))), np.asarray(logits))
    assert memory.add(key, 5, "same vocabulary", provenance=provenance)
    recall = RecallOnTheGpu(memory, principal="owner", k=1)
    probabilities = _softmax(np.asarray(recall(None, logits, hidden=mx.array(key))))
    assert probabilities[5] > 1 / VOCABULARY
