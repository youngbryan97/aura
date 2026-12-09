"""Her one-shot memory's keys are held and kept at half precision, searched at full, and nothing she decides changes.

MEASURED 6 December 2026 on 12,000 of her 50,000 keys of 5,120 numbers, with 600 queries not tuned on, on two samples:
every gate and very-context decision the same, the nearest eight the same set on 599 of 600, no similarity off by more
than 3e-5. Her keys file was a gigabyte at full precision.
"""
from __future__ import annotations

import numpy as np

from core.brain.nonparametric_memory import EntryProvenance, NonParametricMemory, at_half_precision

DIM = 64


def _keys(count: int, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keys = rng.normal(size=(count, DIM)).astype(np.float32)
    return keys / np.linalg.norm(keys, axis=1, keepdims=True) * 0.5


def _filled(path, keys) -> NonParametricMemory:
    memory = NonParametricMemory(DIM, path, max_entries=256)
    for i, key in enumerate(keys):
        assert memory.add(key, i, f"t{i}", provenance=EntryProvenance(source_id="s", principal="her"))
    return memory


def _by_token(memory: NonParametricMemory) -> dict[int, bytes]:
    """Each key by its token: a reload keeps the rows best first, not in the order they came."""
    return {token: memory._keys[i].tobytes() for i, token in enumerate(memory._token_ids)}


def _decisions(memory: NonParametricMemory, queries: np.ndarray) -> tuple[list, np.ndarray]:
    found = [memory.query(q, k=8, update_mean=False) for q in queries]
    return [[n.token_id for n in near] for near in found], np.array([[n.similarity for n in near] for near in found])


def _same_decisions(after: tuple[list, np.ndarray], before: tuple[list, np.ndarray]) -> bool:
    """The same neighbours in the same order; similarities differ only by the order a reload sums the rows in."""
    return after[0] == before[0] and bool(np.allclose(after[1], before[1], rtol=0.0, atol=1e-6))


def test_the_file_is_half_the_size_and_reads_back_as_it_was_held(tmp_path) -> None:
    keys = _keys(200)
    memory = _filled(tmp_path / "store", keys)
    queries = _keys(20, seed=9)
    before = _decisions(memory, queries)
    assert memory.persist()
    kept = np.load(tmp_path / "store.snapshot.npy")
    assert kept.dtype == np.float16 and kept.nbytes == keys.nbytes // 2
    again = NonParametricMemory(DIM, tmp_path / "store", max_entries=256)
    assert len(again) == 200
    assert _by_token(again) == _by_token(memory), "a key read back differently from how it was held"
    assert _same_decisions(_decisions(again, queries), before)


def test_a_replay_after_a_restart_is_the_same_entry(tmp_path) -> None:
    keys = _keys(50)
    memory = _filled(tmp_path / "store", keys)
    assert memory.persist()
    again = NonParametricMemory(DIM, tmp_path / "store", max_entries=256)
    assert again.add(keys[7], 7, "t7", provenance=EntryProvenance(source_id="s", principal="her"))
    assert len(again) == 50 and again._stats.get("deduplicated") == 1


def test_a_key_held_is_what_half_precision_says_of_it(tmp_path) -> None:
    keys = _keys(10)
    memory = _filled(tmp_path / "store", keys)
    assert np.array_equal(memory._keys[:10], at_half_precision(keys))
    assert float(np.max(np.abs(memory._keys[:10] - keys))) < 1e-3


def test_a_key_beyond_half_precision_is_kept_whole_and_so_is_the_file(tmp_path) -> None:
    wide = np.zeros(DIM, dtype=np.float32)
    wide[0] = 1e5
    assert np.array_equal(at_half_precision(wide), wide)
    memory = NonParametricMemory(DIM, tmp_path / "store", max_entries=256)
    memory.MAX_KEY_NORM = float("inf")
    for i, key in enumerate([*_keys(5), wide]):
        memory.add(key, i, f"t{i}", provenance=EntryProvenance(source_id="s", principal="her"))
    assert memory.persist()
    assert np.load(tmp_path / "store.snapshot.npy").dtype == np.float32


def test_a_file_kept_at_full_precision_before_reads_unchanged_but_held_at_half(tmp_path) -> None:
    keys = _keys(30)
    memory = _filled(tmp_path / "store", keys)
    memory._keys[:30] = keys
    memory.MAX_KEY_NORM = float("inf")
    assert memory.persist()
    assert np.load(tmp_path / "store.snapshot.npy").dtype == np.float32, "keys not at half precision are kept whole"
    again = NonParametricMemory(DIM, tmp_path / "store", max_entries=256)
    assert len(again) == 30
    assert _by_token(again) == {i: key.tobytes() for i, key in enumerate(at_half_precision(keys))}


def test_persistence_copies_bounded_key_blocks(tmp_path, monkeypatch) -> None:
    from core.brain import nonparametric_memory as store

    dim = 16_384
    memory = NonParametricMemory(dim, tmp_path / "store")
    key = np.zeros(dim, dtype=np.float32)
    key[0] = 0.5
    provenance = EntryProvenance(source_id="fixture", principal="her")
    for token in range(70):
        assert memory.add(key, token, str(token), provenance=provenance)
    checked = []
    half_precision = store.held_at_half_precision

    def measure(block):
        checked.append(block.nbytes)
        assert not np.shares_memory(memory._keys, block)
        return half_precision(block)

    monkeypatch.setattr(store, "held_at_half_precision", measure)
    assert memory.persist()
    assert len(checked) > 1 and sum(checked) == 70 * key.nbytes and max(checked) <= 2 * 1024**2
    assert len(NonParametricMemory(dim, tmp_path / "store")) == 70


def test_mid_save_update_keeps_the_previous_durable_generation(tmp_path, monkeypatch) -> None:
    from core.brain import nonparametric_memory as store

    path = tmp_path / "store"
    memory = _filled(path, _keys(3))
    assert memory.persist()
    half_precision = store.held_at_half_precision

    def update(block):
        assert memory.add(_keys(1, seed=211)[0], 9, "new", provenance=EntryProvenance(source_id="update"))
        return half_precision(block)

    with monkeypatch.context() as patch:
        patch.setattr(store, "held_at_half_precision", update)
        assert not memory.persist()
    assert len(NonParametricMemory(DIM, path)) == 3
    assert memory.persist()
    assert len(NonParametricMemory(DIM, path)) == 4


def test_a_wide_legacy_key_prevents_rounding_in_other_load_blocks(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(NonParametricMemory, "_key_block_rows", lambda _self: 3)
    monkeypatch.setattr(NonParametricMemory, "MAX_KEY_NORM", float("inf"))
    path = tmp_path / "store"
    keys = _keys(7)
    memory = _filled(path, keys)
    wide = np.zeros(DIM, dtype=np.float32)
    wide[0] = 1e5
    assert memory.add(wide, 7, "wide", weight=0.0, provenance=EntryProvenance(source_id="fixture"))
    memory._keys[:7] = keys
    assert memory.persist()
    reopened = NonParametricMemory(DIM, path)
    assert reopened._token_ids[-1] == 7
    assert _by_token(reopened) == _by_token(memory)
