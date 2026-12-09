"""Her one-shot memory kept on disk and in bounds: loading it, persisting it, and which entry goes first when it is full.

Lifted whole out of `nonparametric_memory`. Every name taken from it is imported at
CALL time: that module imports this one to build the class, and a test that
patches a name on it has to reach the code that reads it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Any

from core.runtime.atomic_writer import durable_replace


_SNAPSHOT_FOOTER = struct.Struct(">Q8s")
_SNAPSHOT_MAGIC = b"AURAKNN4"


def _read_snapshot(handle: Any, np: Any) -> tuple[dict[str, Any], Any]:
    """Read metadata and map its matrix through one open file description."""
    handle.seek(-_SNAPSHOT_FOOTER.size, os.SEEK_END)
    footer = handle.tell()
    raw_footer = handle.read(_SNAPSHOT_FOOTER.size)
    if len(raw_footer) != _SNAPSHOT_FOOTER.size:
        raise ValueError("non-parametric snapshot ended while reading its footer")
    size, magic = _SNAPSHOT_FOOTER.unpack(raw_footer)
    if magic != _SNAPSHOT_MAGIC or not 0 < size < footer:
        raise ValueError("non-parametric snapshot footer is invalid")
    metadata_offset = footer - size
    handle.seek(0)
    if np.lib.format.read_magic(handle) != (2, 0):
        raise ValueError("non-parametric snapshot matrix has an unsupported format")
    shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
    offset = handle.tell()
    if (fortran_order or len(shape) != 2 or not all(dimension >= 0 for dimension in shape)
            or dtype not in (np.dtype(np.float16), np.dtype(np.float32))
            or offset + math.prod(shape) * dtype.itemsize != metadata_offset):
        raise ValueError("non-parametric snapshot matrix disagrees with its manifest")
    handle.seek(metadata_offset)
    metadata = json.loads(handle.read(size))
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 4:
        raise ValueError("non-parametric snapshot has an unsupported manifest")
    keys = np.memmap(handle, dtype=dtype, mode="r", offset=offset, shape=shape)
    return metadata, keys


class _StoreChangedDuringPersistence(RuntimeError):
    """The snapshot no longer owns the selected key rows."""


class _KeepsItsStoreOnDiskAndInBounds:
    """Lifted whole out of NonParametricMemory; see nonparametric_memory.py."""

    def _key_block_rows(self) -> int:
        """Bound each transient float32 key block to 2 MiB or one row."""
        return max(1, (2 * 1024**2) // (self._dim * 4))

    def _ensure_capacity(self, needed: int) -> None:
        from .nonparametric_memory import (
            np,
        )

        if needed <= self._capacity:
            return
        new_capacity = min(self._max, max(needed, self._capacity * 2))
        keys = np.empty((new_capacity, self._dim), dtype=np.float32)
        norms = np.empty(new_capacity, dtype=np.float32)
        keys[: self._size] = self._keys[: self._size]
        norms[: self._size] = self._key_norms[: self._size]
        self._keys = keys
        self._key_norms = norms
        self._capacity = new_capacity

    def _evict_one_for_incoming(self) -> None:
        from .nonparametric_memory import (
            np,
        )

        n = self._size
        if n == 0:
            return
        now = time.time()
        gravity = np.array(
            [self._weights[i] * math.exp(-(now - self._ts[i]) / (14 * 24 * 3600.0)) for i in range(n)]
        )
        drop = int(np.argmin(gravity))
        if drop < n - 1:
            self._keys[drop : n - 1] = self._keys[drop + 1 : n]
            self._key_norms[drop : n - 1] = self._key_norms[drop + 1 : n]
        # Every per-row list moves with the rows. The provenance list did not, so after one eviction each later row
        # carried the principal and source of the row before it, which is what decides who may read it; and the
        # dedup index kept pointing one row past every entry after the drop, so a replay rewrote a neighbour.
        for values in (self._token_ids, self._tokens, self._weights, self._ts, self._provenance):
            values.pop(drop)
        self._content_keys = {key: (row - 1 if row > drop else row)
                              for key, row in self._content_keys.items() if row != drop}
        self._size -= 1
        self._stats["evicted"] += 1

    def _load(self) -> None:
        """Read a persisted generation, or start fresh. Never a hybrid.

        A snapshot places its matrix and manifest in the same file and
        replaces them together. Older paired saves remain readable when their
        manifest proves which keys they belong to.

        ``848cf532`` — the loader trusted the files after checking rank,
        width and list lengths. Everything else is validated now: schema,
        declared dim, store identity, finite and bounded keys, weights,
        timestamps, token-id range.

        ``1d1d0bfd`` — ``np.load`` materialised the entire persisted matrix
        before the entry count was capped, so a stale or replaced file could
        allocate far past ``max_entries``. It is memory-mapped, sliced, then
        copied.
        """
        from .nonparametric_memory import (
            _provenance_from_mapping,
            _streamed_keys_digest,
            at_half_precision,
            identity_from_mapping,
            np,
            record_degradation,
        )

        snapshot_path = self._path.with_suffix(".snapshot.npy")
        keys_path, metadata_path = self._path.with_suffix(".keys.npy"), self._path.with_suffix(".meta.json")
        keys = None
        try:
            try:
                snapshot = snapshot_path.open("rb")
            except FileNotFoundError:
                if not (keys_path.exists() and metadata_path.exists()):
                    return
                meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            else:
                with snapshot:
                    meta, keys = _read_snapshot(snapshot, np)
            if not isinstance(meta, dict):
                raise ValueError("non-parametric memory metadata is not an object")
            if int(meta.get("schema_version", 0) or 0) < 3:
                # A generation written before the manifest existed cannot be
                # paired safely with its keys file. Starting fresh loses a
                # cache; loading it risks pairing across generations.
                record_degradation(
                    "nonparametric_memory_load",
                    ValueError("persisted store predates the generation manifest"),
                    severity="info",
                )
                return
            if int(meta.get("dim", -1)) != self._dim:
                raise ValueError("persisted dim does not match this store")

            saved_identity = identity_from_mapping(meta.get("identity"), dim=self._dim)
            if saved_identity is None:
                raise ValueError("persisted store carries no readable identity")
            compatible, why = self._identity.compatible_with(saved_identity)
            if not compatible:
                # Same width, different model. Reading it would combine one
                # model's vectors with another's token ids (CP126 aba3eb39).
                record_degradation(
                    "nonparametric_memory_load",
                    ValueError(f"refusing incompatible store: {why}"),
                    severity="warning",
                )
                return

            # Memory-mapped, so the cap applies before the allocation.
            if keys is None:
                keys = np.load(keys_path, mmap_mode="r")
            if keys.ndim != 2 or keys.shape[1] != self._dim:
                raise ValueError("persisted keys do not have the declared shape")
            if keys.dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
                raise ValueError("persisted keys have an unsupported dtype")
            digest = str(meta.get("keys_sha256") or "")
            token_ids = list(meta.get("token_ids", []))
            tokens = list(meta.get("tokens", []))
            weights = list(meta.get("weights", []))
            timestamps = list(meta.get("ts", []))
            provenance_rows = list(meta.get("provenance", []))
            lengths = {
                len(keys), len(token_ids), len(tokens), len(weights), len(timestamps)
            }
            if len(lengths) != 1 or not lengths or next(iter(lengths)) <= 0:
                raise ValueError("non-parametric memory persistence metadata is inconsistent")

            total = next(iter(lengths))
            if len(digest) != 64 or digest != _streamed_keys_digest(keys, rows_per_block=self._key_block_rows()):
                # The manifest names a keys file this is not — a torn publish
                # or a replaced file. Refusing is the whole point of writing
                # the digest. Streamed from the memory map so verifying it
                # does not undo the bounded read.
                raise ValueError("persisted keys do not match the manifest digest")
            order = self._retention_order(weights, timestamps, total)
            count = min(total, self._max)
            keep = order[:count]

            capacity = min(max(64, count), self._max)
            new_keys = np.empty((capacity, self._dim), dtype=np.float32)
            new_norms = np.empty(capacity, dtype=np.float32)
            rows_per_block = self._key_block_rows()
            largest = 0.0
            for start in range(0, count, rows_per_block):
                stop = min(start + rows_per_block, count)
                block = new_keys[start:stop]
                block[:] = keys[keep[start:stop]]
                if not np.all(np.isfinite(block)):
                    raise ValueError("non-parametric memory persisted keys are non-finite")
                largest = max(largest, float(np.max(np.abs(block))))
            # Preserve the saved matrix's previous precision rule even when
            # a wide key appears in the final block.
            can_compact = keys.dtype != np.float16 and largest <= float(np.finfo(np.float16).max)
            for start in range(0, count, rows_per_block):
                stop = min(start + rows_per_block, count)
                block = new_keys[start:stop]
                if can_compact:
                    block[:] = at_half_precision(block)
                norms = np.einsum("ij,ij->i", block, block)
                if not np.all(np.isfinite(norms)) or float(np.max(norms, initial=0.0)) > self.MAX_KEY_NORM:
                    raise ValueError("non-parametric memory persisted keys overflow their norms")
                new_norms[start:stop] = norms

            new_token_ids = [int(token_ids[i]) for i in keep]
            if not all(self._token_id_in_vocabulary(t) for t in new_token_ids):
                raise ValueError("non-parametric memory persisted token ids are out of vocabulary")
            new_tokens = [str(tokens[i]) for i in keep]
            new_weights = [self._clamped_weight(weights[i]) for i in keep]
            new_ts = [float(timestamps[i]) for i in keep]
            if not all(math.isfinite(t) and t > 0.0 for t in new_ts):
                raise ValueError("non-parametric memory persisted timestamps are invalid")
            new_provenance = [
                _provenance_from_mapping(
                    provenance_rows[i] if i < len(provenance_rows) else None
                )
                for i in keep
            ]


            saved_tolerance = meta.get("exact_tolerance")
            try:
                new_tolerance = float(saved_tolerance) if saved_tolerance is not None else None
            except (TypeError, ValueError):
                # not a failure: a saved tolerance that is not a number is none, and the store keeps its own, as it
                # does for one out of range just below
                new_tolerance = None
            if new_tolerance is not None and not (math.isfinite(new_tolerance) and 0.0 <= new_tolerance < 1.0):
                new_tolerance = None
            new_exact_observations = int(meta.get("exact_observations", 0) or 0) if new_tolerance is not None else 0
            if new_exact_observations < 0:
                raise ValueError("the persisted exact match calibration has a negative observation count")
            saved_mu = meta.get("query_mu")
            new_mu = None
            new_mu_n = 0
            if isinstance(saved_mu, list) and len(saved_mu) == self._dim:
                candidate_mu = np.asarray(saved_mu, dtype=np.float32)
                if np.all(np.isfinite(candidate_mu)):
                    new_mu = candidate_mu
                    new_mu_n = max(0, min(10_000, int(meta.get("query_mu_n", 0) or 0)))

            content_index = self._content_index(new_keys[:count], new_token_ids, new_provenance)
            with self._lock:
                self._capacity = capacity
                self._keys = new_keys
                self._key_norms = new_norms
                self._token_ids = new_token_ids
                self._tokens = new_tokens
                self._weights = new_weights
                self._ts = new_ts
                self._provenance = new_provenance
                self._size = count
                if new_mu is not None:
                    self._query_mu = new_mu
                    self._query_mu_n = new_mu_n
                    self._mean_generation += 1
                self._exact_tolerance = new_tolerance
                self._exact_observations = new_exact_observations
                self._content_keys = content_index
                self._content_generation += 1
                self._identity_cache = None
        except (OSError, ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError) as exc:
            record_degradation("nonparametric_memory_load", exc)
        finally:
            if keys is not None and hasattr(keys, "_mmap"):
                try:
                    keys._mmap.close()
                # not a failure: a mapping already closed is the state this is reaching.
                except (AttributeError, OSError, ValueError):
                    pass

    def _retention_order(self, weights: list[Any], timestamps: list[Any], total: int) -> list[int]:
        """Rows to keep, best first, by the SAME gravity eviction uses.

        Loading an oversized store kept the last N records while live
        eviction dropped the lowest weight-times-recency, so retention after
        a restart differed from retention during a run (CP126 ``4d9d6616``).
        """
        now = time.time()
        scored: list[tuple[float, int]] = []
        for i in range(total):
            weight = self._clamped_weight(weights[i] if i < len(weights) else 0.0)
            try:
                age = now - float(timestamps[i])
            except (TypeError, ValueError, IndexError):
                age = float("inf")
            if not math.isfinite(age) or age < 0.0:
                # A future or unreadable timestamp cannot be trusted to rank
                # anything; it goes last rather than winning by accident.
                age = float("inf")
            gravity = weight * math.exp(-min(age, 1e9) / (14 * 24 * 3600.0))
            scored.append((gravity, i))
        scored.sort(key=lambda row: (-row[0], row[1]))
        return [index for _gravity, index in scored]



    def persist(self) -> bool:
        """Write one checked generation in bounded blocks, or defer to the in-flight writer."""
        from .nonparametric_memory import (
            held_at_half_precision,
            np,
            record_degradation,
            tempfile,
        )

        temporary_snapshot: Path | None = None
        with self._persist_lock:
            if self._persisting:
                return False
            self._persisting = True
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                shape = (self._size, self._dim)
                generation = int(self._content_generation)
                provenance = tuple(self._provenance)
                meta = {
                    "schema_version": 4,
                    "generation": generation,
                    "dim": self._dim,
                    "identity": self._identity.to_dict(),
                    "saved_at": time.time(),
                    "token_ids": list(self._token_ids),
                    "tokens": list(self._tokens),
                    "weights": list(self._weights),
                    "ts": list(self._ts),
                    "query_mu": [float(v) for v in self._query_mu],
                    "query_mu_n": int(self._query_mu_n),
                    "exact_tolerance": self._exact_tolerance,
                    "exact_observations": int(self._exact_observations),
                }
            meta["provenance"] = [record.to_dict() for record in provenance]
            rows_per_block = self._key_block_rows()
            starts = range(0, shape[0], rows_per_block)

            def check_generation() -> None:
                if generation != self._content_generation:
                    raise _StoreChangedDuringPersistence("memory changed during the save")

            def read_block(start: int) -> Any:
                with self._lock:
                    check_generation()
                    return self._keys[start:min(start + rows_per_block, shape[0])].copy()

            compact = all(held_at_half_precision(read_block(i)) for i in starts)
            dtype = np.dtype(np.float16 if compact else np.float32)
            digest = hashlib.sha256()
            snapshot_path = self._path.with_suffix(".snapshot.npy")
            with tempfile.NamedTemporaryFile(dir=self._path.parent, suffix=".npy", delete=False) as handle:
                temporary_snapshot = Path(handle.name)
                np.lib.format.write_array_header_2_0(handle, {
                    "descr": np.lib.format.dtype_to_descr(dtype), "fortran_order": False, "shape": shape,
                })
                for i in starts:
                    block = read_block(i)
                    digest.update(memoryview(block).cast("B"))
                    handle.write(memoryview(np.asarray(block, dtype=dtype)).cast("B"))
                meta["keys_sha256"] = digest.hexdigest()
                encoded = json.dumps(meta, separators=(",", ":")).encode("utf-8")
                handle.write(encoded)
                handle.write(_SNAPSHOT_FOOTER.pack(len(encoded), _SNAPSHOT_MAGIC))
                handle.flush()
                os.fsync(handle.fileno())
            with self._lock:
                check_generation()
            durable_replace(temporary_snapshot, snapshot_path)
            temporary_snapshot = None
            return True
        except _StoreChangedDuringPersistence as exc:
            record_degradation("nonparametric_memory_persist", exc, severity="info",
                               action="kept the previous generation for the next save")
            return False
        except self._ERRORS as exc:
            record_degradation("nonparametric_memory_persist", exc)
            return False
        finally:
            with self._persist_lock:
                self._persisting = False
            # A failed write left its temporary file behind every time.
            if temporary_snapshot is not None:
                try:
                    # Through the gateway: this is a file this process
                    # created and must remove, and the gateway is where
                    # deletions are governed.
                    from core.runtime.file_write_gateway import get_file_write_gateway

                    get_file_write_gateway().delete_file(
                        temporary_snapshot, source="brain.nonparametric_memory.persist_cleanup"
                    )
                except (ImportError, OSError, RuntimeError, ValueError) as cleanup_exc:
                    record_degradation(
                        "nonparametric_memory_persist",
                        cleanup_exc,
                        severity="info",
                        action="left a temporary persistence file behind",
                    )


