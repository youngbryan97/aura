"""Freeze a paraphrase-cluster split before any binder outputs are graded.

Supply a JSON manifest with an embedding revision, a representation recipe,
and rows of {id, embedding, role, family?}. Roles are "exposed" for cases
already read during development and "candidate" for new ones. A family can
record an independently annotated construction shared across wording.
Each row represents a complete replay case, including its continuations.

Generate embeddings offline with a pinned encoder. Mask instance values
such as names, paths, quoted bodies, and numbers when encoding the wording.
Keep the same representation for exposed and candidate cases. Check sample
clusters for semantic coherence before freezing the threshold and split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def _components(vectors: np.ndarray, families: Sequence[str], threshold: float) -> list[list[int]]:
    """Join all pairs above the threshold, including chains of paraphrases."""
    links = list(range(len(families)))

    def root(node: int) -> int:
        while links[node] != node:
            links[node] = links[links[node]]
            node = links[node]
        return node

    def join(left: int, right: int) -> None:
        left, right = root(left), root(right)
        if left != right:
            links[max(left, right)] = min(left, right)

    first: dict[str, int] = {}
    for index, family in enumerate(families):
        if family:
            join(index, first.setdefault(family, index))
    for start in range(0, len(vectors), 128):
        similarity = vectors[start:start + 128] @ vectors.T
        for local_index, end in zip(*np.where(similarity >= threshold), strict=True):
            earlier = start + int(local_index)
            if earlier < end:
                join(earlier, int(end))
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(families)):
        groups[root(index)].append(index)
    return list(groups.values())


def split(manifest: dict[str, Any], *, threshold: float, fraction: float, seed: int) -> dict[str, Any]:
    """Reserve connected components together. Cases joined to exposure cannot be blind."""
    if not 0 < threshold <= 1 or not 0 < fraction <= 1:
        raise ValueError("threshold and fraction must be in (0, 1]")
    embedding_revision = manifest["embedding_revision"]
    recipe = manifest["representation"]
    if any(not isinstance(value, str) or not value.strip() for value in (embedding_revision, recipe)):
        raise ValueError("an embedding revision and representation recipe are required")
    rows = sorted(manifest["rows"], key=lambda row: row["id"])
    ids = [row["id"] for row in rows]
    families = [row.get("family", "") for row in rows]
    if (not ids or len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids)
            or any(not isinstance(family, str) for family in families)
            or any(row["role"] not in ("exposed", "candidate") for row in rows)):
        raise ValueError("expected distinct IDs, optional family strings, and recognized roles")
    vectors = np.array([row["embedding"] for row in rows], dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
        raise ValueError("expected finite equal-width embeddings")
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("embedding lengths must be finite and nonzero")
    clusters = _components(vectors / lengths[:, None], families, threshold)
    recorded = []
    for component in clusters:
        members = [ids[index] for index in component]
        exposed = [ids[index] for index in component if rows[index]["role"] == "exposed"]
        key = hashlib.sha256(json.dumps([seed, members], ensure_ascii=False).encode()).hexdigest()
        role = "exposed" if exposed else "holdout" if int(key, 16) < fraction * (1 << 256) else "development"
        recorded.append({"role": role, "members": members, "prior_exposure": exposed})
    return {
        "schema": "aura.binder_cluster_holdout.v1",
        "embedding_revision": embedding_revision,
        "representation": recipe,
        "cosine_threshold": threshold,
        "holdout_fraction": fraction,
        "seed": seed,
        "clusters": recorded,
    }


def _replay_subset(suite: dict[str, Any], holdout: set[str]) -> dict[str, Any]:
    """Keep whole conversations in a replay suite, with their existing expectations."""
    rows = suite["cases"]
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or not holdout or not holdout <= set(ids):
        raise ValueError("holdout must name a nonempty subset of distinct replay case IDs")
    return {**suite, "cases": [row for row in rows if row["id"] in holdout]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument("--fraction", required=True, type=float)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--suite", type=Path, help="Binder replay suite with an explicit ID on each case")
    parser.add_argument("--holdout-suite", type=Path, help="Write replayable held-out cases to this path")
    args = parser.parse_args()
    if bool(args.suite) != bool(args.holdout_suite):
        parser.error("--suite and --holdout-suite must be supplied together")
    raw = args.manifest.read_bytes()
    result = split(json.loads(raw), threshold=args.threshold, fraction=args.fraction, seed=args.seed)
    result["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    if args.suite:
        holdout = {i for group in result["clusters"] if group["role"] == "holdout" for i in group["members"]}
        suite = args.suite.read_bytes()
        result["suite_sha256"] = hashlib.sha256(suite).hexdigest()
        subset = _replay_subset(json.loads(suite), holdout)
        with args.holdout_suite.open("x") as file:
            json.dump(subset, file, indent=2, ensure_ascii=False)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
