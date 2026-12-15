"""Run a bounded local acquisition comparison with hidden outcomes and no model."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable, Iterator
from itertools import zip_longest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.learning.active_procedure import compile_observation_pool, what_to_observe  # noqa: E402
from core.learning.procedure_induction import PRIMITIVE_SET_SHA, ProcedureInducer, TaskInstance  # noqa: E402

Row = tuple[Any, ...]
Reference = Callable[[Row], Any]


def fixtures(seed: int) -> Iterator[tuple[str, tuple[Row, ...], tuple[Row, ...], Reference]]:
    rng = random.Random(seed)

    def sequence(low: int, high: int) -> tuple[int, ...]:
        return tuple(rng.randrange(low, high) for _ in range(rng.randrange(2, 6)))

    families = (
        ("calibration", lambda: tuple(rng.randrange(-6, 10) for _ in range(3)),
         lambda row: row[0] * (row[1] - row[2])),
        ("sensor_clearance", lambda: (sequence(-9, 10),), lambda row: max(row[0]) - min(row[0])),
        ("token_transformation", lambda: (sequence(0, 7),), lambda row: tuple(reversed(row[0][1:]))),
        ("inventory_reconciliation", lambda: (sequence(0, 7),), lambda row: len(set(row[0]))),
        ("resource_scheduling", lambda: (sequence(1, 14), rng.randrange(1, 11)),
         lambda row: sum(row[0]) // row[1]),
    )
    for name, sample, ground_truth in families:
        rows: dict[Row, None] = {}
        while len(rows) < 30:
            rows.setdefault(sample(), None)
        ordered = tuple(rows)
        yield name, ordered[:18], ordered[18:], ground_truth


def run(seed: int, count: int) -> dict:
    if not 1 <= count <= 256:
        raise ValueError("declare from 1 through 256 seeds")
    attempts = []
    for index in range(seed, seed + count):
        for family, rows, hidden, reference in fixtures(index):
            expected = [reference(row) for row in hidden]
            for arm in ("fixed_order", "discriminating_rebuilt", "discriminating_reused", "two_observation_policy"):
                clocks = time.process_time()
                observations: tuple[TaskInstance, ...] = ()
                reuses_pool = arm in {"discriminating_reused", "two_observation_policy"}
                pool = compile_observation_pool(rows) if reuses_pool else None
                evaluations = pool.evaluated if pool else 0
                stopped = "observation_limit"
                for probe_index in range(2):
                    if arm == "fixed_order":
                        probe = rows[probe_index]
                    else:
                        if pool is None:
                            consumed = {row.inputs for row in observations}
                            choice = what_to_observe(observations, tuple(row for row in rows if row not in consumed))
                            evaluations += choice.evaluated
                        else:
                            horizon = 2 - probe_index if arm == "two_observation_policy" else 1
                            choice = pool.choose(observations, observations_left=horizon)
                        probe = choice.probe
                        if probe is None:
                            stopped = "pool_consensus" if choice.consensus else "selection_unresolved"
                            break
                    observations += (TaskInstance(probe, reference(probe)),)
                fitting = ProcedureInducer().induce(observations)
                actual = [fitting.program.run(row) for row in hidden] if fitting.program is not None else []
                correct = sum(type(a) is type(b) and a == b for a, b in zip_longest(actual, expected))
                attempts.append({
                    "seed": index, "family": family, "arm": arm, "held_out": len(hidden),
                    "observed": [item.inputs for item in observations], "selection_end": stopped,
                    "held_out_correct": correct, "pool_evaluations": evaluations,
                    "fit_applications": fitting.programs_considered, "cpu_s": time.process_time() - clocks,
                    "program": fitting.program.to_dict() if fitting.program else None,
                })
    return {
        "schema": "aura.observation_acquisition_pilot.v1",
        "sample_budget": 2, "seed": seed, "seed_count": count, "primitive_set": PRIMITIVE_SET_SHA,
        "scope": "local pure finite simulation with separately computed holdout outputs",
        "attempts": attempts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(run(args.seed, args.count), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
