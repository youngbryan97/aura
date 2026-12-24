#!/usr/bin/env python3
"""Two small worlds are solved and kept, with unrelated ones solved after them. Then both are met again as parts of one new, larger world.

Every place, action and reading has another name the second time. The judge below works each place out from the endings back and imports
nothing of Aura's. Run from a clean checkout with Python 3.12, numpy and pydantic. It reads and writes no resident state.

    python tools/check_worlds_inside_a_world.py [FIRST_SEED] [HOW_MANY]
"""
from __future__ import annotations

import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PLACES, ABOVE, UNRELATED = 9, 4, 15


def part(rng: random.Random, places: int = PLACES) -> list[dict]:
    """A world of places in order. Each leads only to earlier ones, and the first two are endings."""
    rows = [{"owner": "hers", "terminal": -1, "to": []}, {"owner": "hers", "terminal": 1, "to": []}]
    for i in range(2, places):
        rows.append({"owner": rng.choice(("hers", "against")), "terminal": None, "to": [i - 1, rng.randrange(i), rng.randrange(i)]})
    return rows


def joined(rng: random.Random, first: list[dict], second: list[dict]) -> list[dict]:
    """Both parts whole, with new places above them that lead into either."""
    rows = [dict(row) for row in first] + [{**row, "to": [at + len(first) for at in row["to"]]} for row in second]
    roots = [len(first) - 1, len(rows) - 1]
    for i in range(ABOVE):
        to = roots if i == 0 else [len(rows) - 1, rng.randrange(len(rows)), rng.randrange(len(rows))]
        rows.append({"owner": rng.choice(("hers", "against")), "terminal": None, "to": list(to)})
    return rows


def told(rows: list[dict], rng: random.Random) -> tuple[dict, list[str]]:
    """The same places under names drawn for this telling, in an order drawn for it."""
    drawn = iter(rng.sample(range(10**6), 5 * len(rows)))
    names = [f"n{next(drawn)}" for _ in rows]
    states = {}
    for i in rng.sample(range(len(rows)), len(rows)):
        row = rows[i]
        states[names[i]] = {"observation": f"r{next(drawn)}", "owner": row["owner"], "terminal": row["terminal"],
                            "transitions": {f"a{next(drawn)}": names[at] for at in row["to"]}}
    return {"states": states, "start": names[-1]}, names


def judge(rows: list[dict]) -> list[tuple]:
    """What each place is worth, how many steps are left and which ways on are best, from the endings back."""
    worth: list[tuple] = []
    for row in rows:
        if row["terminal"] is not None:
            worth.append((row["terminal"], 0, frozenset()))
            continue
        side = 1 if row["owner"] == "hers" else -1
        ways = [worth[at][:2] for at in row["to"]]
        best = max(ways, key=lambda pair: (side * pair[0], -side * pair[0] * pair[1]))
        worth.append((best[0], best[1] + 1, frozenset(i for i, pair in enumerate(ways) if pair == best)))
    return worth


def kinds(rows: list[dict]) -> list[str]:
    """A name for everything that can happen from a place, so that places of different worlds can be compared."""
    shapes: list[str] = []
    for row in rows:
        below = sorted({shapes[at] for at in row["to"]})
        shapes.append(sha256(json.dumps([row["owner"] if row["to"] else "", row["terminal"], below]).encode()).hexdigest())
    return shapes


def right(proof: dict, world: dict, names: list[str], rows: list[dict]) -> int:
    """How many places have the judge's value, its number of steps and exactly its best ways on."""
    count = 0
    for name, (value, steps, best) in zip(names, judge(rows), strict=True):
        ways = list(world["states"][name]["transitions"])
        count += (tuple(proof["outcomes"][proof["class_by_state"][name]]) == (value, steps)
                  and set(proof["optimal_actions_by_state"][name]) == {ways[i] for i in best})
    return count


def measure(first_seed: int, how_many: int) -> dict:
    sys.path.insert(0, str(ROOT))
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.finite_state_abstraction import (
        FiniteObservationWorld,
        abstract_finite_outcomes,
    )

    def solve(rows: list[dict], rng: random.Random, memory) -> tuple[dict, dict, list[str], float]:
        world, names = told(rows, rng)
        model = FiniteObservationWorld.model_validate(world)
        began = time.perf_counter()
        proof = abstract_finite_outcomes(model, memory=memory)
        return proof, world, names, time.perf_counter() - began

    count = dict.fromkeys(("worlds", "places", "right", "decision_kinds_met_before", "taken_from_memory", "worlds_with_all_of_them_known", "same_as_unaided",
                           "changed_places", "changed_right", "changed_taken_from_memory", "changed_kinds_met_before"), 0)
    known, fresh = [], []
    for seed in range(first_seed, first_seed + how_many):
        rng = random.Random(seed)
        store = Path(os.environ["AURA_STATE_ROOT"]) / f"{seed}.sqlite"
        two = part(rng), part(rng)
        solved = [*two, *(part(rng, rng.randrange(3, PLACES)) for _ in range(UNRELATED))]
        for rows in solved:
            solve(rows, rng, FiniteOutcomeMemory(store))
        whole = joined(rng, *two)
        met = {kind for rows in solved for kind in kinds(rows)}
        kept = {kind for kind, row in zip(kinds(whole), whole, strict=True) if row["to"] and kind in met}
        before = store.with_suffix(".before")
        shutil.copyfile(store, before)
        memory = FiniteOutcomeMemory(store)
        proof, world, names, took = solve(whole, rng, memory)
        unaided = abstract_finite_outcomes(FiniteObservationWorld.model_validate(world))
        count["worlds"] += 1
        count["places"] += len(whole)
        count["right"] += right(proof, world, names, whole)
        count["same_as_unaided"] += proof == unaided
        count["decision_kinds_met_before"] += len(kept)
        count["taken_from_memory"] += memory.reused_decisions
        count["worlds_with_all_of_them_known"] += memory.reused_decisions >= len(kept)
        known.append(took)
        fresh.append(solve(whole, rng, None)[3])
        # One place of the second part changes sides. What lies above it is another world now, and what lies below it is not.
        changed = [dict(row) for row in whole]
        at = PLACES + rng.randrange(2, PLACES)
        changed[at]["owner"] = "hers" if changed[at]["owner"] == "against" else "against"
        memory = FiniteOutcomeMemory(before)
        proof, world, names, _ = solve(changed, rng, memory)
        alone = {shape for shape, row in zip(kinds(changed), changed, strict=True) if row["to"] and shape in met}
        count["changed_places"] += len(changed)
        count["changed_right"] += right(proof, world, names, changed)
        count["changed_taken_from_memory"] += memory.reused_decisions
        count["changed_kinds_met_before"] += len(alone)
    return {**count, "ms_with_memory": round(1000 * median(known), 2), "ms_without": round(1000 * median(fresh), 2)}


def main() -> None:
    first, how_many = int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 16
    with tempfile.TemporaryDirectory() as directory:
        for name in [name for name in os.environ if name.startswith("AURA_")]:
            del os.environ[name]
        os.environ.update(AURA_STATE_ROOT=directory, AURA_PATHS__HOME_DIR=directory, AURA_LOG_DIR=directory, AURA_TEST_MODE="1",
                          OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        result = measure(first, how_many)
    print(json.dumps({"revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                      "python": platform.python_version(), "seeds": [first, first + how_many - 1], **result}, indent=2))
    if (result["right"], result["changed_right"], result["taken_from_memory"], result["changed_taken_from_memory"]) != (
            result["places"], result["changed_places"], result["decision_kinds_met_before"], result["changed_kinds_met_before"]):
        raise SystemExit("a place came out wrong, or something met before was not known again")


if __name__ == "__main__":
    main()
