#!/usr/bin/env python3
"""Run from a clean checkout with Python 3.12, numpy and pydantic. Uses no resident state."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def task(seed: int, prefix: str) -> dict:
    """Every decision is reachable. Some shortcuts duplicate the same successor."""
    rng = random.Random(seed)
    states = {}
    for i in range(18):
        edges = {}
        if i > 1:
            for j, child in enumerate((i - 1, rng.randrange(i - 1), rng.randrange(i))):
                edges[f"{prefix}op{j}"] = f"{prefix}{child}"
        states[f"{prefix}{i}"] = {
            "observation": f"{prefix}sensor{i}", "owner": rng.choice(("hers", "against")) if edges else "hers",
            "terminal": None if edges else (2 * i - 1), "transitions": edges,
        }
    return {"states": states, "start": f"{prefix}17"}


def oracle(world: dict) -> dict:
    """Independent forward enumeration in topological order, no Aura imports."""
    values = {}
    expected = {}
    for name, row in world["states"].items():
        if row["terminal"] is not None:
            values[name] = (row["terminal"], 0)
            expected[name] = (*values[name], [])
            continue
        side = 1 if row["owner"] == "hers" else -1
        choices = {action: values[dest] for action, dest in row["transitions"].items()}
        best = max(choices.values(), key=lambda pair: (side * pair[0], -side * pair[0] * pair[1]))
        values[name] = (best[0], best[1] + 1)
        expected[name] = (*values[name], sorted(action for action, pair in choices.items() if pair == best))
    return expected


def phase(mode: str) -> None:
    sys.path.insert(0, str(ROOT))
    from core.cognition.finite_game_history import FiniteHistoryGame, solve_finite_history
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.finite_trace_model import FiniteTraceSpec, learn_finite_trace

    checks = reused = 0
    for seed in range(16):
        memory = FiniteOutcomeMemory(Path(os.environ["AURA_STATE_ROOT"]) / f"{seed}.sqlite")
        if mode == "train":
            result = solve_finite_history(FiniteHistoryGame.model_validate({"world": task(seed, "board")}), memory=memory)
            if not memory.retained or result["status"] != "proved" or memory.reused_decisions:
                raise RuntimeError(f"seed {seed} failed cold training")
            continue
        world = task(seed, "form")
        states = world["states"]
        if mode == "changed":
            states["form2"]["owner"] = "hers" if states["form2"]["owner"] == "against" else "against"
        trace = FiniteTraceSpec.model_validate({
            "start": world["start"],
            "states": {name: {**{k: v for k, v in row.items() if k != "transitions"},
                              "legal_actions": list(row["transitions"])} for name, row in states.items()},
            "observations": [{"before": name, "action": action, "after": dest} for name, row in states.items()
                             for action, dest in row["transitions"].items()],
        })
        proof = learn_finite_trace(trace, memory=memory)["abstraction"]
        reused += memory.reused_decisions
        if memory.reused_decisions != (16 if mode == "transfer" else 0):
            raise RuntimeError(f"seed {seed} unexpected decision reuse {memory.reused_decisions}")
        for name, expected in oracle(world).items():
            group = proof["class_by_state"][name]
            actual = (*proof["outcomes"][group], proof["optimal_actions"][group])
            if actual != expected:
                raise RuntimeError(f"{seed=} {name=} {actual=} {expected=}")
            checks += 1
    print(json.dumps({"phase": mode, "seeds": 16, "checked_rows": checks, "reused_decisions": reused}))


def main() -> None:
    if len(sys.argv) > 1:
        if sys.argv[1] not in ("train", "transfer", "changed") or "AURA_STATE_ROOT" not in os.environ:
            raise SystemExit("run without arguments")
        phase(sys.argv[1])
        return
    runs = []
    with tempfile.TemporaryDirectory() as directory:
        env = {k: v for k, v in os.environ.items() if not k.startswith("AURA_")}
        env.update(AURA_STATE_ROOT=directory, AURA_PATHS__HOME_DIR=directory, AURA_LOG_DIR=directory,
                   AURA_TEST_MODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        for mode in ("train", "transfer", "changed"):
            output = subprocess.check_output([sys.executable, "-I", str(Path(__file__).resolve()), mode],
                                             cwd=directory, env=env, text=True, timeout=90)
            runs.append(json.loads(output.strip().splitlines()[-1]))
    print(json.dumps({
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--", "core", "tools"], cwd=ROOT)),
        "python": platform.python_version(), "os": platform.system(), "arch": platform.machine(),
        "runs": runs,
    }, indent=2))


if __name__ == "__main__":
    main()
