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
from functools import lru_cache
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



def partial_observation_phase() -> None:
    """Compare public replay with direct bounded strategy enumeration on fresh tasks."""
    sys.path.insert(0, str(ROOT))
    from core.cognition.finite_trace_acquisition import PublicHistoryInstrument, PublicObservation
    from core.cognition.finite_trace_model import FiniteTraceSpec
    from core.cognition.observed_task_learning import ObservedTask, replay_observed_task

    checked_branches = refused = 0
    for seed in range(32):
        rng = random.Random(seed)
        transitions = {str(i): {a: str(rng.randrange(i)) for a in ("route", "revise", "inspect")}
                       for i in range(2, 10)}
        transitions.update({"0": {}, "1": {}, "start": {"sample": "8"}})
        readings = {
            key: {"observation": f"group {int(key) // 2}" if options and key.isdigit() else key,
                  "terminal": {"0": -1, "1": 1}.get(key), "legal_actions": sorted(options)}
            for key, options in transitions.items()
        }
        trace = FiniteTraceSpec.model_validate({
            "start": "start", "states": readings,
            "observations": [{"before": name, "action": action, "after": dest}
                             for name, options in transitions.items() for action, dest in options.items()]
                            + [{"before": "start", "action": "sample", "after": "9"}],
            "outcome_inventories": [{"state": "start", "action": "sample", "successors": ["8", "9"]}],
        })
        task = ObservedTask.from_trace(trace)

        @lru_cache(maxsize=None)
        def can_finish(possible: frozenset[str], remaining: int) -> bool:
            if possible == {"1"}:
                return True
            if "0" in possible or not remaining:
                return False
            shared = set.intersection(*(set(transitions[name]) for name in possible))
            for action in shared:
                by_reading: dict[str, set[str]] = {}
                for name in possible:
                    dest = transitions[name][action]
                    by_reading.setdefault(readings[dest]["observation"], set()).add(dest)
                if all(can_finish(frozenset(states), remaining - 1) for states in by_reading.values()):
                    return True
            return False

        bound = next((limit + 1 for limit in range(9) if can_finish(frozenset({"8", "9"}), limit)), None)
        for branch in ("8", "9"):
            state = "start"
            attempts = 0

            def reset() -> PublicObservation:
                nonlocal state
                state = "start"
                return PublicObservation(trace.states[state])

            def attempt(action: str) -> tuple[bool, PublicObservation]:
                nonlocal state, attempts
                attempts += 1
                state = branch if state == "start" and action == "sample" else transitions[state][action]
                return True, PublicObservation(trace.states[state])

            instrument = PublicHistoryInstrument(reset, attempt)
            if bound:
                short = replay_observed_task(task, instrument, lambda: state == "1", max_actions=bound - 1)
                if short["status"] != "unresolved" or attempts:
                    raise RuntimeError(f"{seed=} {branch=} used an insufficient action bound")
            actual = replay_observed_task(task, instrument, lambda: state == "1", max_actions=bound or 9)
            if bound:
                if actual["status"] != "verified" or not 0 < attempts <= bound:
                    raise RuntimeError(f"{seed=} {branch=} disagreed with the feasible bound")
                checked_branches += 1
            else:
                if actual["status"] != "unresolved" or attempts:
                    raise RuntimeError(f"{seed=} {branch=} acted without a policy")
                refused += 1
    if not checked_branches or not refused:
        raise RuntimeError("need both provable routes and negative cases")
    print(json.dumps({"phase": "partial_observation", "seeds": 32, "verified_branches": checked_branches,
                      "refused_branches": refused}))


def main() -> None:
    if len(sys.argv) > 1:
        if sys.argv[1] not in ("train", "transfer", "changed", "partial") or "AURA_STATE_ROOT" not in os.environ:
            raise SystemExit("run without arguments")
        if sys.argv[1] == "partial":
            partial_observation_phase()
        else:
            phase(sys.argv[1])
        return
    runs = []
    with tempfile.TemporaryDirectory() as directory:
        env = {k: v for k, v in os.environ.items() if not k.startswith("AURA_")}
        env.update(AURA_STATE_ROOT=directory, AURA_PATHS__HOME_DIR=directory, AURA_LOG_DIR=directory,
                   AURA_TEST_MODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        for mode in ("train", "transfer", "changed", "partial"):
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
