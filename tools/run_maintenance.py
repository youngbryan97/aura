#!/usr/bin/env python3
"""Stop each process of hers by itself and see what lasts. See core/subject/maintenance.py for what is asked and how it is judged.

From each saved moment, restored each time: a stretch of her life with nothing stopped, the same again as a control, and
one with each of her processes stopped. The processes are read from her as she runs: every phase of a turn, every loop
the harness steps, her substrate, her heartbeat, and her ontogeny. No language model takes part.

    python tools/run_maintenance.py --quick
    python tools/run_maintenance.py --anchors 24 --turns 16 --out ~/subject-core-runs/maintenance
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from core.subject.maintenance import AGAIN, judge_maintenance, spread_of  # noqa: E402

REPORT_FILE: str = "maintenance.json"

#: What a turn runs besides its phases and the stepped loops, by the method of the harness that runs it.
BESIDE: dict[str, str] = {"substrate": "_integrate_substrate", "heartbeat": "_consciousness_tick", "ontogeny": "_step_ontogeny"}


async def _nothing(*_args: Any, **_kwargs: Any) -> None:
    return None


def _nothing_now(*_args: Any, **_kwargs: Any) -> None:
    return None


def _held_by(runtime: Any) -> dict[str, list[tuple[Any, str]]]:
    """Each process, and what has to be replaced to stop it."""
    from core.subject.steppable import LAYERS, layers_of, missing_entry_points

    found: dict[str, list[tuple[Any, str]]] = {}
    for phase in runtime.kernel._phases:
        found.setdefault(type(phase).__name__, []).append((phase, "execute"))
    live = layers_of(runtime.organism) if runtime.organism is not None else {}
    never_steps = missing_entry_points(runtime.organism) if runtime.organism is not None else {}
    for layer in LAYERS:
        if layer.name in live and layer.name not in never_steps:
            found[layer.name] = [(live[layer.name], call.method) for call in layer.body]
    for name, method in BESIDE.items():
        found[name] = [(runtime, method)]
    return found


def her_processes(runtime: Any) -> tuple[str, ...]:
    """Every process of hers that runs in a turn, by name."""
    return tuple(_held_by(runtime))


@contextmanager
def without(runtime: Any, process: str) -> Iterator[None]:
    """`process` does nothing inside this, and everything else runs as it did."""
    if process in ("", AGAIN):
        yield
        return
    parts = _held_by(runtime)[process]
    for owner, method in parts:
        idle = _nothing if inspect.iscoroutinefunction(getattr(owner, method)) else _nothing_now
        object.__setattr__(owner, method, idle)
    try:
        yield
    finally:
        for owner, method in parts:
            vars(owner).pop(method, None)


async def _stretch(runtime: Any, conditions: Any, first: int, turns: int, spread: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What each turn closed on, and how much each phase changed her in it, in units of her ordinary movement."""
    closed, work = [], []
    for turn in range(turns):
        frames = np.asarray(
            [frame.vector() for frame in await runtime.turn_once(conditions[(first + turn) % len(conditions)])], dtype=np.float64
        )
        closed.append(frames[-1])
        phases = len(runtime.kernel._phases)
        work.append((np.abs(np.diff(frames[: phases + 1], axis=0)) / spread).mean(axis=1))
    return np.asarray(closed), np.asarray(work)


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "artifacts" / "subject_core_maintenance")
    parser.add_argument("--rounds", type=int, default=8, help="baseline turns per condition")
    parser.add_argument("--anchors", type=int, default=24)
    parser.add_argument("--turns", type=int, default=16, help="turns in each stretch")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quick", action="store_true", help="2 rounds, 4 anchors, 4 turns: shows that it runs, and measures nothing")
    args = parser.parse_args(argv)
    if args.quick:
        args.rounds, args.anchors, args.turns = 2, 4, 4
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("AURA_LOG_DIR", str(args.out / "logs"))

    from core.runtime.atomic_writer import atomic_write_text
    from core.subject.driver import (
        CONDITIONS,
        build_runtime,
        calibrate_clock,
        quiesce_organism,
        start_organism,
    )
    from core.subject.isolation import isolate_state, state_leaks
    from core.subject.provenance import environment, evidence_source, next_run_directory
    from core.subject.recording import build_recording
    from core.subject.state import domain_slices
    from core.subject.v25_runtime import collect_anchor_bank

    run_dir = next_run_directory(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    isolate_state(run_dir)
    began = time.monotonic()
    runtime = build_runtime(run_dir, seed=args.seed)
    if state_leaks():
        raise SystemExit(f"refusing: a module kept a path into the shared state root: {state_leaks()[:6]}")
    await start_organism(runtime)
    evidence: dict[str, Any] = {
        "evidence_source": evidence_source(args.seed), "environment": environment(),
        "clock": await calibrate_clock(runtime, CONDITIONS), "anchors": args.anchors, "turns": args.turns,
    }
    try:
        frames: list[Any] = []
        for _ in range(args.rounds):
            for condition in CONDITIONS:
                frames.extend(await runtime.turn_once(condition))
        spread = spread_of(build_recording(frames).x)
        evidence["stopped_loops"] = await quiesce_organism(runtime, stepped_only=True)
        anchors = (await collect_anchor_bank(
            runtime, CONDITIONS, rounds=max(1, math.ceil(args.anchors / len(CONDITIONS))), history_turns=1, every=1
        ))[: args.anchors]
        processes = her_processes(runtime)
        workers = tuple(type(phase).__name__ for phase in runtime.kernel._phases)
        failed_before = dict(runtime.failures)
        readings: dict[str, list[np.ndarray]] = {}
        work: dict[str, list[np.ndarray]] = {}
        for index, anchor in enumerate(anchors):
            for process in ("", AGAIN, *processes):
                runtime.restore(anchor.snapshot)
                with without(runtime, process):
                    closed, did = await _stretch(runtime, CONDITIONS, index, args.turns, spread)
                readings.setdefault(process, []).append(closed)
                work.setdefault(process, []).append(did)
            print(f"  moment {index + 1}/{len(anchors)}, {time.monotonic() - began:.0f} s", flush=True)
        evidence["failures"] = {k: v - failed_before.get(k, 0) for k, v in runtime.failures.items() if v > failed_before.get(k, 0)}
        evidence["processes"] = list(processes)
        table = {one: np.asarray(rows) for one, rows in readings.items()}
        did_by = {one: np.asarray(rows) for one, rows in work.items()}
        # Kept whole, so that anybody can judge it again another way.
        np.savez_compressed(run_dir / "copies.npz", names=np.asarray(list(table)), workers=np.asarray(workers),
                            readings=np.asarray(list(table.values())), work=np.asarray(list(did_by.values())))
        evidence.update(judge_maintenance(table, did_by, domain_slices(), workers))
    finally:
        await quiesce_organism(runtime)
    evidence["seconds"] = round(time.monotonic() - began, 1)
    atomic_write_text(run_dir / REPORT_FILE, json.dumps(evidence, indent=2, default=str) + "\n")
    print(f"measured {evidence.get('measured')}, holds {evidence.get('holds')}, keep each other {evidence.get('keep_each_other')}")
    print(f"wrote {run_dir / REPORT_FILE} in {evidence['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
